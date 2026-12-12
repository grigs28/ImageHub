#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ImageHub 请求调度器（线程版）。

规则（2026-12-01 定稿）：
- 严格优先：当前已加载目标优先，允许低优先级饿死，不设老化。
- 当前目标 active=0 且 waiting=0 后，选 waiting 人数最多的目标（平票取最早）。
- 切换前可配防抖：等待期间当前目标来请求则取消切换。
- 排队超时 -> QueueTimeout；全局等待上限 -> QueueFull。
- 不依赖 FastAPI，可单独单测。
"""
from __future__ import annotations

import collections
import contextlib
import threading
import time
from typing import Callable, Deque, Dict, Optional


class QueueTimeout(Exception):
    """排队等待超过 queue_timeout。"""

    def __init__(self, target: str, waited_s: float, position: int):
        self.target = target
        self.waited_s = round(float(waited_s), 2)
        self.position = position
        super().__init__(f"排队超时（target={target}，已等 {self.waited_s}s）")


class QueueFull(Exception):
    """全局等待请求数达到上限。"""

    def __init__(self, limit: int, waiting: int):
        self.limit = limit
        self.waiting = waiting
        super().__init__(f"排队已满（{waiting}/{limit}）")


class QueueBlocked(Exception):
    """目标正在卸载/重置，暂停接收新请求。"""

    def __init__(self, target: str):
        self.target = target
        super().__init__(f"目标 {target} 正在重置，请稍后重试")


class Ticket:
    WAITING = "waiting"
    ADMITTED = "admitted"
    TIMED_OUT = "timed_out"
    RELEASED = "released"

    def __init__(self, sched: "Scheduler", target: str, weight: int,
                 seq: int, submitted: float, deadline: Optional[float]):
        self._sched = sched
        self.target = target
        self.weight = weight
        self.seq = seq
        self.submitted = submitted
        self.deadline = deadline
        self.state = self.WAITING
        self._event = threading.Event()
        self._position_at_timeout = 0

    # ---- 调用方接口 ----
    def wait(self) -> None:
        """阻塞直到被放行；超时抛 QueueTimeout。"""
        timeout = None
        if self.deadline is not None:
            timeout = max(0.0, self.deadline - time.monotonic())
        if not self._event.wait(timeout):
            self._sched._expire(self)
        if self.state != self.ADMITTED:
            raise QueueTimeout(self.target,
                               time.monotonic() - self.submitted,
                               self._position_at_timeout)

    def release(self) -> None:
        self._sched._release(self)

    def position(self) -> int:
        return self._sched.position(self)


class Scheduler:
    """单调度线程；等待方只阻塞在自己的 Event 上。"""

    def __init__(self,
                 limit_fn: Callable[[], int],
                 timeout_fn: Callable[[], float],
                 debounce_fn: Callable[[], float],
                 hot_fn: Callable[[], Optional[str]],
                 concurrency_fn: Callable[[str], int],
                 clock: Callable[[], float] = time.monotonic):
        self._limit_fn = limit_fn
        self._timeout_fn = timeout_fn
        self._debounce_fn = debounce_fn
        self._hot_fn = hot_fn
        self._concurrency_fn = concurrency_fn
        self._clock = clock

        self._lock = threading.RLock()
        self._cv = threading.Condition(self._lock)
        self._queues: Dict[str, Deque[Ticket]] = {}
        self._active: Dict[str, int] = {}
        self._current: Optional[str] = None
        self._debounce_until: Optional[float] = None
        self._seq = 0
        self._blocked = set()
        self._stopped = False
        self._thread = threading.Thread(target=self._loop, name="queue-sched",
                                        daemon=True)
        self._thread.start()

    # ---- 对外接口 ----
    def submit(self, target: str, weight: int = 1) -> Ticket:
        target = str(target)
        try:
            weight = max(1, int(weight))
        except (TypeError, ValueError):
            weight = 1
        with self._lock:
            if target in self._blocked:
                raise QueueBlocked(target)
            limit = max(0, int(self._limit_fn() or 0))
            waiting = self._waiting_locked()
            if limit > 0 and waiting >= limit:
                raise QueueFull(limit, waiting)
            try:
                try:
                    timeout = float(self._timeout_fn(target) or 0)
                except TypeError:
                    timeout = float(self._timeout_fn() or 0)
            except (TypeError, ValueError):
                timeout = 0.0
            now = self._clock()
            deadline = now + timeout if timeout > 0 else None
            self._seq += 1
            t = Ticket(self, target, weight, self._seq, now, deadline)
            self._queues.setdefault(target, collections.deque()).append(t)
            self._cv.notify()
            return t

    @contextlib.contextmanager
    def admit(self, target: str, weight: int = 1):
        t = self.submit(target, weight)
        t.wait()
        try:
            yield t
        finally:
            t.release()

    def block(self, target: str) -> None:
        """暂停该目标的新请求（用于 drain 后原子卸载）。"""
        with self._lock:
            self._blocked.add(str(target))

    def unblock(self, target: str) -> None:
        with self._lock:
            self._blocked.discard(str(target))

    def target_idle(self, target: str) -> bool:
        """active=0 且无等待请求才算空闲。"""
        with self._lock:
            active = int(self._active.get(target, 0) or 0)
            q = self._queues.get(target) or ()
            return active == 0 and len(q) == 0

    def position(self, t: Ticket) -> int:
        with self._lock:
            if t.state == Ticket.WAITING:
                return self._position_locked(t)
            return t._position_at_timeout

    def snapshot(self) -> dict:
        with self._lock:
            now = self._clock()
            targets = {}
            names = set(self._queues) | set(self._active)
            for name in names:
                q = self._queues.get(name) or collections.deque()
                active = int(self._active.get(name, 0) or 0)
                try:
                    conc = max(1, int(self._concurrency_fn(name) or 1))
                except Exception:
                    conc = 1
                oldest = (now - q[0].submitted) if q else 0.0
                targets[name] = {
                    "active": active,
                    "waiting": len(q),
                    "concurrency": conc,
                    "oldest_wait_s": round(oldest, 1),
                }
            debounce_ms = 0
            if self._debounce_until is not None:
                debounce_ms = max(0, int((self._debounce_until - now) * 1000))
            return {
                "current": self._current,
                "hot": self._hot(),
                "waiting": self._waiting_locked(),
                "limit": max(0, int(self._limit_fn() or 0)),
                "debounce_ms": debounce_ms,
                "targets": targets,
            }

    def stop(self) -> None:
        with self._cv:
            self._stopped = True
            self._cv.notify_all()

    # ---- 内部 ----
    def _hot(self) -> Optional[str]:
        try:
            return self._hot_fn()
        except Exception:
            return None

    def _conc(self, target: str) -> int:
        try:
            return max(1, int(self._concurrency_fn(target) or 1))
        except Exception:
            return 1

    def _waiting_locked(self) -> int:
        return sum(len(q) for q in self._queues.values())

    def _position_locked(self, t: Ticket) -> int:
        q = self._queues.get(t.target)
        if not q:
            return 0
        for i, item in enumerate(q):
            if item is t:
                return i
        return 0

    def _expire(self, t: Ticket) -> None:
        with self._lock:
            if t.state != Ticket.WAITING:
                return
            q = self._queues.get(t.target)
            pos = self._position_locked(t)
            if q and t in q:
                try:
                    q.remove(t)
                except ValueError:
                    pass
            t._position_at_timeout = pos
            t.state = Ticket.TIMED_OUT
            t._event.set()
            self._cv.notify()

    def _release(self, t: Ticket) -> None:
        with self._lock:
            if t.state != Ticket.ADMITTED:
                return
            t.state = Ticket.RELEASED
            active = self._active.get(t.target, 0) - t.weight
            self._active[t.target] = max(0, active)
            self._cv.notify()

    def _admit_locked(self, t: Ticket) -> None:
        t.state = Ticket.ADMITTED
        t._position_at_timeout = 0
        self._active[t.target] = self._active.get(t.target, 0) + t.weight
        self._current = t.target
        t._event.set()

    def _can_admit(self, target: str, t: Ticket) -> bool:
        active = int(self._active.get(target, 0) or 0)
        conc = self._conc(target)
        # 第一个请求即使 weight 大于并发数也放行，避免批量任务永远排不到
        if active == 0:
            return True
        return active + t.weight <= conc

    def _pick_majority_locked(self) -> Optional[str]:
        candidates = {name: len(q) for name, q in self._queues.items() if q}
        if not candidates:
            return None
        # 人数最多；平票取队首最早（seq 最小）
        return max(candidates,
                   key=lambda name: (candidates[name],
                                     -self._queues[name][0].seq))

    def _sweep_stranded_locked(self, now: float) -> None:
        """回收悬空票（防御性）：正常 wait() 到 deadline 会自行出队，过了
        deadline 很久仍 WAITING 的票只可能是调用方在 submit 与 wait 之间异常。
        不清理会让它永久占队（抬高全局等待数）并被放行后永不释放 active，
        最终卡死整个调度。宽限 120s，正常等待者不可能落入此条件。"""
        grace = 120.0
        dropped = False
        for q in list(self._queues.values()):
            for t in list(q):
                if t.deadline is not None and now > t.deadline + grace:
                    if t in q:
                        q.remove(t)
                    t.state = Ticket.TIMED_OUT
                    t._position_at_timeout = 0
                    t._event.set()
                    dropped = True
        if dropped:
            self._cv.notify()

    def _dispatch_locked(self, now: float) -> bool:
        self._sweep_stranded_locked(now)
        hot = self._hot()

        # 当前目标空闲且无等待时，跟随已加载目标
        if self._current is not None:
            cur_q = self._queues.get(self._current)
            cur_active = int(self._active.get(self._current, 0) or 0)
            if not cur_q and cur_active == 0:
                self._current = hot
        elif hot is not None:
            self._current = hot

        cur = self._current
        if cur is not None:
            q = self._queues.get(cur)
            if q:
                head = q[0]
                if self._can_admit(cur, head):
                    q.popleft()
                    self._admit_locked(head)
                    self._debounce_until = None
                    return True
                # 并发已满，等当前目标释放
                self._debounce_until = None
                return False
            if int(self._active.get(cur, 0) or 0) > 0:
                # 当前目标还在跑，不切换
                self._debounce_until = None
                return False

        # 当前目标彻底空闲：选择下一个
        majority = self._pick_majority_locked()
        if majority is None:
            self._debounce_until = None
            return False

        if hot is None:
            # 冷启动：没有已加载目标，直接选人最多的
            self._current = majority
            self._debounce_until = None
            q = self._queues.get(majority)
            if not q:
                return False
            head = q[0]
            if self._can_admit(majority, head):
                q.popleft()
                self._admit_locked(head)
                return True
            return False

        if majority == hot:
            self._current = hot
            self._debounce_until = None
            return False

        # 当前目标空闲，准备切换到其它目标：先等防抖窗口
        try:
            debounce = max(0.0, float(self._debounce_fn() or 0))
        except (TypeError, ValueError):
            debounce = 0.0
        if self._debounce_until is None:
            self._debounce_until = now + debounce
            if debounce > 0:
                return False
        if now < self._debounce_until:
            return False

        # 防抖结束，重新统计（期间可能有请求超时/到达）
        majority = self._pick_majority_locked()
        if majority is None:
            self._debounce_until = None
            return False
        if majority == hot:
            self._current = hot
            self._debounce_until = None
            return False
        self._current = majority
        self._debounce_until = None
        q = self._queues.get(majority)
        if not q:
            return False
        head = q[0]
        if self._can_admit(majority, head):
            q.popleft()
            self._admit_locked(head)
            return True
        return False

    def _loop(self) -> None:
        while True:
            with self._cv:
                if self._stopped:
                    return
                now = self._clock()
                if self._dispatch_locked(now):
                    continue
                wait = None
                if self._debounce_until is not None:
                    wait = max(0.01, self._debounce_until - self._clock())
                self._cv.wait(wait)
