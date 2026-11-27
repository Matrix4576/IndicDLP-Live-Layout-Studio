"""Shared request pacing and bounded retry support for Gemini OCR calls."""
from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import random
import re
import threading
import time
from typing import Awaitable, Callable, TypeVar

T = TypeVar("T")


@dataclass
class _KeyState:
    in_flight: bool = False
    ready_at: float = 0.0
    successful_latencies: deque[float] = field(default_factory=lambda: deque(maxlen=5))
    request_starts: deque[float] = field(default_factory=deque)
    last_request_at: float | None = None
    next_activity_cooldown_at: float | None = None
    activity_cooldown_until: float = 0.0
    consecutive_429s: int = 0


class SchedulerExhaustedError(RuntimeError):
    """All keys failed, or the retry window expired for a request."""

    def __init__(self, message: str, attempt_seconds: list[float], last_status_code: int | None = None):
        super().__init__(message)
        self.attempt_seconds = attempt_seconds
        self.last_status_code = last_status_code


class GeminiRequestScheduler:
    """Pace shared-key requests, serialize each key, and recover from 429s."""

    def __init__(
        self,
        max_concurrent: int = 3,
        retry_window_seconds: float = 120.0,
        minimum_success_cooldown_seconds: float = 1.0,
        requests_per_window: int = 14,
        request_window_seconds: float = 60.0,
        activity_cooldown_after_seconds: float = 30.0,
        activity_cooldown_seconds: float = 3.0,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        uniform: Callable[[float, float], float] = random.uniform,
    ):
        self.max_concurrent = max(1, max_concurrent)
        self.retry_window_seconds = retry_window_seconds
        self.minimum_success_cooldown_seconds = minimum_success_cooldown_seconds
        self.requests_per_window = max(1, requests_per_window)
        self.request_window_seconds = max(0.001, request_window_seconds)
        self.activity_cooldown_after_seconds = max(0.0, activity_cooldown_after_seconds)
        self.activity_cooldown_seconds = max(0.0, activity_cooldown_seconds)
        self._monotonic = monotonic
        self._sleep = sleep
        self._uniform = uniform
        self._condition = threading.Condition()
        self._active = 0
        self._keys: dict[int, _KeyState] = {}

    def execute(
        self,
        keys: list[tuple[int, str]],
        request: Callable[[int, str], T],
        start_index: int = 0,
        retry_window_seconds: float | None = None,
    ) -> tuple[T, int, list[float]]:
        """Run a request with fair key rotation and per-region 429 recovery."""
        if not keys:
            raise SchedulerExhaustedError("No Gemini API keys are configured.", [])

        window = retry_window_seconds if retry_window_seconds is not None else self.retry_window_seconds
        deadline = self._monotonic() + window
        order = keys[start_index % len(keys):] + keys[:start_index % len(keys)]
        tried: set[int] = set()
        permanently_failed: set[int] = set()
        saw_429 = False
        durations: list[float] = []
        errors: list[str] = []
        last_status_code = None
        waited_for_rate_limit = False

        while self._monotonic() < deadline:
            if len(tried) >= len(order):
                if saw_429 and len(permanently_failed) < len(order):
                    tried.clear()
                    tried.update(permanently_failed)
                else:
                    break
            selection, quota_waited = self._reserve_key(order, tried, deadline)
            if selection is None:
                waited_for_rate_limit = waited_for_rate_limit or quota_waited
                break

            key_number, api_key, state = selection
            started = self._monotonic()
            try:
                result = request(key_number, api_key)
            except Exception as exc:  # propagate errors only after trying eligible fallbacks
                elapsed = max(0.0, self._monotonic() - started)
                durations.append(elapsed)
                status = _status_code(exc)
                last_status_code = status
                with self._condition:
                    if status == 429:
                        saw_429 = True
                        state.consecutive_429s += 1
                        delay = _server_retry_delay(exc)
                        if delay is None:
                            exponent = min(state.consecutive_429s - 1, 6)
                            lower = min(60.0, 2.0 ** exponent)
                            upper = min(60.0, 2.0 ** (exponent + 1))
                            delay = self._uniform(lower, max(lower, upper))
                        delay = max(1.0, delay)
                        state.ready_at = max(state.ready_at, self._monotonic() + delay)
                    else:
                        permanently_failed.add(key_number)
                    state.in_flight = False
                    self._active -= 1
                    self._condition.notify_all()
                tried.add(key_number)
                errors.append(f"key {key_number}: {type(exc).__name__}: {exc}")
                if len(tried) >= len(order) and not saw_429:
                    break
                continue

            elapsed = max(0.0, self._monotonic() - started)
            durations.append(elapsed)
            with self._condition:
                state.successful_latencies.append(elapsed)
                state.consecutive_429s = 0
                average = sum(state.successful_latencies) / len(state.successful_latencies)
                cooldown = max(self.minimum_success_cooldown_seconds, average * 0.25)
                state.ready_at = self._monotonic() + cooldown
                state.in_flight = False
                self._active -= 1
                self._condition.notify_all()
            return result, key_number, durations

        if saw_429:
            reason = "429 recovery window expired"
        elif waited_for_rate_limit:
            reason = "per-key rate-limit window wait expired"
        else:
            reason = "all configured keys failed"
        details = "; ".join(errors)
        message = f"Gemini request failed: {reason}."
        if details:
            message += f" {details}"
        raise SchedulerExhaustedError(message, durations, last_status_code)

    async def execute_async(
        self,
        keys: list[tuple[int, str]],
        request: Callable[[int, str], Awaitable[T]],
        start_index: int = 0,
        retry_window_seconds: float | None = None,
    ) -> tuple[T, int, list[float]]:
        """Async counterpart to execute, sharing its process-wide key/slot state."""
        if not keys:
            raise SchedulerExhaustedError("No Gemini API keys are configured.", [])

        window = retry_window_seconds if retry_window_seconds is not None else self.retry_window_seconds
        deadline = self._monotonic() + window
        offset = start_index % len(keys)
        order = keys[offset:] + keys[:offset]
        tried: set[int] = set()
        permanently_failed: set[int] = set()
        saw_429 = False
        durations: list[float] = []
        errors: list[str] = []
        last_status_code = None
        waited_for_rate_limit = False

        while self._monotonic() < deadline:
            if len(tried) >= len(order):
                if saw_429 and len(permanently_failed) < len(order):
                    tried.clear()
                    tried.update(permanently_failed)
                else:
                    break
            # Reservation uses the same condition and counters as synchronous calls,
            # so sync key probes and async OCR share the same three-slot limit.
            selection, quota_waited = await self._reserve_key_async(order, tried, deadline)
            if selection is None:
                waited_for_rate_limit = waited_for_rate_limit or quota_waited
                break

            key_number, api_key, state = selection
            started = self._monotonic()
            try:
                result = await request(key_number, api_key)
            except asyncio.CancelledError:
                with self._condition:
                    state.in_flight = False
                    self._active -= 1
                    self._condition.notify_all()
                raise
            except Exception as exc:
                elapsed = max(0.0, self._monotonic() - started)
                durations.append(elapsed)
                status = _status_code(exc)
                last_status_code = status
                with self._condition:
                    if status == 429:
                        saw_429 = True
                        state.consecutive_429s += 1
                        delay = _server_retry_delay(exc)
                        if delay is None:
                            exponent = min(state.consecutive_429s - 1, 6)
                            lower = min(60.0, 2.0 ** exponent)
                            upper = min(60.0, 2.0 ** (exponent + 1))
                            delay = self._uniform(lower, max(lower, upper))
                        state.ready_at = max(state.ready_at, self._monotonic() + max(1.0, delay))
                    else:
                        permanently_failed.add(key_number)
                    state.in_flight = False
                    self._active -= 1
                    self._condition.notify_all()
                tried.add(key_number)
                errors.append(f"key {key_number}: {type(exc).__name__}: {exc}")
                if len(tried) >= len(order) and not saw_429:
                    break
                continue

            elapsed = max(0.0, self._monotonic() - started)
            durations.append(elapsed)
            with self._condition:
                state.successful_latencies.append(elapsed)
                state.consecutive_429s = 0
                average = sum(state.successful_latencies) / len(state.successful_latencies)
                cooldown = max(self.minimum_success_cooldown_seconds, average * 0.25)
                state.ready_at = self._monotonic() + cooldown
                state.in_flight = False
                self._active -= 1
                self._condition.notify_all()
            return result, key_number, durations

        if saw_429:
            reason = "429 recovery window expired"
        elif waited_for_rate_limit:
            reason = "per-key rate-limit window wait expired"
        else:
            reason = "all configured keys failed"
        details = "; ".join(errors)
        message = f"Gemini request failed: {reason}."
        if details:
            message += f" {details}"
        raise SchedulerExhaustedError(message, durations, last_status_code)

    async def _reserve_key_async(self, order, tried: set[int], deadline: float):
        """Poll the shared thread-safe reservation state without blocking the event loop."""
        quota_waited = False
        while True:
            selection, wait_for, rate_limited = self._try_reserve_key(order, tried, deadline)
            if selection is not None:
                return selection, quota_waited
            quota_waited = quota_waited or rate_limited
            if wait_for <= 0:
                return None, quota_waited
            await asyncio.sleep(wait_for)

    def _try_reserve_key(self, order, tried: set[int], deadline: float):
        with self._condition:
            now = self._monotonic()
            if now >= deadline:
                return None, 0.0, False
            available = []
            next_ready = None
            rate_limited = False
            for key_number, api_key in order:
                if key_number in tried:
                    continue
                state = self._keys.setdefault(key_number, _KeyState())
                if state.in_flight:
                    continue
                while state.request_starts and now - state.request_starts[0] >= self.request_window_seconds:
                    state.request_starts.popleft()
                activity_ready = self._activity_cooldown_ready_at(state, now)
                quota_ready = now
                if len(state.request_starts) >= self.requests_per_window:
                    rate_limited = True
                    quota_ready = state.request_starts[0] + self.request_window_seconds
                ready_at = max(state.ready_at, quota_ready, activity_ready)
                if ready_at <= now:
                    available.append((key_number, api_key, state))
                else:
                    next_ready = ready_at if next_ready is None else min(next_ready, ready_at)
            if available and self._active < self.max_concurrent:
                key_number, api_key, state = available[0]
                state.in_flight = True
                state.request_starts.append(now)
                state.last_request_at = now
                if state.next_activity_cooldown_at is None:
                    state.next_activity_cooldown_at = now + self.activity_cooldown_after_seconds
                self._active += 1
                return (key_number, api_key, state), 0.0, rate_limited

            wait_for = deadline - now
            if self._active < self.max_concurrent and next_ready is not None:
                wait_for = min(wait_for, max(0.0, next_ready - now))
            # Sync callers signal the condition directly; async callers poll briefly
            # so they can observe those releases without blocking an event-loop thread.
            return None, min(max(0.001, wait_for), 0.05), rate_limited

    def _activity_cooldown_ready_at(self, state: _KeyState, now: float) -> float:
        """Insert a short per-key rest after sustained traffic, then restart its timer."""
        if state.last_request_at is None or now - state.last_request_at >= self.request_window_seconds:
            state.activity_cooldown_until = 0.0
            state.next_activity_cooldown_at = now + self.activity_cooldown_after_seconds
        elif state.next_activity_cooldown_at is not None and now >= state.next_activity_cooldown_at:
            state.activity_cooldown_until = now + self.activity_cooldown_seconds
            state.next_activity_cooldown_at = state.activity_cooldown_until + self.activity_cooldown_after_seconds
        return state.activity_cooldown_until

    def _reserve_key(self, order: list[tuple[int, str]], tried: set[int], deadline: float):
        quota_waited = False
        with self._condition:
            while True:
                now = self._monotonic()
                if now >= deadline:
                    return None, quota_waited
                available = []
                next_ready = None
                for key_number, api_key in order:
                    if key_number in tried:
                        continue
                    state = self._keys.setdefault(key_number, _KeyState())
                    if state.in_flight:
                        continue
                    while state.request_starts and now - state.request_starts[0] >= self.request_window_seconds:
                        state.request_starts.popleft()
                    activity_ready = self._activity_cooldown_ready_at(state, now)
                    quota_ready = now
                    if len(state.request_starts) >= self.requests_per_window:
                        quota_waited = True
                        quota_ready = state.request_starts[0] + self.request_window_seconds
                    ready_at = max(state.ready_at, quota_ready, activity_ready)
                    if ready_at <= now:
                        available.append((key_number, api_key, state))
                    else:
                        next_ready = ready_at if next_ready is None else min(next_ready, ready_at)
                if available and self._active < self.max_concurrent:
                    key_number, api_key, state = available[0]
                    state.in_flight = True
                    state.request_starts.append(now)
                    state.last_request_at = now
                    if state.next_activity_cooldown_at is None:
                        state.next_activity_cooldown_at = now + self.activity_cooldown_after_seconds
                    self._active += 1
                    return (key_number, api_key, state), quota_waited

                wait_for = deadline - now
                if self._active < self.max_concurrent and next_ready is not None:
                    wait_for = min(wait_for, max(0.0, next_ready - now))
                self._condition.wait(timeout=max(0.001, wait_for))


def _status_code(exc: BaseException) -> int | None:
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        response = getattr(current, "response", None)
        code = getattr(current, "code", None) or getattr(current, "status_code", None)
        code = code or getattr(response, "status_code", None)
        try:
            if code is not None:
                return int(code)
        except (TypeError, ValueError):
            pass
        current = current.__cause__ or current.__context__
    return None


def _duration_seconds(value) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return max(0.0, float(value))
    try:
        return max(0.0, float(str(value).strip()))
    except (TypeError, ValueError):
        pass
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)s\s*", str(value))
    return float(match.group(1)) if match else None


def _server_retry_delay(exc: BaseException) -> float | None:
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        response = getattr(current, "response", None)
        headers = getattr(response, "headers", {}) or {}
        for name in ("retry-after-ms", "Retry-After", "retry-after"):
            value = headers.get(name) if hasattr(headers, "get") else None
            if value is None:
                continue
            if name.lower() == "retry-after-ms":
                try:
                    return max(0.0, float(value) / 1000.0)
                except (TypeError, ValueError):
                    continue
            delay = _duration_seconds(value)
            if delay is not None:
                return delay
            try:
                retry_at = parsedate_to_datetime(str(value))
                if retry_at.tzinfo is None:
                    retry_at = retry_at.replace(tzinfo=timezone.utc)
                return max(0.0, (retry_at - datetime.now(timezone.utc)).total_seconds())
            except (TypeError, ValueError, OverflowError):
                continue

        payload = None
        try:
            payload = response.json() if response is not None and hasattr(response, "json") else None
        except Exception:
            payload = None
        if isinstance(payload, dict):
            for detail in payload.get("error", {}).get("details", []):
                if not isinstance(detail, dict):
                    continue
                delay = _duration_seconds(detail.get("retryDelay"))
                if delay is None:
                    delay = _duration_seconds(detail.get("metadata", {}).get("quotaResetDelay"))
                if delay is not None:
                    return delay
        current = current.__cause__ or current.__context__
    return None
