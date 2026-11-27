import threading
import time
import unittest
import asyncio

from gemini_scheduler import GeminiRequestScheduler


class _Response:
    status_code = 429
    headers = {"Retry-After": "1"}


class _RateLimitError(RuntimeError):
    code = 429

    def __init__(self):
        self.response = _Response()
        super().__init__("rate limited")


class GeminiRequestSchedulerTests(unittest.TestCase):
    def test_per_key_sliding_window_allows_exactly_fourteen_per_sixty_seconds(self):
        now = [1000.0]
        scheduler = GeminiRequestScheduler(
            requests_per_window=14,
            request_window_seconds=60.0,
            monotonic=lambda: now[0],
        )
        order = [(1, "key-1")]

        for _ in range(14):
            selection, wait_for, was_limited = scheduler._try_reserve_key(order, set(), now[0] + 120)
            self.assertIsNotNone(selection)
            self.assertEqual(wait_for, 0.0)
            self.assertFalse(was_limited)
            with scheduler._condition:
                selection[2].in_flight = False
                scheduler._active -= 1

        selection, wait_for, was_limited = scheduler._try_reserve_key(order, set(), now[0] + 120)
        self.assertIsNone(selection)
        self.assertGreater(wait_for, 0)
        self.assertTrue(was_limited)

        now[0] += 60.0
        selection, wait_for, _ = scheduler._try_reserve_key(order, set(), now[0] + 120)
        self.assertIsNotNone(selection)
        self.assertEqual(wait_for, 0.0)

    def test_activity_pause_starts_after_thirty_seconds_and_expires_after_three(self):
        now = [100.0]
        scheduler = GeminiRequestScheduler(
            requests_per_window=14,
            request_window_seconds=60.0,
            activity_cooldown_after_seconds=30.0,
            activity_cooldown_seconds=3.0,
            monotonic=lambda: now[0],
        )
        order = [(1, "key-1")]
        first, _, _ = scheduler._try_reserve_key(order, set(), now[0] + 120)
        self.assertIsNotNone(first)
        with scheduler._condition:
            first[2].in_flight = False
            scheduler._active -= 1

        now[0] = 130.0
        cooling, _, _ = scheduler._try_reserve_key(order, set(), now[0] + 120)
        self.assertIsNone(cooling)
        self.assertEqual(scheduler._keys[1].activity_cooldown_until, 133.0)

        now[0] = 132.999
        still_cooling, _, _ = scheduler._try_reserve_key(order, set(), now[0] + 120)
        self.assertIsNone(still_cooling)
        now[0] = 133.0
        resumed, _, _ = scheduler._try_reserve_key(order, set(), now[0] + 120)
        self.assertIsNotNone(resumed)

    def test_rate_window_is_independent_per_key(self):
        now = [1000.0]
        scheduler = GeminiRequestScheduler(requests_per_window=1, monotonic=lambda: now[0])
        first, _, _ = scheduler._try_reserve_key([(1, "key-1")], set(), now[0] + 10)
        self.assertIsNotNone(first)
        with scheduler._condition:
            first[2].in_flight = False
            scheduler._active -= 1

        blocked, _, limited = scheduler._try_reserve_key([(1, "key-1")], set(), now[0] + 10)
        other_key, _, other_limited = scheduler._try_reserve_key([(2, "key-2")], set(), now[0] + 10)

        self.assertIsNone(blocked)
        self.assertTrue(limited)
        self.assertIsNotNone(other_key)
        self.assertFalse(other_limited)

    def test_respects_global_concurrency_limit(self):
        scheduler = GeminiRequestScheduler(max_concurrent=3)
        keys = [(number, f"key-{number}") for number in range(1, 5)]
        guard = threading.Lock()
        active = 0
        max_active = 0

        def send(_number, _secret):
            nonlocal active, max_active
            with guard:
                active += 1
                max_active = max(max_active, active)
            time.sleep(0.05)
            with guard:
                active -= 1
            return "ok"

        def task(start_index):
            return scheduler.execute(keys, send, start_index=start_index)[0]

        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=4) as pool:
            outputs = list(pool.map(task, range(4)))

        self.assertEqual(outputs, ["ok"] * 4)
        self.assertLessEqual(max_active, 3)

    def test_429_requeues_region_to_another_available_key(self):
        scheduler = GeminiRequestScheduler(max_concurrent=3)
        keys = [(1, "key-1"), (2, "key-2")]
        used = []

        def send(number, _secret):
            used.append(number)
            if number == 1:
                raise _RateLimitError()
            return "transcribed"

        text, key_number, durations = scheduler.execute(keys, send)

        self.assertEqual(text, "transcribed")
        self.assertEqual(key_number, 2)
        self.assertEqual(used, [1, 2])
        self.assertEqual(len(durations), 2)
        self.assertEqual(len(scheduler._keys[1].request_starts), 1)
        self.assertEqual(len(scheduler._keys[2].request_starts), 1)

    def test_server_retry_after_sets_key_cooldown(self):
        scheduler = GeminiRequestScheduler(max_concurrent=3)
        keys = [(1, "key-1"), (2, "key-2")]
        started = time.monotonic()

        def send(number, _secret):
            if number == 1:
                raise _RateLimitError()
            return "ok"

        scheduler.execute(keys, send)

        self.assertGreaterEqual(scheduler._keys[1].ready_at - started, 0.9)

    def test_429_retry_stops_at_the_region_deadline(self):
        scheduler = GeminiRequestScheduler(max_concurrent=1)

        def send(_number, _secret):
            raise _RateLimitError()

        started = time.monotonic()
        with self.assertRaisesRegex(RuntimeError, "429 recovery window expired"):
            scheduler.execute([(1, "key-1")], send, retry_window_seconds=0.05)
        self.assertLess(time.monotonic() - started, 0.5)

    def test_success_cooldown_tracks_recent_response_latency(self):
        scheduler = GeminiRequestScheduler(max_concurrent=1)
        fake_now = time.monotonic()
        scheduler._monotonic = lambda: fake_now

        def send(_number, _secret):
            return "ok"

        scheduler.execute([(1, "key-1")], send)
        state = scheduler._keys[1]

        self.assertEqual(len(state.successful_latencies), 1)
        self.assertGreaterEqual(state.ready_at - fake_now, 1.0)


class AsyncGeminiRequestSchedulerTests(unittest.IsolatedAsyncioTestCase):
    async def test_async_requests_share_the_global_concurrency_limit(self):
        scheduler = GeminiRequestScheduler(max_concurrent=3)
        keys = [(number, f"key-{number}") for number in range(1, 5)]
        guard = threading.Lock()
        active = 0
        max_active = 0

        async def send(_number, _secret):
            nonlocal active, max_active
            with guard:
                active += 1
                max_active = max(max_active, active)
            await asyncio.sleep(0.03)
            with guard:
                active -= 1
            return "ok"

        results = await asyncio.gather(*(
            scheduler.execute_async(keys, send, start_index=i) for i in range(8)
        ))

        self.assertEqual([row[0] for row in results], ["ok"] * 8)
        self.assertLessEqual(max_active, 3)
        self.assertGreaterEqual(max_active, 2)

    async def test_sync_and_async_calls_share_the_same_per_key_ledger(self):
        scheduler = GeminiRequestScheduler(
            requests_per_window=2,
            minimum_success_cooldown_seconds=0,
            activity_cooldown_after_seconds=300,
            monotonic=lambda: 100.0,
        )
        keys = [(1, "key-1")]
        scheduler.execute(keys, lambda _number, _secret: "sync")

        async def async_send(_number, _secret):
            return "async"

        await scheduler.execute_async(keys, async_send)
        self.assertEqual(len(scheduler._keys[1].request_starts), 2)

    async def test_async_429_fails_over_to_another_key(self):
        scheduler = GeminiRequestScheduler(max_concurrent=3)
        used = []

        async def send(number, _secret):
            used.append(number)
            if number == 1:
                raise _RateLimitError()
            return "transcribed"

        text, key_number, durations = await scheduler.execute_async(
            [(1, "key-1"), (2, "key-2")], send
        )

        self.assertEqual((text, key_number), ("transcribed", 2))
        self.assertEqual(used, [1, 2])
        self.assertEqual(len(durations), 2)

    async def test_cancellation_releases_reserved_key_and_global_slot(self):
        scheduler = GeminiRequestScheduler(max_concurrent=1)
        entered = asyncio.Event()

        async def send(_number, _secret):
            entered.set()
            await asyncio.Event().wait()

        task = asyncio.create_task(scheduler.execute_async([(1, "key-1")], send))
        await asyncio.wait_for(entered.wait(), timeout=1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task

        self.assertEqual(scheduler._active, 0)
        self.assertFalse(scheduler._keys[1].in_flight)


if __name__ == "__main__":
    unittest.main()
