import contextlib
import json
import os
import sys
import threading
import time

import jax
import pytest


@contextlib.contextmanager
def count_compiles():
    """Count XLA backend compiles inside the block, into the yielded list."""
    compiles = []

    def count(event, duration, **kwargs):
        if event.endswith("backend_compile_duration"):
            compiles.append(event)

    jax.monitoring.register_event_duration_secs_listener(count)
    try:
        yield compiles
    finally:
        # The listener is process-global. Older JAX only has the private
        # helper.
        unregister = getattr(
            jax.monitoring,
            "unregister_event_duration_listener",
            None,
        ) or getattr(
            jax._src.monitoring,
            "_unregister_event_duration_listener_by_callback",
        )
        unregister(count)


class TestProfiler:
    """Record each test's compile seconds and peak memory (``VIRGIL_TEST_PROFILE=1``).

    One JSON line per test, appended to ``test-profile-<pid>.jsonl`` as the
    test ends (a killed xdist worker keeps what it wrote); the CI run
    summary is built from them by ``scripts/update_test_durations.py
    --profile-table``. A test's figures cover its setup, call and teardown.
    Nothing here changes which tests run or how they end.

    ``compile_s``: XLA backend compile seconds (JAX's
    ``backend_compile_duration`` event, any thread; a persistent-cache hit
    compiles nothing and counts under ``cached``). ``peak_mb``: the largest
    resident set of the whole worker process seen by a 20 ms sampler (Linux,
    ``/proc``), or the process high-water mark after the test where there is
    no ``/proc``. ``rise_mb``: how far the test pushed the worker's
    high-water mark (``ru_maxrss``): 0 for a test that stays below an
    earlier peak.
    """

    __test__ = False  # not a test class, despite the name

    def __init__(self):
        self.path = f"test-profile-{os.getpid()}.jsonl"
        self.compile_s = 0.0
        self.compiles = 0
        self.cached = 0
        self.peak = 0.0
        self._generation = 0
        self._lock = threading.Lock()
        self._page = os.sysconf("SC_PAGE_SIZE")
        self._statm = os.path.exists("/proc/self/statm")
        jax.monitoring.register_event_duration_secs_listener(self._event)
        if self._statm:
            threading.Thread(target=self._sample, daemon=True).start()

    def _event(self, event, duration, **kwargs):
        if event.endswith("backend_compile_duration"):
            self.compile_s += duration
            self.compiles += 1
        elif event.endswith("cache_retrieval_time_sec"):
            self.cached += 1

    def _rss_mb(self):
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * self._page / 2**20

    def _sample(self):
        while True:
            time.sleep(0.02)
            generation = self._generation
            try:
                rss = self._rss_mb()
            except OSError:
                return
            # A reading taken before _start reset the peak belongs to the
            # previous test: drop it.
            with self._lock:
                if generation == self._generation:
                    self.peak = max(self.peak, rss)

    @staticmethod
    def _maxrss_mb():
        import resource  # Unix only: keep it out of the module's import

        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return value / (2**20 if sys.platform == "darwin" else 2**10)

    def _start(self):
        self._t0 = (
            time.perf_counter(),
            self.compile_s,
            self.compiles,
            self.cached,
            self._maxrss_mb(),
        )
        start = self._rss_mb() if self._statm else 0.0
        with self._lock:
            self._generation += 1
            self.peak = start

    def _finish(self, item):
        t0, c0, n0, k0, m0 = self._t0
        maxrss = self._maxrss_mb()
        record = {
            "test": item.nodeid,
            "wall_s": round(time.perf_counter() - t0, 3),
            "compile_s": round(self.compile_s - c0, 3),
            "compiles": self.compiles - n0,
            "cached": self.cached - k0,
            "peak_mb": round(self.peak or maxrss, 1),
            "rise_mb": round(max(maxrss - m0, 0.0), 1),
        }
        with open(self.path, "a") as f:
            f.write(json.dumps(record) + "\n")

    @pytest.hookimpl(hookwrapper=True, tryfirst=True)
    def pytest_runtest_setup(self, item):
        self._start()
        yield

    @pytest.hookimpl(hookwrapper=True, trylast=True)
    def pytest_runtest_teardown(self, item):
        yield
        self._finish(item)
