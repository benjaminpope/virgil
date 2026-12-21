import contextlib
import json
import os
import re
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

    One JSON line per test that ran, appended to ``test-profile-<pid>.jsonl``
    as the test ends (a killed xdist worker keeps what it wrote); the CI run
    summary is built from them by ``scripts/update_test_durations.py
    --profile-table``. A test's figures cover its setup, call and teardown.
    Nothing here changes which tests run or how they end; skipped tests
    leave no row.

    ``compile_s``/``compiles``: XLA backend compile seconds and count (JAX's
    ``backend_compile_duration`` event, any thread). JAX emits that event
    also when the persistent cache supplies the executable, right after
    ``cache_retrieval_time_sec`` on the same thread; those are counted in
    ``cached``/``cache_s`` instead. ``trace_s``: Python tracing plus MLIR
    lowering seconds. ``peak_mb``: the largest resident set of the whole
    worker process seen by a 20 ms sampler plus a reading at each end of the
    test (Linux, ``/proc``), never below the kernel high-water mark when
    the test raised it; without ``/proc``, the process high-water mark.
    ``rise_mb``: how far the test pushed the worker's high-water mark
    (``ru_maxrss``): 0 for a test that stays below an earlier peak.
    """

    __test__ = False  # not a test class, despite the name

    def __init__(self):
        self.path = os.path.abspath(f"test-profile-{os.getpid()}.jsonl")
        self.compile_s = self.trace_s = self.cache_s = 0.0
        self.compiles = self.cached = 0
        self.peak = 0.0
        self._generation = 0
        self._lock = threading.Lock()
        self._hit = threading.local()
        self._page = os.sysconf("SC_PAGE_SIZE")
        self._statm = os.path.exists("/proc/self/statm")
        self._sampler = None
        self._skipped = False
        jax.monitoring.register_event_duration_secs_listener(self._event)

    def _event(self, event, duration, **kwargs):
        if event.endswith("cache_retrieval_time_sec"):
            self._hit.flag = True
        elif event.endswith("backend_compile_duration"):
            if getattr(self._hit, "flag", False):
                self._hit.flag = False
                self.cached += 1
                self.cache_s += duration
            else:
                self.compiles += 1
                self.compile_s += duration
        elif event.endswith(
            ("jaxpr_trace_duration", "to_mlir_module_duration")
        ):
            self.trace_s += duration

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
        if self._statm and self._sampler is None:
            # Lazily: the xdist controller and --collect-only run no tests.
            self._sampler = threading.Thread(target=self._sample, daemon=True)
            self._sampler.start()
        self._skipped = False
        self._t0 = (
            time.perf_counter(),
            (self.compile_s, self.trace_s, self.cache_s),
            (self.compiles, self.cached),
            self._maxrss_mb(),
        )
        start = self._rss_mb() if self._statm else 0.0
        with self._lock:
            self._generation += 1
            self.peak = start

    def _finish(self, item):
        if self._skipped:
            return
        t0, (c0, r0, k0), (n0, h0), m0 = self._t0
        maxrss = self._maxrss_mb()
        peak = max(self.peak, self._rss_mb() if self._statm else 0.0)
        if maxrss > m0 or not self._statm:
            peak = max(peak, maxrss)  # the kernel saw a higher peak
        record = {
            # pytest-xdist's loadgroup appends "@group" to the node id.
            "test": re.sub(r"@[^\]]*$", "", item.nodeid),
            "wall_s": round(time.perf_counter() - t0, 3),
            "compile_s": round(self.compile_s - c0, 3),
            "compiles": self.compiles - n0,
            "trace_s": round(self.trace_s - r0, 3),
            "cache_s": round(self.cache_s - k0, 3),
            "cached": self.cached - h0,
            "peak_mb": round(peak, 1),
            "rise_mb": round(max(maxrss - m0, 0.0), 1),
        }
        with open(self.path, "a") as f:
            f.write(json.dumps(record) + "\n")

    @pytest.hookimpl(hookwrapper=True, tryfirst=True)
    def pytest_runtest_setup(self, item):
        self._start()
        yield

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_makereport(self, item, call):
        report = (yield).get_result()
        # A skip (but not an xfail, which ran) leaves no row.
        if report.skipped and not hasattr(report, "wasxfail"):
            self._skipped = True

    @pytest.hookimpl(hookwrapper=True, trylast=True)
    def pytest_runtest_teardown(self, item):
        yield
        self._finish(item)
