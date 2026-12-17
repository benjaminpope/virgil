"""Progress bars: ``bar(total, desc)`` for ``fit`` and ``injection_recovery`` (private).

In a terminal or Jupyter the bar is ``tqdm.auto``'s (the notebook widget needs
``ipywidgets``; without it tqdm draws a text bar). Elsewhere (a batch log, a pipe)
tqdm would write a refresh every 0.1 s, so a plain line is printed about every
``_PLAIN_INTERVAL`` seconds instead.
"""

import sys
import time

from tqdm.auto import tqdm

# deliberate: the gap between lines in a batch log; a log-readability choice, not a fit setting
_PLAIN_INTERVAL = 30.0


def _interactive():
    """Whether stderr is a terminal or the output goes to a Jupyter notebook."""
    if sys.stderr is not None and sys.stderr.isatty():
        return True
    ipython = sys.modules.get("IPython")
    shell = ipython.get_ipython() if ipython is not None else None
    return type(shell).__name__ == "ZMQInteractiveShell"


class _Plain:
    """The non-interactive bar: a line about every ``_PLAIN_INTERVAL`` s."""

    def __init__(self, total, desc):
        self.total, self.desc = total, desc
        self.n, self.postfix = 0, {}
        self.start = self.last = time.monotonic()

    def update(self, k=1):
        self.update_to(self.n + k)

    def update_to(self, n, **postfix):
        self.n = n
        self.postfix.update(postfix)
        now = time.monotonic()
        if now - self.last < _PLAIN_INTERVAL:
            return
        self.last = now
        elapsed = now - self.start
        rate = f", {elapsed / n:.3g} s/it" if n else ""
        extra = "".join(f", {k} {v:.6g}" for k, v in self.postfix.items())
        print(
            f"{self.desc}: {n}/{self.total}, {elapsed:.1f} s{rate}{extra}",
            flush=True,
        )

    def close(self):
        pass


class _Tqdm:
    """``tqdm`` behind ``update_to`` and ``close``."""

    def __init__(self, total, desc, leave):
        self._bar = tqdm(total=total, desc=desc, leave=leave)

    def update(self, k=1):
        self._bar.update(k)

    def update_to(self, n, **postfix):
        if postfix:
            self._bar.set_postfix(
                {k: f"{v:.6g}" for k, v in postfix.items()}, refresh=False
            )
        self._bar.update(n - self._bar.n)

    def close(self):
        self._bar.close()


def bar(total, desc, leave=True):
    """A progress bar of ``total`` steps: ``update_to(n, **postfix)``, ``update(k=1)`` and ``close()``.

    ``leave=False`` clears a terminal bar when it closes.
    """
    return _Tqdm(total, desc, leave) if _interactive() else _Plain(total, desc)
