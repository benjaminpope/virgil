"""TEMPORARY (C1): a deliberate hang, to show a Linux native stack in CI. Removed before merge."""

import time

import pytest


@pytest.mark.timeout(40)
def test_deliberate_hang():
    time.sleep(120)
