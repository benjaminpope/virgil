CI: pytest-xdist >= 3.9.0 and `--max-worker-restart 1` on Linux, so a test killed by its timeout fails by name instead of hanging the nightly to the 90-minute cap (CI only; no user-visible change).
