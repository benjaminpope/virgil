Run `tests/test_orbit_cells.py` on a single xdist worker (`xdist_group`), so its JAX compilations are not repeated on every worker; the macOS CI job was losing workers to memory exhaustion.
