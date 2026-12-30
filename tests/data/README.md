# Test data

- `candid_injection_null.npz`: see `tests/test_injection_limits.py`.
- `closure_null_trap.npz`: a 12×12 image (`log_b`, 30 mas pixels) stuck where a
  visibility is zero, and the simulated V² (`vis`) and closure phases (`phi`) of
  `nrm_oidata()` it was fitted to with `MaxEntropy(10)`. See
  `tests/test_kkt_report.py`.
- `gaia_dr4_epoch_fixture.vot`: seven transits of the Gaia DR4 `epoch_astrometry`
  table of Gaia DR4 1386158505321789696 (HIP 79101), retrieved from the ESA Gaia
  archive on 2026-12-02 with the single-source DataLink service
  (`RETRIEVAL_TYPE=EPOCH_ASTROMETRY`, `DATA_STRUCTURE=DATAMODEL_STANDARD`) and
  trimmed to those rows with astropy, which re-serialised the XML; the values,
  PARAMs and column definitions are the archive's. It tests
  `virgil.orbits.GaiaEpochAstrometry.from_votable` on the public file layout.

  This product has made use of data from the European Space Agency (ESA)
  mission Gaia (https://www.cosmos.esa.int/gaia), processed by the Gaia Data
  Processing and Analysis Consortium (DPAC,
  https://www.cosmos.esa.int/web/gaia/dpac/consortium). Gaia data are released
  under the Creative Commons Attribution-ShareAlike 3.0 IGO licence (CC BY-SA
  3.0 IGO).
- `likelihood_golden.npz`: virgil's own output at commit 97a6523, a temporary
  refactor pin to delete after 0.5.0. See `tests/test_likelihood_golden.py`.
- `pipeline_0.4.2/`: one small run folder per pipeline (binary, star, disk gp and
  rings, image, orbit), written by virgil 0.4.2 (tag `v0.4.2`) with
  `make_fixture.py`, on three-telescope data (so the data hash is the same on
  every platform); PNGs and notebooks are empty placeholders. It tests that a
  0.4.2 run folder loads and resumes (`tests/test_pipeline_042_roundtrip.py`).
