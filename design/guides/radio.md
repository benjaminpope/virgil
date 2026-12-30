# Radio interferometry

Read this before working on complex visibilities (`virgil.radio`,
`radio_clean`, `radio_toeplitz`).

- Start from the [user guide](../../docs/radio_interferometry.md); CLEAN is on
  [its own page](../../docs/radio_clean.md).
- `radio.ComplexVisData` holds the data (`read_ms` reads a measurement set).
  `fit_staged_nuisances` fits calibration nuisances in stages.
- These modules are provisional. `radio_clean`, `ComplexVisData`,
  `ComplexVisData.read_ms`, `fit_staged_nuisances` and the
  degrees-of-freedom rule for the regularization weight are **experimental**:
  check their results against an independent imager
  ([stability](../../docs/stability.md)).
- Departures from published practice are registered in
  [radio_imaging_innovations.md](../radio_imaging_innovations.md).
- Design notes: [antenna gains](../antenna_gains.md) and the
  [Toeplitz χ²](../toeplitz_likelihood.md).
