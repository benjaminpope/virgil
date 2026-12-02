Fix a crash in the last stage of `ImagingPipeline` on projected (kernel, DISCO) or AMI lattice data: `OIData.select(observables=...)` alone no longer splits the samples.
