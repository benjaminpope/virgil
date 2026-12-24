On a device without float64 (an Apple GPU), `fit` and other float64 steps run on the CPU, and `fit(dtype="float32")` accepts float64 data.
