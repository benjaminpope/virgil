On an Apple GPU, `laplace_samples` now runs inside a GPU scope, and `fit`, `log_evidence`, `kkt_report` and `newton_polish` accept arrays left on the GPU with `jax.device_put`.
