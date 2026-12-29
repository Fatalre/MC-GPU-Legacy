# Contributing

Use a feature branch and a pull request. Explain the physical or software behavior being changed, test environment, numerical tolerance and reason for that tolerance. Preserve deterministic test inputs and report errors by output; do not loosen tolerances just to pass a regression. Keep MATLAB and CUDA versions consistent and explicitly report FMA/precision changes. Test CPU and relevant GPU backends, checkpoint compatibility and fresh-clone instructions. Check that performance comparisons use comparable timing boundaries and precision.

Do not commit credentials, locally licensed MATLAB/NVIDIA components, unpublished experimental data, private paths, generated binaries, job checkpoints or large result files. Use appropriately licensed original contributions; preserve copyright notices. Do not move existing published tags. Include documentation and change notes for API/schema changes, and identify checkpoint incompatibility if engine/hash dependencies change.

See [reproducibility](docs/reproducibility.md) and [verification](docs/numerical_verification.md). This project is currently a release candidate; contributions do not imply experimental validation.
