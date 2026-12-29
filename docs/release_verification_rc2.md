# Release Candidate 2 Verification

Test date: 2026-12-29.

## Clean-build verification

The repository was cloned into a new directory.
CUDA artifacts were compiled from source.

All six regression and demonstration scripts completed
successfully, including CPU, GPU, multi-GPU, direct PTX,
checkpoint recovery and automatic backend selection.

## External process recovery

- Sample count: 100000
- Batch size: 2048
- Integration steps: 1440
- Backend: strict CUDA PTX
- Precision: FP64
- Process termination: SIGKILL
- Exit code: -9
- Persisted blocks: 2
- Recovered samples: 4096
- Newly computed blocks: 47
- Maximum CPU-reference difference: 0 K

The calculation was successfully resumed in a new
MATLAB process.

## Limitations

The test demonstrates recovery from abrupt process
termination on the tested Linux filesystem.

Physical power-loss recovery has not been tested.
Experimental validation of application-specific physical
models remains the responsibility of the researcher.
