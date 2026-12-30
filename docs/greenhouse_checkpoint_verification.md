# Greenhouse checkpoint verification

Verification date: 2026-12-30.

## Verified environment

- MATLAB R2025b
- NVIDIA Quadro M6000
- Compute capability 5.2
- FP64 CUDA PTX with FMA
- RK4 timestep: 2.5 s
- Conditional greenhouse uncertainty quantification

## Full ensemble regression

A 10,000-realization Monte Carlo study was repeated using
the resumable greenhouse checkpoint engine.

All input parameters, eight quantities of interest,
energy closure values and statistical results matched
the original ensemble exactly.

All five checkpoint blocks were recovered without
additional numerical computation.

## Fault injection

- Missing checkpoint block: recovered.
- Modified numerical payload: rejected.
- Modified parameters: rejected.
- Modified batch size: rejected.
- Modified study metadata: rejected.
- Modified forcing history: rejected.
- Modified source dependency: rejected.
- Competing process: rejected by operating-system lock.
- Lock release after process termination: passed.
- External SIGKILL recovery: passed.

The external crash test used 256 realizations.
One block containing 64 realizations was recovered.
Three blocks containing 192 realizations were recomputed.

Maximum difference against the reference QoIs: zero.

## Limitations

Physical power-loss recovery was not tested.

The checkpoint results establish computational recovery
and numerical consistency, not independent experimental
validation of the greenhouse model.
