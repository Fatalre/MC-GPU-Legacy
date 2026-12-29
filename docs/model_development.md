# Developing a model

Each row is independent. Define named MATLAB kernels taking one input per P column followed by constant arguments, with exactly model.nout outputs. A CPU kernel receives whole column vectors and must return one column per output. The GPU arrayfun kernel receives scalars, must use supported MATLAB operations, and must have the same numerical meaning. Do not assume arbitrary ODE solvers or dynamic MATLAB code are supported on the GPU.

For example, create my_model64.m on the MATLAB path:

~~~matlab
function [y1,y2] = my_model64(a,b,k)
y1 = a.*k + b;
y2 = a.*b;
end
~~~

Then use:

~~~matlab
model.nout = 2;
model.kernel64 = @my_model64;
model.args64 = {2.0};
P = [1 2; 3 4; 5 6];
opts = struct('backend','cpu','precision','double');
[Y,~,~] = mc_run(model,P,opts);
assert(isequal(Y,[4 2; 10 12; 16 30]));
~~~

Add an explicit single kernel and single constants only after deciding on the precision policy. Check actual output class. The driver validates finite outputs but does not enforce physical admissibility of input parameters.

## Custom PTX

Provide a separate PTX kernel for each precision, using column-major matrices with parameter column j at offset j*N (zero-based). One thread per realization is the built-in example. Signature starts with const T* input, T* output, int N, followed by scalar arguments in descriptor order. Output column j likewise begins at j*N. Guard threads with i >= N and fill each output. The descriptor holds a PTX path, entry name, C prototype and cell array of typed scalar args; inspect model_rk4nine.m and cuda/mc_cuda9_ptx.cu. Update the MATLAB and PTX argument lists together; they have distinct ordering in the built-in model. Build for the tested architecture.

For checkpoints include all dependency files in opts.checkpointSources. The engine hashes only the selected named MATLAB kernel, engine/helper and explicitly declared dependencies (plus selected PTX automatically), not arbitrary transitive dependencies or external data.

## Physical model integration

Define equations, units, admissible parameters, forcing, initial/boundary conditions and quantities of interest before acceleration. Verify the CPU reference independently with exact solutions or trusted solvers. For PCM, account for latent heat, phase-transition interval, stiffness and energy balance. Compare step refinement and trajectories (extend kernel outputs or use separate instrumentation), then compare per-realization and distributional errors. Validate against independent experimental observations; UQ alone is not validation. Do not transfer the benchmark tolerances or speedups to a greenhouse model without testing.
