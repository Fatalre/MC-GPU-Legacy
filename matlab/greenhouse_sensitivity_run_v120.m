function [Q,diagnostics,info,P,X] = ...
    greenhouse_sensitivity_run_v120(C,W,folder,metadata)
% Verified FP64 greenhouse execution with checkpoints.

if ~isfolder(folder)
    mkdir(folder);
end

[P,X] = greenhouse_sensitivity_parameters_v120(W,C);

opts.batchSize = C.batchSize;

opts.gpuIndex = C.gpuIndex;

opts.metadata = {
    metadata, ...
    C.researchManifest, ...
    C.softwareManifest
};

opts.checkpointSources = {
    [mfilename('fullpath') '.m']
    which('greenhouse_sensitivity_context_v120')
    which('greenhouse_sensitivity_parameters_v120')
};

[state,guard] = greenhouse_mc_checkpoint_v10( ...
    'open',fullfile(folder,'checkpoint'), ...
    P,C.U,C.x0,C.Ts,C.h,C.startRow, ...
    C.variant,opts);

[Q,diagnostics,info] = ...
    greenhouse_mc_checkpoint_v10('run',state);

assert(isequal(size(Q),[size(W,1),C.Q]));

assert(all(isfinite(Q),'all'));

assert(all(diagnostics.Finite));

assert(all(isfinite(diagnostics.EnergyClosure)));

assert(all(diagnostics.EnergyClosure>=0));

assert(all(diagnostics.EnergyClosure<=1e-3));

clear guard;

end
