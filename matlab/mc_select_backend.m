function [opts,reason] = mc_select_backend(model,N,opts)
%MC_SELECT_BACKEND Select a calibrated backend.

opts.backend = 'cpu';
opts.split = 0.72;

reason = 'cpu-fallback';

%% Require an experimentally calibrated profile

if ~isfield(opts,'backendProfile')

    reason = 'missing-calibration-profile';
    return;

end

p = opts.backendProfile;

requiredFields = {
    'modelName','modelArgs','kernelName', ...
    'gpuIndex','gpuName','gpuIndices','gpuNames', ...
    'coldGpuMinN','warmGpuMinN','warmDualMinN', ...
    'singleBatchSize','singleThreads', ...
    'dualBatchSize','dualThreads','dualSplit'
};

if ~isstruct(p) || ~isscalar(p) || ...
        ~all(isfield(p,requiredFields))

    reason = 'invalid-calibration-profile';
    return;

end

%% Preserve the requested numerical model

if ~isfield(model,'name') || ...
        ~isfield(model,'args64') || ...
        ~strcmp(opts.precision,'double') || ...
        ~strcmp(model.name,p.modelName) || ...
        ~isequal(model.args64,p.modelArgs)

    reason = 'uncalibrated-model-or-precision';
    return;

end

if ~isfield(model,'ptx64')

    reason = 'missing-ptx-kernel';
    return;

end

[~,kernelName] = fileparts(model.ptx64.file);

if ~strcmp(kernelName,p.kernelName)

    reason = 'uncalibrated-kernel';
    return;

end

if ~isfile(model.ptx64.file)

    reason = 'ptx-file-unavailable';
    return;

end

%% Small tasks do not require GPU inspection

if N < min(p.coldGpuMinN,p.warmGpuMinN)

    reason = 'small-task';
    return;

end

%% Inspect the existing pool without starting one

try

    pool = gcp('nocreate');

catch

    pool = [];

end

warmPool = ~isempty(pool) && ...
    isa(pool,'parallel.ProcessPool') && ...
    pool.NumWorkers == 2;

if warmPool

    gpuMinN = p.warmGpuMinN;

else

    gpuMinN = p.coldGpuMinN;

end

if N < gpuMinN

    reason = 'small-task';
    return;

end

%% Inspect GPU availability

try

    devices = gpuDeviceTable;

catch

    reason = 'gpu-unavailable';
    return;

end

i1 = find(devices.Index==p.gpuIndex);

if numel(i1)~=1

    reason = 'calibrated-gpu-unavailable';
    return;

end

if string(devices.Name(i1))~=string(p.gpuName)

    reason = 'uncalibrated-gpu';
    return;

end

if ~devices.DeviceAvailable(i1)

    reason = 'gpu-unavailable-or-unsupported';
    return;

end

%% Default GPU selection: calibrated single GPU

opts.backend = 'ptx';

opts.gpuIndex = p.gpuIndex;

opts.batchSize = p.singleBatchSize;

opts.ptxThreads = p.singleThreads;

reason = 'single-gpu';

%% Multi-GPU is allowed only with a compatible active pool

if ~warmPool || N < p.warmDualMinN
    return;
end

[found,idx] = ismember(p.gpuIndices,devices.Index);

if ~all(found)
    return;
end

names = string(devices.Name(idx));

if ~isequal(names(:),p.gpuNames(:))
    return;
end

if ~all(devices.DeviceAvailable(idx))
    return;
end

%% Select optimized Multi-GPU configuration

opts.backend = 'multiptx';

opts.gpuIndices = p.gpuIndices;

opts.batchSize = p.dualBatchSize;

opts.ptxThreads = p.dualThreads;

opts.poolMode = 'reuse';

opts.split = p.dualSplit;

reason = 'warm-multi-gpu';

end
