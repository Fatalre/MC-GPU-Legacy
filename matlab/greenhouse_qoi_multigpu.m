function [Q,diagnostics,info] = greenhouse_qoi_multigpu( ...
    P,U,x0,Ts,h,startRow,variant,split)

N = size(P,1);

assert(N>=2);
assert(gpuDeviceCount>=2);
assert(split>0 && split<1);

assert(ismember(char(variant),{'strict','fma'}));

pool = gcp('nocreate');

if isempty(pool)

    pool = parpool('Processes',2);

end

assert(pool.NumWorkers==2, ...
    'Exactly two MATLAB workers are required.');

assert(~isa(pool,'parallel.ThreadPool'), ...
    'A process-based MATLAB pool is required.');

n1 = max(1,min(N-1,round(N*split)));

timer = tic;

%% Distribute parameter rows

parts = Composite();

parts{1} = P(1:n1,:);
parts{2} = P(n1+1:end,:);

sourceDir = fileparts(mfilename('fullpath'));

spmd

    addpath(sourceDir);

    deviceID = labindex;

    devices = gpuDeviceTable;

    selected = devices.DeviceSelected & ...
        devices.Index==deviceID;

    if ~any(selected)

        d = gpuDevice(deviceID);

    else

        d = gpuDevice;

    end

    localTimer = tic;

    [Qlocal,Dlocal] = greenhouse_qoi_ptx( ...
        parts,U,x0,Ts,h,startRow,variant);

    wait(d);

    localSeconds = toc(localTimer);

    localInfo = struct( ...
        'DeviceIndex',deviceID, ...
        'GPU',d.Name, ...
        'Samples',size(parts,1), ...
        'Seconds',localSeconds);

end

%% Restore original realization ordering

Q = [Qlocal{1};Qlocal{2}];

diagnostics = [Dlocal{1};Dlocal{2}];

assert(size(Q,1)==N);
assert(height(diagnostics)==N);

info = struct();

info.TotalSeconds = toc(timer);

info.M6000Fraction = n1/N;

info.Workers = [localInfo{1};localInfo{2}];

end
