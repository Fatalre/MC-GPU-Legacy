
function [Y,stats,info] = mc_run(model,P,opts)

if nargin < 3
    opts = struct();
end

defaults = struct( ...
    'backend','gpu', ...
    'precision','double', ...
    'gpuIndex',1, ...
    'gpuIndices',[1 2], ...
    'split',0.72, ...
    'batchSize',100000, ...
    'checkpointDir','', ...
    'stopAfterBlocks',Inf, ...
    'ptxThreads',128);

fields = fieldnames(defaults);

for i = 1:numel(fields)
    key = fields{i};
    if ~isfield(opts,key)
        opts.(key) = defaults.(key);
    end
end

validateattributes(P,{'numeric'}, ...
    {'2d','nonempty','real','finite'});

validateattributes(opts.batchSize,{'numeric'}, ...
    {'scalar','integer','positive','finite'});

validateattributes(model.nout,{'numeric'}, ...
    {'scalar','integer','positive'});

validateattributes(opts.split,{'numeric'}, ...
    {'scalar','>',0,'<',1});

backend = char(opts.backend);
precision = char(opts.precision);

N = size(P,1);

switch precision
    case 'double'
        kernel = model.kernel64;
        args = model.args64;

    case 'single'
        kernel = model.kernel32;
        args = model.args32;

    otherwise
        error('Unsupported precision.');
end

P = cast(P,precision);

checkpointArgs = args;

isPTX = ismember(backend,{'ptx','multiptx'});

if isPTX

    if strcmp(precision,'single')
        spec = model.ptx32;
    else
        spec = model.ptx64;
    end

    spec.file = char(java.io.File( ...
        spec.file).getCanonicalPath());

    assert(isfile(spec.file), ...
        'PTX file not found.');

    threads = opts.ptxThreads;

    validateattributes(threads,{'numeric'}, ...
        {'scalar','integer','positive','<=',1024});

    if ~isfield(opts,'checkpointSources')
        opts.checkpointSources = {};
    end

    opts.checkpointSources = ...
        [opts.checkpointSources(:);{spec.file}];

    checkpointArgs = {args,spec,threads};

end

Y = zeros(N,model.nout,precision);

wallTimer = tic;

useCheckpoint = ~isempty(opts.checkpointDir);

resumedBlocks = 0;
newBlocks = 0;

if useCheckpoint
    [cp,cpGuard] = mc_checkpoint('open', ...
        opts.checkpointDir,P,kernel, ...
        checkpointArgs,model.nout,opts);
end

switch backend

    case 'cpu'

    case {'gpu','ptx'}

        gpuDevice(opts.gpuIndex);

        if strcmp(backend,'ptx')
            ptxKernel = makePTX(spec,threads);
        end

    case {'multigpu','multiptx'}

        assert(gpuDeviceCount >= 2, ...
            'Two GPUs are required.');

        assert(isempty(gcp('nocreate')), ...
            'Close the existing parallel pool first.');

        devices = opts.gpuIndices;

        assert(numel(unique(devices)) == 2);

        pool = parpool('Processes',2);
        cleanup = onCleanup(@() delete(pool));

        spmd
            dev = gpuDevice(devices(spmdIndex));

            fprintf('Worker %d: %s\n', ...
                spmdIndex,dev.Name);
        end

        if strcmp(backend,'multiptx')

            spmd
                ptxKernel = makePTX(spec,threads);
            end

        end

    otherwise

        error('Unsupported backend: %s',backend);

end

computeTimer = tic;

for first = 1:opts.batchSize:N

    last = min(first + opts.batchSize - 1,N);

    idx = first:last;

    block = P(idx,:);

    loaded = false;

    if useCheckpoint
        [loaded,result] = mc_checkpoint('read',cp,first,last);
    end

    if ~loaded

    switch backend

        case 'cpu'

            result = evaluateBlock( ...
                kernel,block,args,model.nout, ...
                false,precision);

        case 'gpu'

            result = evaluateBlock( ...
                kernel,block,args,model.nout, ...
                true,precision);

        case 'ptx'

            result = evaluatePTX( ...
                ptxKernel,block,spec.args, ...
                model.nout,precision,threads);

        case {'multigpu','multiptx'}

            n1 = round(size(block,1)*opts.split);

            Pparts = Composite();

            Pparts{1} = block(1:n1,:);
            Pparts{2} = block(n1+1:end,:);

            nout = model.nout;

            if strcmp(backend,'multiptx')

                spmd
                    localY = evaluatePTX( ...
                        ptxKernel,Pparts,spec.args, ...
                        nout,precision,threads);
                end

            else

                spmd
                    localY = evaluateBlock( ...
                        kernel,Pparts,args,nout, ...
                        true,precision);
                end

            end

            result = [localY{1};localY{2}];

    end

    end

    assert(isequal(size(result), ...
        [numel(idx),model.nout]));

    assert(all(isfinite(result),'all'), ...
        'Non-finite result detected.');

    if loaded

        resumedBlocks = resumedBlocks + 1;

    else

        if useCheckpoint
            mc_checkpoint('write',cp,first,last,result);
        end

        newBlocks = newBlocks + 1;

    end

    Y(idx,:) = result;

    fprintf('Completed: %d / %d (%.1f%%)\n', ...
        last,N,100*last/N);

    if ~loaded && newBlocks >= opts.stopAfterBlocks
        error('MCGPU:TestInterrupt', ...
            'Simulated interruption after checkpoint.');
    end

end

info.computeSeconds = toc(computeTimer);
info.resumedBlocks = resumedBlocks;
info.newBlocks = newBlocks;

% Statistical calculations in double precision

D = double(Y);

stats.mean = mean(D,1);
stats.std = std(D,0,1);
stats.min = min(D,[],1);
stats.max = max(D,[],1);

S = sort(D,1);

q = max(1,ceil([0.025 0.5 0.975]*N));

stats.p025 = S(q(1),:);
stats.median = S(q(2),:);
stats.p975 = S(q(3),:);

info.N = N;
info.backend = backend;
info.precision = precision;
info.batchSize = opts.batchSize;
info.wallSeconds = toc(wallTimer);
info.samplesPerSecond = N/info.computeSeconds;

fprintf('\nMC-GPU calculation completed.\n');
fprintf('Backend: %s\n',backend);
fprintf('Precision: %s\n',precision);
fprintf('Compute time: %.6f s\n',info.computeSeconds);

end


function Y = evaluateBlock(kernel,P,args,nout,useGPU,precision)

if isempty(P)
    Y = zeros(0,nout,precision);
    return;
end

inputs = num2cell(P,1);

out = cell(1,nout);

if useGPU

    inputs = cellfun(@gpuArray,inputs, ...
        'UniformOutput',false);

    [out{:}] = arrayfun(kernel,inputs{:},args{:});

    Y = gather([out{:}]);

else

    [out{:}] = kernel(inputs{:},args{:});

    Y = [out{:}];

end

assert(isa(Y,precision), ...
    'Unexpected numerical precision.');

end



function kern = makePTX(spec,threads)

kern = parallel.gpu.CUDAKernel( ...
    spec.file,spec.prototype,spec.entry);

kern.ThreadBlockSize = [threads 1 1];

end


function Y = evaluatePTX( ...
    kern,P,args,nout,precision,threads)

N = size(P,1);

if N == 0
    Y = zeros(0,nout,precision);
    return;
end

kern.GridSize = [ceil(N/threads) 1 1];

Pg = gpuArray(P);

out = gpuArray.zeros(N,nout,precision);

Yg = feval(kern,Pg,out,int32(N),args{:});

Y = gather(Yg);

assert(isa(Y,precision), ...
    'Unexpected PTX output precision.');

end
