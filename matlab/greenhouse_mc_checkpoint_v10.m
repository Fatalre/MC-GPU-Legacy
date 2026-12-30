function varargout = greenhouse_mc_checkpoint_v10(action,varargin)

switch action

    case 'open'
        [varargout{1},varargout{2}] = openJob(varargin{:});

    case 'run'
        [varargout{1},varargout{2},varargout{3}] = ...
            runJob(varargin{:});

    otherwise
        error('MCGPU:UnknownAction','Unknown action.');

end

end


function [state,guard] = openJob( ...
    folder,P,U,x0,Ts,h,startRow,variant,opts)

validateattributes(P,{'double'}, ...
    {'2d','real','finite','nonempty'});

assert(size(P,2)==31);
assert(size(U,2)==3);
assert(numel(x0)==9);

assert(all(isfinite(U),'all'));
assert(all(isfinite(x0),'all'));

validateattributes(opts.batchSize,{'numeric'}, ...
    {'scalar','integer','positive'});

variant = char(variant);

assert(ismember(variant,{'strict','fma'}));

root = fileparts(fileparts(mfilename('fullpath')));

ptxFile = fullfile(root,'bin', ...
    ['greenhouse9_qoi_' variant '.ptx']);

assert(isfile(ptxFile), ...
    'Required PTX file not found.');

dependencies = {
    [mfilename('fullpath') '.m']
    ptxFile
};

if isfield(opts,'checkpointSources')

    dependencies = [
        dependencies
        opts.checkpointSources(:)
    ];

end

metadata = {};

if isfield(opts,'metadata')

    metadata = opts.metadata;

end

args = {
    U,x0,Ts,h,startRow,variant, ...
    1e-3,metadata
};

cpOpts.backend = 'ptx';
cpOpts.precision = 'double';

cpOpts.batchSize = opts.batchSize;

cpOpts.gpuIndex = opts.gpuIndex;
cpOpts.gpuIndices = opts.gpuIndex;

cpOpts.split = 1;

cpOpts.checkpointSources = dependencies;

[cp,guard] = mc_checkpoint('open', ...
    folder,P,@greenhouse_qoi_ptx,args,11,cpOpts);

state.cp = cp;

state.P = P;
state.U = U;
state.x0 = x0;
state.Ts = Ts;
state.h = h;
state.startRow = startRow;
state.variant = variant;
state.batchSize = opts.batchSize;
state.gpuIndex = opts.gpuIndex;

end


function [Q,diagnostics,info] = runJob(state,stopAfterBlocks)

if nargin<2
    stopAfterBlocks = Inf;
end

assert(isscalar(stopAfterBlocks));
assert(stopAfterBlocks>=1);
assert(isinf(stopAfterBlocks) || ...
    stopAfterBlocks==floor(stopAfterBlocks));

N = size(state.P,1);

Q = nan(N,8);

energyClosure = nan(N,1);

finite = false(N,1);

computeSeconds = 0;

newBlocks = 0;
recoveredBlocks = 0;

d = gpuDevice(state.gpuIndex);

wallTimer = tic;

for first = 1:state.batchSize:N

    last = min(first+state.batchSize-1,N);

    idx = first:last;

    [found,B] = mc_checkpoint( ...
        'read',state.cp,first,last);

    if ~found

        timer = tic;

        [q,diag] = greenhouse_qoi_ptx( ...
            state.P(idx,:), ...
            state.U,state.x0, ...
            state.Ts,state.h,state.startRow, ...
            state.variant);

        wait(d);

        seconds = toc(timer);

        B = [
            double(q), ...
            double(diag.EnergyClosure(:)), ...
            double(diag.Finite(:)), ...
            repmat(seconds,numel(idx),1)
        ];

        validateBlock(B,numel(idx));

        mc_checkpoint('write', ...
            state.cp,first,last,B);

        newBlocks = newBlocks+1;

    else

        recoveredBlocks = recoveredBlocks+1;

    end

    validateBlock(B,numel(idx));

    Q(idx,:) = B(:,1:8);

    energyClosure(idx) = B(:,9);

    finite(idx) = logical(B(:,10));

    computeSeconds = computeSeconds+B(1,11);

    fprintf('Completed: %d/%d (%.1f%%)\n', ...
        last,N,100*last/N);

    if ~found && newBlocks>=stopAfterBlocks

        error('MCGPU:TestInterrupt', ...
            'Controlled checkpoint interruption.');

    end

end

assert(all(finite));
assert(all(isfinite(Q),'all'));

diagnostics = table( ...
    energyClosure,finite, ...
    'VariableNames',{'EnergyClosure','Finite'});

info.computeSeconds = computeSeconds;

info.wallSeconds = toc(wallTimer);

info.newBlocks = newBlocks;

info.resumedBlocks = recoveredBlocks;

fprintf('\nNew blocks: %d\n',newBlocks);

fprintf('Recovered blocks: %d\n',recoveredBlocks);

fprintf('Maximum energy closure: %.12e\n', ...
    max(energyClosure));

fprintf('Compute time: %.6f s\n',computeSeconds);

fprintf('Current wall time: %.6f s\n', ...
    info.wallSeconds);

end


function validateBlock(B,n)

assert(isa(B,'double'));

assert(isequal(size(B),[n,11]));

assert(all(isfinite(B),'all'));

assert(all(B(:,9)>=0));

assert(all(B(:,9)<=1e-3));

assert(all(B(:,10)==1));

assert(all(B(:,11)>=0));

assert(all(B(:,11)==B(1,11)));

end
