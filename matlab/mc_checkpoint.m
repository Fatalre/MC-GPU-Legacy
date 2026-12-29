
function varargout = mc_checkpoint(action,varargin)

switch action

    case 'open'
        [varargout{1},varargout{2}] = openJob(varargin{:});

    case 'read'
        [varargout{1},varargout{2}] = readBlock(varargin{:});

    case 'write'
        writeBlock(varargin{:});

    otherwise
        error('Unknown checkpoint action.');

end

end


function [state,guard] = openJob(folder,P,kernel,args,nout,opts)

folder = char(java.io.File(folder).getCanonicalPath());

assert(~isempty(regexp(folder, ...
    '^/[A-Za-z0-9_./-]+$','once')), ...
    'Unsupported checkpoint path.');

if ~isfolder(folder)
    mkdir(folder);
end

% Operating system file lock
raf = java.io.RandomAccessFile( ...
    fullfile(folder,'job.lock'),'rw');

channel = raf.getChannel();

try
    lock = channel.tryLock();
catch ME
    channel.close();
    raf.close();
    rethrow(ME);
end

if isempty(lock)
    channel.close();
    raf.close();
    error('MCGPU:JobLocked','Checkpoint job is locked.');
end

guard = onCleanup(@() releaseLock(lock,channel,raf));

source = which(func2str(kernel));

assert(isfile(source), ...
    'Checkpoint requires a named kernel source file.');

cfg.schema = 1;
cfg.inputSize = size(P);
cfg.inputClass = class(P);
cfg.inputHash = shaData(P);

cfg.kernel = func2str(kernel);
cfg.kernelHash = shaFile(source);

cfg.engineHash = shaFile(which('mc_run'));
cfg.checkpointHash = shaFile(which('mc_checkpoint'));

cfg.args = args;
cfg.nout = nout;

cfg.backend = opts.backend;
cfg.precision = opts.precision;
cfg.batchSize = opts.batchSize;
cfg.gpuIndex = opts.gpuIndex;
cfg.gpuIndices = opts.gpuIndices;
cfg.split = opts.split;

cfg.dependencies = {};

if isfield(opts,'checkpointSources')

    sources = opts.checkpointSources;

    for k = 1:numel(sources)

        file = char(java.io.File( ...
            sources{k}).getCanonicalPath());

        assert(isfile(file));

        cfg.dependencies(end+1,:) = {file,shaFile(file)};

    end

end

manifest = fullfile(folder,'manifest.mat');

if isfile(manifest)

    old = load(manifest,'cfg');

    if ~isequaln(old.cfg,cfg)
        error('MCGPU:CheckpointMismatch', ...
            'Checkpoint parameters or source code changed.');
    end

    fprintf('Existing checkpoint validated.\n');

else

    payload.cfg = cfg;
    atomicSave(manifest,payload);

    fprintf('New checkpoint job created.\n');

end

state.folder = folder;
state.jobHash = shaFile(manifest);
state.nout = nout;
state.precision = opts.precision;

end


function [found,result] = readBlock(state,first,last)

file = blockPath(state,first,last);

found = isfile(file);
result = [];

if ~found
    return;
end

data = load(file);

assert(strcmp(data.jobHash,state.jobHash), ...
    'Checkpoint job hash mismatch.');

assert(data.first == first && data.last == last);

assert(isequal(size(data.result), ...
    [last-first+1,state.nout]));

assert(isa(data.result,state.precision));

assert(all(isfinite(data.result),'all'));

assert(strcmp(data.resultHash,shaData(data.result)), ...
    'Checkpoint data checksum mismatch.');

result = data.result;

fprintf('Recovered block: %d - %d\n',first,last);

end


function writeBlock(state,first,last,result)

file = blockPath(state,first,last);

assert(~isfile(file),'Checkpoint already exists.');

payload.first = first;
payload.last = last;
payload.result = result;
payload.resultHash = shaData(result);
payload.jobHash = state.jobHash;

atomicSave(file,payload);

fprintf('Checkpoint saved: %d - %d\n',first,last);

end


function file = blockPath(state,first,last)

file = fullfile(state.folder, ...
    sprintf('block_%09d_%09d.mat',first,last));

end


function atomicSave(file,payload)

folder = fileparts(file);

tmp = [tempname(folder) '.mat'];

save(tmp,'-struct','payload','-v7.3');

% Flush data, atomically rename, then flush directory
py = ['import os,sys; ' ...
    'f=os.open(sys.argv[1],os.O_RDONLY); ' ...
    'os.fsync(f); os.close(f); ' ...
    'os.replace(sys.argv[1],sys.argv[2]); ' ...
    'd=os.open(os.path.dirname(sys.argv[2]),' ...
    'os.O_RDONLY|os.O_DIRECTORY); ' ...
    'os.fsync(d); os.close(d)'];

cmd = sprintf('python3 -c ''%s'' "%s" "%s"', ...
    py,tmp,file);

[status,msg] = system(cmd);

assert(status == 0,'Atomic checkpoint failed: %s',msg);

end


function hash = shaFile(file)

fid = fopen(file,'rb');

assert(fid >= 0,'Cannot open file: %s',file);

cleanup = onCleanup(@() fclose(fid));

data = fread(fid,Inf,'*uint8');

hash = shaData(data);

end


function hash = shaData(data)

md = java.security.MessageDigest.getInstance('SHA-256');

bytes = typecast(data(:),'int8');

md.update(bytes);

digest = typecast(md.digest(),'uint8');

hash = lower(reshape(dec2hex(digest,2).',1,[]));

end


function releaseLock(lock,channel,raf)

lock.release();
channel.close();
raf.close();

end

