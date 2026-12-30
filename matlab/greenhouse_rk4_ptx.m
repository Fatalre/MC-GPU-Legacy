function [X,Y,E] = greenhouse_rk4_ptx( ...
    P,U,x0,Ts,h,precision,variant,stopRows)

precision = char(precision);
variant = char(variant);

assert(ismember(precision,{'single','double'}));
assert(ismember(variant,{'strict','fma'}));

N = size(P,1);
nHist = size(U,1);

nsub = round(Ts/h);

assert(nsub>=1 && abs(h*nsub-Ts)<1e-10);

assert(size(P,2)==31);
assert(size(U,2)==3);
assert(numel(x0)==9);

if nargin<8
    stopRows = nHist;
end

if isscalar(stopRows)
    stopRows = repmat(stopRows,N,1);
end

stopRows = stopRows(:);

assert(numel(stopRows)==N);

assert(all(stopRows>=1 & stopRows<=nHist));

assert(all(stopRows==floor(stopRows)));

base = fileparts(fileparts(mfilename('fullpath')));

ptx = fullfile(base,'bin', ...
    ['greenhouse9_' variant '.ptx']);

assert(isfile(ptx));

if strcmp(precision,'single')

    entry = 'greenhouse32';
    dtype = 'float';

else

    entry = 'greenhouse64';
    dtype = 'double';

end

prototype = sprintf([ ...
    'const %s *, const %s *, const %s *, ' ...
    'const int *, %s *, int, int, int, %s'], ...
    dtype,dtype,dtype,dtype,dtype);

kern = parallel.gpu.CUDAKernel( ...
    ptx,prototype,entry);

threads = 128;

kern.ThreadBlockSize = [threads 1 1];

kern.GridSize = [ceil(N/threads) 1 1];

Pg = gpuArray(cast(P,precision));

Ug = gpuArray(cast(U,precision));

X0g = gpuArray(cast(x0(:),precision));

Sg = gpuArray(int32(stopRows));

out = gpuArray.zeros(N,13,precision);

result = feval(kern, ...
    Pg,Ug,X0g,Sg,out, ...
    int32(N),int32(nHist),int32(nsub), ...
    cast(h,precision));

result = gather(result);

X = result(:,1:9);

Y = result(:,[1 10 3:6]);

E = result(:,11:13);

assert(all(isfinite(result),'all'));

end
