function [Q,diagnostics] = greenhouse_qoi_ptx( ...
    P,U,x0,Ts,h,startRow,variant)

variant = char(variant);

assert(ismember(variant,{'strict','fma'}));

validateattributes(P,{'double'}, ...
    {'2d','real','finite','nonempty'});

validateattributes(U,{'double'}, ...
    {'2d','real','finite','nonempty'});

assert(size(P,2)==31);
assert(size(U,2)==3);
assert(numel(x0)==9);
assert(all(isfinite(x0(:))));

N = size(P,1);
nHist = size(U,1);

validateattributes(startRow,{'numeric'}, ...
    {'scalar','integer','>=',1,'<=',nHist});

assert(Ts>0 && h>0);

nsub = round(Ts/h);

assert(nsub>=1 && abs(nsub*h-Ts)<1e-10);

base = fileparts(fileparts(mfilename('fullpath')));

ptx = fullfile(base,'bin', ...
    ['greenhouse9_qoi_' variant '.ptx']);

assert(isfile(ptx));

prototype = [
    'const double *, const double *, ' ...
    'const double *, double *, ' ...
    'int, int, int, int, double'
];

kern = parallel.gpu.CUDAKernel( ...
    ptx,prototype,'greenhouse_qoi64');

threads = 128;

kern.ThreadBlockSize = [threads 1 1];

kern.GridSize = [ceil(N/threads) 1 1];

Pg = gpuArray(P);
Ug = gpuArray(U);
X0g = gpuArray(double(x0(:)));

out = gpuArray.zeros(N,10,'double');

result = feval(kern, ...
    Pg,Ug,X0g,out, ...
    int32(N), ...
    int32(nHist), ...
    int32(nsub), ...
    int32(startRow-1), ...
    double(h));

result = gather(result);

Q = result(:,1:8);

diagnostics = table( ...
    result(:,9), ...
    result(:,10)==1 & ...
    all(isfinite(result),2), ...
    'VariableNames',{'EnergyClosure','Finite'});

end
