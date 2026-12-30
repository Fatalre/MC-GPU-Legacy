function [X,Y] = greenhouse_rk4_multigpu64(P,U,x0,Ts,h,split)

pool = gcp('nocreate');

assert(~isempty(pool) && pool.NumWorkers==2);

assert(size(P,1)>=2);

assert(split>0 && split<1);

N = size(P,1);

n1 = min(N-1,max(1,round(N*split)));

Pc = Composite();

Pc{1} = P(1:n1,:);
Pc{2} = P(n1+1:end,:);

spmd

    [Xlocal,Ylocal] = greenhouse_rk4_gpu64( ...
        Pc,U,x0,Ts,h);

end

X = [Xlocal{1};Xlocal{2}];

Y = [Ylocal{1};Ylocal{2}];

assert(isequal(size(X),[N 9]));
assert(isequal(size(Y),[N 6]));

assert(all(isfinite(X),'all'));
assert(all(isfinite(Y),'all'));

end
