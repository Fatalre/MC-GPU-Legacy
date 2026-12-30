function F = mc_sobol_benchmark_functions
%MC_SOBOL_BENCHMARK_FUNCTIONS
% Analytical benchmarks for independent-input
% variance-based sensitivity analysis.

%% Ishigami function

a = 7;
b = 0.1;

V1 = 0.5*(1+b*pi^4/5)^2;

V2 = a^2/8;

V13 = 8*b^2*pi^8/225;

V = V1+V2+V13;

S = [V1;V2;0]/V;

ST = [V1+V13;V2;V13]/V;

F(1).name = 'Ishigami';

F(1).D = 3;

F(1).evaluate = @(U) ishigami(U,a,b);

F(1).variance = V;

F(1).mean = a/2;

F(1).firstOrder = S;

F(1).totalOrder = ST;

F(1).interaction = ST-S;

assert(abs(sum(S)+V13/V-1)<1e-12);

%% Sobol G-function

g = [0 1 4 9 19 99];

D = numel(g);

v = 1./(3*(1+g).^2);

V = prod(1+v)-1;

S = v(:)/V;

ST = zeros(D,1);

for i = 1:D

    other = setdiff(1:D,i);

    ST(i) = v(i)*prod(1+v(other))/V;

end

F(2).name = 'SobolG';

F(2).D = D;

F(2).evaluate = @(U) sobolG(U,g);

F(2).variance = V;

F(2).mean = 1;

F(2).firstOrder = S;

F(2).totalOrder = ST;

F(2).interaction = ST-S;

%% Analytical consistency

for k = 1:numel(F)

    assert(F(k).variance>0);

    assert(all(F(k).firstOrder>=0));

    assert(all(F(k).totalOrder>=F(k).firstOrder));

    assert(all(F(k).totalOrder<=1));

    assert(sum(F(k).firstOrder)<=1+1e-12);

    assert(sum(F(k).totalOrder)>=1-1e-12);

end

end


function Y = ishigami(U,a,b)

X = 2*pi*U-pi;

Y = sin(X(:,1)) ...
    + a*sin(X(:,2)).^2 ...
    + b*X(:,3).^4.*sin(X(:,1));

end


function Y = sobolG(U,a)

Y = prod((abs(4*U-2)+a)./(1+a),2);

end
