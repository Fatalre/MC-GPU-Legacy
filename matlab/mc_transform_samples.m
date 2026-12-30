function [P,Uc] = mc_transform_samples(U,spec,R)

validateattributes(U,{'double'}, ...
    {'2d','real','finite','nonempty','>',0,'<',1});

d = size(U,2);

assert(isstruct(spec));
assert(numel(spec)==d);

if nargin<3 || isempty(R)
    R = eye(d);
end

validateattributes(R,{'double'}, ...
    {'size',[d d],'real','finite'});

assert(max(abs(R-R.'),[],'all')<1e-12, ...
    'Correlation matrix must be symmetric.');

assert(all(abs(diag(R)-1)<1e-12), ...
    'Correlation matrix must have unit diagonal.');

R = (R+R.')/2;

[L,flag] = chol(R,'lower');

assert(flag==0, ...
    'Correlation matrix must be positive definite.');

%% Gaussian copula

if isequal(R,eye(d))

    Uc = U;

else

    Z = -sqrt(2)*erfcinv(2*U);

    Z = Z*L.';

    Uc = 0.5*erfc(-Z/sqrt(2));

    Uc = min(max(Uc,eps/2),1-eps/2);

end

%% Marginal distributions

P = zeros(size(U));

for j = 1:d

    s = spec(j);

    u = Uc(:,j);

    lo = s.lower;
    hi = s.upper;

    assert(isscalar(lo) && isscalar(hi));
    assert(isreal(lo) && isreal(hi));
    assert(lo<hi,'Invalid parameter bounds.');

    args = s.parameters;

    switch lower(char(s.distribution))

        case 'uniform'

            assert(isfinite(lo) && isfinite(hi));
            assert(isempty(args));

            x = (1-u)*lo+u*hi;

        case 'normal'

            assert(numel(args)==2);

            mu = args(1);
            sigma = args(2);

            assert(isfinite(mu));
            assert(isfinite(sigma) && sigma>0);

            x = truncatedNormal(u,mu,sigma,lo,hi);

        case 'lognormal'

            assert(numel(args)==2);
            assert(lo>=0);

            mu = args(1);
            sigma = args(2);

            assert(isfinite(mu));
            assert(isfinite(sigma) && sigma>0);

            x = exp(truncatedNormal( ...
                u,mu,sigma,log(lo),log(hi)));

        case 'triangular'

            assert(numel(args)==1);
            assert(isfinite(lo) && isfinite(hi));

            mode = args(1);

            assert(mode>=lo && mode<=hi);

            c = (mode-lo)/(hi-lo);

            x = zeros(size(u));

            idx = u<c;

            x(idx) = lo+sqrt( ...
                u(idx)*(hi-lo)*(mode-lo));

            x(~idx) = hi-sqrt( ...
                (1-u(~idx))*(hi-lo)*(hi-mode));

        otherwise

            error('MCGPU:UnknownDistribution', ...
                'Unsupported distribution: %s', ...
                s.distribution);

    end

    assert(all(isfinite(x)), ...
        'Nonfinite generated parameter.');

    assert(all(x>=lo & x<=hi), ...
        'Generated parameter outside bounds.');

    P(:,j) = x;

end

end


function x = truncatedNormal(u,mu,sigma,lo,hi)

a = (lo-mu)/sigma;

b = (hi-mu)/sigma;

assert(a<b);

if a>=0

    % Survival probabilities avoid cancellation
    % when truncating in the positive tail.

    qa = 0.5*erfc(a/sqrt(2));

    qb = 0.5*erfc(b/sqrt(2));

    assert(qa>qb, ...
        'Truncation interval is numerically unresolved.');

    q = (1-u)*qa+u*qb;

    z = sqrt(2)*erfcinv(2*q);

else

    pa = 0.5*erfc(-a/sqrt(2));

    pb = 0.5*erfc(-b/sqrt(2));

    assert(pb>pa, ...
        'Truncation interval is numerically unresolved.');

    p = (1-u)*pa+u*pb;

    z = -sqrt(2)*erfcinv(2*p);

end

x = mu+sigma*z;

end
