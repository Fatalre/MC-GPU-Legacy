function [P,meta,U] = mc_sample(spec,N,seed,R)

validateattributes(N,{'numeric'}, ...
    {'scalar','integer','positive','finite'});

validateattributes(seed,{'numeric'}, ...
    {'scalar','integer','>=',0,'<=',2^32-1});

assert(isstruct(spec));
assert(~isempty(spec));

d = numel(spec);

if nargin<4 || isempty(R)
    R = eye(d);
end

% Dedicated random stream.
% Do not modify the global MATLAB RNG.

stream = RandStream('mt19937ar','Seed',seed);

% Generate realizations column by column.
% Preserve the same sample prefix if N increases.

U = rand(stream,d,N).';

U = min(max(U,eps/2),1-eps/2);

[P,Uc] = mc_transform_samples(U,spec,R);

meta.method = 'ordinary-monte-carlo';

meta.generator = 'mt19937ar';

meta.seed = seed;

meta.N = N;

meta.dimension = d;

meta.specification = spec;

meta.latentGaussianCorrelation = R;

meta.correlationType = 'Gaussian copula';

meta.correlatedUniformSamples = Uc;

meta.prefixStable = true;

end
