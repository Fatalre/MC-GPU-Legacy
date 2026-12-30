function [P,meta,U] = mc_sample_lhs(spec,N,seed,R)

% Reproducible randomized Latin hypercube sampling.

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

stream = RandStream('mt19937ar','Seed',seed);

U = zeros(N,d);

%% Randomized Latin hypercube

for j = 1:d

    permutation = randperm(stream,N).';

    jitter = rand(stream,N,1);

    U(:,j) = (permutation-1+jitter)/N;

end

U = min(max(U,eps/2),1-eps/2);

%% Distribution and correlation transformation

[P,Uc] = mc_transform_samples(U,spec,R);

%% Metadata

meta.method = 'latin-hypercube';

meta.generator = 'mt19937ar';

meta.seed = seed;

meta.N = N;

meta.dimension = d;

meta.specification = spec;

meta.latentGaussianCorrelation = R;

meta.correlationType = 'Gaussian copula';

meta.correlatedUniformSamples = Uc;

meta.prefixStable = false;

meta.randomized = true;

meta.stratificationDomain = ...
    'Independent base uniform samples';

meta.physicalMarginalStratificationGuaranteed = ...
    isequal(R,eye(d));

end
