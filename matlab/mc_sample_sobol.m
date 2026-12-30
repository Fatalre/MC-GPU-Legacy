function [P,meta,U] = mc_sample_sobol(spec,N,seed,R)

% Reproducible randomized Sobol QMC sampling.

validateattributes(N,{'numeric'}, ...
    {'scalar','integer','positive','finite'});

validateattributes(seed,{'numeric'}, ...
    {'scalar','integer','>=',0,'<=',2^32-1});

assert(isstruct(spec));
assert(~isempty(spec));

N = double(N);

m = log2(N);

assert(N>=2 && m==floor(m), ...
    'Sobol sample size must be a power of two.');

d = numel(spec);

if nargin<4 || isempty(R)
    R = eye(d);
end

assert(exist('sobolset','file')~=0, ...
    'Statistics and Machine Learning Toolbox is required.');

%% Preserve caller RNG state

previousRNG = rng;

rngGuard = onCleanup(@() rng(previousRNG));

rng(seed,'twister');

%% Randomized Sobol design

points = sobolset(d, ...
    'Skip',0, ...
    'Leap',0, ...
    'PointOrder','standard');

points = scramble(points,'MatousekAffineOwen');

U = net(points,N);

% Protect inverse CDFs from exact endpoints.

U = min(max(U,eps/2),1-eps/2);

clear rngGuard;

%% Common marginal transformation

[P,Uc] = mc_transform_samples(U,spec,R);

%% Metadata

meta.method = 'scrambled-sobol';

meta.generator = 'MATLAB sobolset';

meta.scramble = 'MatousekAffineOwen';

meta.seed = seed;

meta.N = N;

meta.dimension = d;

meta.exponent = m;

meta.specification = spec;

meta.latentGaussianCorrelation = R;

meta.correlationType = 'Gaussian copula';

meta.correlatedUniformSamples = Uc;

meta.prefixStable = true;

meta.randomized = true;

meta.skip = 0;

meta.leap = 0;

meta.pointOrder = 'standard';

meta.matlabRelease = version('-release');

end
