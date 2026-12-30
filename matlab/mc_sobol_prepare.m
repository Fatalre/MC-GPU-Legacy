function [YA,YB,YAB,meta] = mc_sobol_prepare(U,Y,design)
%MC_SOBOL_PREPARE Validate design and normalize outputs.

validateattributes(U,{'double'}, ...
    {'2d','real','finite','nonempty','>',0,'<',1});

validateattributes(Y,{'double','single'}, ...
    {'2d','real','finite','nonempty'});

assert(isstruct(design) && isscalar(design));

required = {
    'method','sampler','D','N','seed', ...
    'layout','independentInputs', ...
    'evaluationBudget'
};

assert(all(isfield(design,required)), ...
    'MCGPU:InvalidSobolDesign', ...
    'Incomplete Sobol design metadata.');

assert(strcmp(design.method,'sobol-pick-freeze'));

assert(strcmp(design.layout,'A-B-AB'));

assert(isequal(design.independentInputs,true), ...
    'MCGPU:DependentSobolInputs', ...
    'Standard Sobol indices require independent inputs.');

D = design.D;
N = design.N;

validateattributes(D,{'numeric'}, ...
    {'scalar','finite','integer','positive'});

validateattributes(N,{'numeric'}, ...
    {'scalar','finite','integer','>=',2});

budget = N*(D+2);

assert(design.evaluationBudget==budget);

assert(isequal(size(U),[budget,D]), ...
    'MCGPU:InvalidSobolDesign', ...
    'Invalid design matrix dimensions.');

assert(size(Y,1)==budget, ...
    'MCGPU:SampleCountMismatch', ...
    'Design and output row counts must match.');

%% Validate hybrid matrices

A = U(1:N,:);
B = U(N+1:2*N,:);

for i = 1:D

    rows = (i+1)*N+(1:N);

    AB = U(rows,:);

    expected = A;

    expected(:,i) = B(:,i);

    assert(isequal(AB,expected), ...
        'MCGPU:InvalidSobolHybrid', ...
        'Hybrid matrix %d is inconsistent.',i);

end

%% FP64 output scaling

Y = double(Y);

Q = size(Y,2);

scale = max(abs(Y),[],1);

scale(scale==0) = 1;

Y = Y./scale;

YA = Y(1:N,:);
YB = Y(N+1:2*N,:);

YAB = reshape(Y(2*N+1:end,:),N,D,Q);

%% Pooled reference variance

V = var([YA;YB],1,1);

valid = isfinite(V) & V>0;

%% Metadata

meta.design = design;

meta.D = D;
meta.N = N;
meta.Q = Q;

meta.evaluationBudget = budget;

meta.outputScale = scale;

meta.normalizedVariance = V;

meta.validOutputs = valid;

meta.undefinedOutputs = ~valid;

meta.varianceConvention = 'pooled-population';

meta.statisticsPrecision = 'double';

end
