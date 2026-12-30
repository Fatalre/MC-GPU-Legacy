function [U,design] = mc_sobol_design(D,N,seed,method)
%MC_SOBOL_DESIGN Pick-freeze design for independent inputs.
%
% Row layout: A; B; AB_1; ...; AB_D.
% AB_i is A with column i replaced by column i of B.

validateattributes(D,{'numeric'}, ...
    {'scalar','real','finite','integer','positive'});

validateattributes(N,{'numeric'}, ...
    {'scalar','real','finite','integer','>=',2});

validateattributes(seed,{'numeric'}, ...
    {'scalar','integer','>=',0,'<=',2^32-1});

D = double(D);
N = double(N);

if nargin<4
    method = 'sobol';
end

method = lower(string(method));

assert(isscalar(method) && ...
    any(method==["mc","sobol"]), ...
    'MCGPU:InvalidSobolSampler', ...
    'Supported methods are mc and sobol.');

%% Joint 2D-dimensional independent design

spec = repmat(struct( ...
    'name','UnitUniform', ...
    'distribution','uniform', ...
    'lower',0, ...
    'upper',1, ...
    'parameters',[]),1,2*D);

switch method

    case "mc"

        [~,~,W] = mc_sample(spec,N,seed);

    case "sobol"

        [~,~,W] = mc_sample_sobol(spec,N,seed);

end

A = W(:,1:D);
B = W(:,D+1:2*D);

%% Assemble pick-freeze matrices

budget = N*(D+2);

U = zeros(budget,D);

U(1:N,:) = A;
U(N+1:2*N,:) = B;

for i = 1:D

    AB = A;

    AB(:,i) = B(:,i);

    rows = (i+1)*N+(1:N);

    U(rows,:) = AB;

end

%% Metadata

design.method = 'sobol-pick-freeze';

design.sampler = char(method);

design.D = D;
design.N = N;
design.seed = seed;

design.layout = 'A-B-AB';

design.independentInputs = true;

design.normalizedInputs = true;

design.jointDimension = 2*D;

design.evaluationBudget = budget;

design.matlabRelease = version('-release');

end
