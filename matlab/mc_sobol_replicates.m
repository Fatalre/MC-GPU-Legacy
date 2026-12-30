function [report,S,ST] = mc_sobol_replicates( ...
    modelFcn,D,N,seeds,method,alpha)
%MC_SOBOL_REPLICATES
% Independent randomized Sobol sensitivity studies.
%
% modelFcn accepts a normalized input matrix U
% and returns a model output matrix Y.

if nargin<5
    method = 'sobol';
end

if nargin<6
    alpha = 0.05;
end

assert(isa(modelFcn,'function_handle'));

validateattributes(D,{'numeric'}, ...
    {'scalar','finite','integer','positive'});

validateattributes(N,{'numeric'}, ...
    {'scalar','finite','integer','>=',2});

validateattributes(seeds,{'numeric'}, ...
    {'vector','real','finite','integer', ...
    '>=',0,'<=',2^32-1});

validateattributes(alpha,{'numeric'}, ...
    {'scalar','real','finite','>',0,'<',1});

seeds = double(seeds(:));

R = numel(seeds);

assert(R>=2, ...
    'MCGPU:InsufficientReplicates', ...
    'At least two replicates are required.');

assert(numel(unique(seeds))==R, ...
    'MCGPU:DuplicateReplicateSeeds', ...
    'Replicate seeds must be distinct.');

fprintf('\n========== SOBOL REPLICATE STUDY ==========\n');

fprintf('Method: %s\n',char(method));

fprintf('Dimensions: %d\n',D);

fprintf('Base sample size: %d\n',N);

fprintf('Replicates: %d\n',R);

fprintf('Evaluation budget: %d\n',R*N*(D+2));

timer = tic;

for r = 1:R

    [U,design] = mc_sobol_design( ...
        D,N,seeds(r),method);

    Y = modelFcn(U);

    Sr = mc_sobol_first_order(U,Y,design);

    STr = mc_sobol_total_order(U,Y,design);

    if r==1

        Q = size(Y,2);

        S = nan(D,Q,R);

        ST = nan(D,Q,R);

    end

    assert(size(Y,2)==Q, ...
        'MCGPU:OutputCountChanged', ...
        'Model output dimension changed.');

    S(:,:,r) = Sr;

    ST(:,:,r) = STr;

    fprintf('Replicate %d/%d | Seed %d\n', ...
        r,R,seeds(r));

end

report = mc_sobol_replicate_uncertainty( ...
    S,ST,seeds,alpha);

report.sampler = design.sampler;

report.baseSampleSize = N;

report.evaluationsPerReplicate = N*(D+2);

report.totalEvaluations = R*N*(D+2);

report.elapsedSeconds = toc(timer);

report.designMethod = design.method;

report.matlabRelease = version('-release');

fprintf('\nSOBOL REPLICATE STUDY COMPLETED\n');

end
