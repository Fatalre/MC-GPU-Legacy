function [R,meta] = mc_sensitivity_prcc(P,Y)
%MC_SENSITIVITY_PRCC Partial rank correlation.
%
% Each input-output association is evaluated
% after controlling for all other nonconstant
% input parameters.
%
% P: N-by-D input matrix.
% Y: N-by-Q output matrix.
% R: D-by-Q partial rank correlation matrix.
%
% Rank-deficient designs are conservatively rejected.

validateattributes(P,{'double','single'}, ...
    {'2d','real','finite','nonempty'});

validateattributes(Y,{'double','single'}, ...
    {'2d','real','finite','nonempty'});

[N,D] = size(P);

Q = size(Y,2);

assert(size(Y,1)==N, ...
    'MCGPU:SampleCountMismatch', ...
    'Input and output sample counts must match.');

assert(N>=2, ...
    'MCGPU:InsufficientSamples', ...
    'At least two observations are required.');

%% Rank transformation

[Pr,inputTies] = mc_rank_columns(P);

[Yr,outputTies] = mc_rank_columns(Y);

[X,activeP] = normalizeRanks(Pr);

[Z,activeY] = normalizeRanks(Yr);

indices = find(activeP);

dActive = numel(indices);

%% Numerical tolerances

rankTol = 1e-10;

residualTol = 1e-10;

%% Initialize outputs

R = nan(D,Q);

meta.method = 'prcc';
meta.N = N;
meta.inputDimension = D;
meta.outputDimension = Q;

meta.activeInputs = activeP;
meta.constantInputs = ~activeP;
meta.constantOutputs = ~activeY;

meta.inputTieCounts = inputTies;
meta.outputTieCounts = outputTies;

meta.rankTolerance = rankTol;
meta.residualTolerance = residualTol;

meta.designRank = 0;
meta.conditionNumber = NaN;
meta.singularValues = [];
meta.inputResidualNorm = nan(D,1);
meta.outputResidualNorm = nan(D,Q);

meta.validPairs = false(D,Q);

meta.inferencePerformed = false;

meta.status = 'ok';

%% Design diagnostics

if dActive==0

    meta.status = 'no-active-inputs';

    return;

end

S = svd(X(:,indices),'econ');

meta.singularValues = S;

meta.designRank = sum(S>rankTol*S(1));

if meta.designRank==dActive

    meta.conditionNumber = S(1)/S(end);

else

    meta.conditionNumber = Inf;

end

% Require at least two residual dimensions.

if N<dActive+2

    meta.status = 'insufficient-residual-dimension';

    return;

end

if meta.designRank<dActive

    meta.status = 'rank-deficient-design';

    return;

end

%% Partial rank correlation

for j = indices(:).'

    controls = indices(indices~=j);

    xj = X(:,j);

    if isempty(controls)

        rx = xj;

        ry = Z;

    else

        % Orthogonal projection onto control space.

        [B,~] = qr(X(:,controls),0);

        rx = xj-B*(B.'*xj);

        ry = Z-B*(B.'*Z);

    end

    nx = norm(rx);

    ny = vecnorm(ry,2,1);

    meta.inputResidualNorm(j) = nx;

    meta.outputResidualNorm(j,:) = ny;

    if nx<=residualTol

        continue;

    end

    valid = activeY & ny>residualTol;

    if any(valid)

        values = (rx.'/nx)*(ry(:,valid)./ny(valid));

        R(j,valid) = min(max(values,-1),1);

    end

end

meta.validPairs = isfinite(R);

end


function [Z,valid] = normalizeRanks(A)

A = double(A);

A = A-mean(A,1);

lengths = vecnorm(A,2,1);

valid = isfinite(lengths) & lengths>0;

Z = zeros(size(A));

Z(:,valid) = A(:,valid)./lengths(valid);

end
