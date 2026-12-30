function report = mc_sobol_replicate_uncertainty( ...
    S,ST,seeds,alpha)
%MC_SOBOL_REPLICATE_UNCERTAINTY
% Replicate-based uncertainty of Sobol estimates.
%
% Inputs S and ST: D-by-Q-by-R arrays.
% Replicates must be independently randomized.
%
% Confidence intervals are approximate and pointwise.

if nargin<4
    alpha = 0.05;
end

validateattributes(S,{'double','single'}, ...
    {'real','nonempty'});

validateattributes(ST,{'double','single'}, ...
    {'real','nonempty'});

assert(ndims(S)<=3 && ndims(ST)<=3);

assert(isequal(size(S),size(ST)), ...
    'MCGPU:ReplicateSizeMismatch', ...
    'First-order and total-order arrays must match.');

assert(~any(isinf(S),'all'));
assert(~any(isinf(ST),'all'));

validateattributes(alpha,{'numeric'}, ...
    {'scalar','real','finite','>',0,'<',1});

S = double(S);
ST = double(ST);

D = size(S,1);
Q = size(S,2);
R = size(S,3);

assert(R>=2, ...
    'MCGPU:InsufficientReplicates', ...
    'At least two independent replicates are required.');

validateattributes(seeds,{'numeric'}, ...
    {'vector','real','finite','integer', ...
    '>=',0,'<=',2^32-1,'numel',R});

seeds = double(seeds(:));

assert(numel(unique(seeds))==R, ...
    'MCGPU:DuplicateReplicateSeeds', ...
    'Replicate seeds must be distinct.');

%% Paired interaction estimates

I = ST-S;

assert(~any(isinf(I),'all'), ...
    'MCGPU:InteractionOverflow', ...
    'Nonfinite interaction difference.');

%% Student-t critical value

df = R-1;

b = betaincinv(alpha,df/2,0.5);

tcrit = sqrt(df*(1-b)/b);

assert(isfinite(tcrit) && tcrit>0);

%% Statistical reports

report.firstOrder = summarize(S,tcrit);

report.totalOrder = summarize(ST,tcrit);

report.interaction = summarize(I,tcrit);

%% Metadata

report.D = D;
report.Q = Q;
report.R = R;

report.seeds = seeds;

report.alpha = alpha;

report.confidenceLevel = 1-alpha;

report.degreesOfFreedom = df;

report.criticalValue = tcrit;

report.intervalMethod = 'independent-replicate-student-t';

report.approximateIntervals = true;

report.pointwiseIntervals = true;

report.pairedInteraction = true;

report.clipped = false;

report.biasCorrection = false;

report.independentReplicatesRequired = true;

report.independenceVerified = false;

end


function T = summarize(X,tcrit)

D = size(X,1);
Q = size(X,2);
R = size(X,3);

[parameter,output] = ndgrid(1:D,1:Q);

K = D*Q;

estimate = nan(K,1);
sd = nan(K,1);
sem = nan(K,1);

low = nan(K,1);
high = nan(K,1);

validReplicates = zeros(K,1);

available = false(K,1);

degenerate = false(K,1);

for j = 1:K

    [d,q] = ind2sub([D,Q],j);

    x = reshape(X(d,q,:),R,1);

    validReplicates(j) = sum(isfinite(x));

    % Do not silently discard failed replicates.

    if validReplicates(j)~=R
        continue;
    end

    scale = max(abs(x));

    if scale==0
        scale = 1;
    end

    z = x/scale;

    estimate(j) = mean(z)*scale;

    sd(j) = std(z,0)*scale;

    sem(j) = sd(j)/sqrt(R);

    assert(all(isfinite( ...
        [estimate(j),sd(j),sem(j)])));

    % Zero replicate variance is not sufficient
    % evidence of zero estimation uncertainty.

    if all(x==x(1)) || sd(j)==0 || sem(j)==0

        degenerate(j) = true;

        continue;

    end

    halfWidth = tcrit*sem(j);

    if ~isfinite(halfWidth)
        continue;
    end

    candidateLow = estimate(j)-halfWidth;

    candidateHigh = estimate(j)+halfWidth;

    if isfinite(candidateLow) && ...
            isfinite(candidateHigh) && ...
            candidateHigh>candidateLow

        low(j) = candidateLow;

        high(j) = candidateHigh;

        available(j) = true;

    end

end

T = table( ...
    parameter(:),output(:), ...
    repmat(R,K,1),validReplicates, ...
    estimate,sd,sem,low,high, ...
    available,degenerate, ...
    'VariableNames',{ ...
    'Parameter','Output','Replicates', ...
    'ValidReplicates','Estimate','SD','SEM', ...
    'CI_Low','CI_High', ...
    'IntervalAvailable','Degenerate'});

end
