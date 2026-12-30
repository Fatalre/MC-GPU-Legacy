function result = mc_mean_uncertainty(values,mode,alpha)

% Estimate uncertainty of a mean.
%
% iid:
%   Rows contain independent model outputs.
%
% replicates:
%   Rows contain estimates from independently
%   randomized, equal-budget sampling designs.

if nargin<3
    alpha = 0.05;
end

validateattributes(values,{'numeric'}, ...
    {'2d','real','finite','nonempty'});

validateattributes(alpha,{'numeric'}, ...
    {'scalar','real','finite','>',0,'<',1});

values = double(values);

mode = lower(string(mode));

assert(isscalar(mode));

assert(ismember(mode,["iid","replicates"]), ...
    'Mode must be iid or replicates.');

n = size(values,1);

assert(n>=2, ...
    'At least two independent rows are required.');

%% Mean and standard error

estimate = mean(values,1);

sampleSD = std(values,0,1);

standardError = sampleSD/sqrt(n);

df = n-1;

%% Student-t critical value

% Equivalent to tinv(1-alpha/2,df).
% No additional statistics toolbox is required
% by this function.

x = betaincinv(alpha,df/2,0.5);

critical = sqrt(df*(1/x-1));

assert(isfinite(critical));

halfWidth = critical*standardError;

%% Results

result.mode = char(mode);

result.independentCount = n;

result.degreesOfFreedom = df;

result.confidenceLevel = 1-alpha;

result.estimate = estimate;

result.sampleSD = sampleSD;

result.standardError = standardError;

result.criticalValue = critical;

result.halfWidth = halfWidth;

result.lower = estimate-halfWidth;

result.upper = estimate+halfWidth;

result.degenerateVariance = sampleSD==0;

result.intervalType = ...
    'Approximate two-sided Student-t interval';

if mode=="iid"

    result.rowMeaning = ...
        'Independent model outputs';

else

    result.rowMeaning = ...
        'Independent replicate estimates';

end

end
