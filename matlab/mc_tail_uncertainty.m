function result = mc_tail_uncertainty( ...
    Y,probabilities,thresholds,mode,alpha)

% Tail uncertainty reporting.
%
% iid: N-by-D independent observations.
%
% replicates: N-by-D-by-R outputs from
% independently randomized equal-budget designs.

if nargin<5
    alpha = 0.05;
end

validateattributes(Y,{'numeric'}, ...
    {'real','finite','nonempty'});

validateattributes(probabilities,{'numeric'}, ...
    {'vector','real','finite','>',0,'<',1});

validateattributes(thresholds,{'numeric'}, ...
    {'vector','real','finite'});

validateattributes(alpha,{'numeric'}, ...
    {'scalar','real','finite','>',0,'<',1});

assert(ndims(Y)<=3);

Y = double(Y);

mode = lower(string(mode));

assert(isscalar(mode));

assert(ismember(mode,["iid","replicates"]));

probabilities = double(probabilities(:).');

thresholds = double(thresholds(:).');

N = size(Y,1);

D = size(Y,2);

R = size(Y,3);

assert(N>=2);

assert(numel(thresholds)==D, ...
    'One threshold per output is required.');

if mode=="iid"

    assert(R==1, ...
        'IID mode requires a two-dimensional matrix.');

else

    assert(R>=2, ...
        'At least two independent replicates required.');

end

nProb = numel(probabilities);

qRows = {};

eRows = {};

quantileReplicates = nan(R,D,nProb);

exceedanceReplicates = nan(R,D);

%% Quantile uncertainty

for d = 1:D

    for j = 1:nProb

        p = probabilities(j);

        index = max(1,ceil(N*p));

        for r = 1:R

            sorted = sort(Y(:,d,r));

            if mode=="iid"

                quantileReplicates(r,d,j) = sorted(index);

            else

                % Linear interpolation using midpoint
                % plotting positions (Hazen).

                pos = min(N,max(1,N*p+0.5));

                a = floor(pos);

                b = ceil(pos);

                w = pos-a;

                quantileReplicates(r,d,j) = ...
                    (1-w)*sorted(a)+w*sorted(b);

            end

        end

        estimate = mean(quantileReplicates(:,d,j));

        approxLow = NaN;
        approxHigh = NaN;
        approxAvailable = false;

        if mode=="iid"

            sorted = sort(Y(:,d));

            lowerRank = binoinv(alpha/2,N,p);

            upperRank = binoinv(1-alpha/2,N,p)+1;

            if lowerRank<1

                low = -Inf;

            else

                low = sorted(lowerRank);

            end

            if upperRank>N

                high = Inf;

            else

                high = sorted(upperRank);

            end

            available = true;

            status = 'Binomial order-statistic interval';

        else

            S = mc_mean_uncertainty( ...
                quantileReplicates(:,d,j), ...
                'replicates',alpha);

            estimate = S.estimate;

            if ~S.degenerateVariance

                approxLow = S.lower;
                approxHigh = S.upper;

                approxAvailable = true;

            end

            [low,high] = mc_replicate_tail_bounds( ...
                reshape(Y(:,d,:),N,R),p,alpha,'quantile');

            available = true;

            status = 'Conservative CDF inversion; Hoeffding';

        end

        qRows(end+1,:) = {
            d,p,estimate,low,high, ...
            available,status, ...
            approxLow,approxHigh,approxAvailable
        };

    end

end

%% Exceedance probabilities

for d = 1:D

    threshold = thresholds(d);

    hits = zeros(R,1);

    for r = 1:R

        hits(r) = sum(Y(:,d,r)>threshold);

        exceedanceReplicates(r,d) = hits(r)/N;

    end

    estimate = mean(exceedanceReplicates(:,d));

    boundaryReplicates = sum(hits==0 | hits==N);

    approxLow = NaN;
    approxHigh = NaN;
    approxAvailable = false;

    if mode=="iid"

        k = hits(1);

        % Exact Clopper-Pearson binomial interval.

        if k==0

            low = 0;

        else

            low = betaincinv( ...
                alpha/2,k,N-k+1);

        end

        if k==N

            high = 1;

        else

            high = betaincinv( ...
                1-alpha/2,k+1,N-k);

        end

        available = true;

        status = 'Clopper-Pearson';

    else

        S = mc_mean_uncertainty( ...
            exceedanceReplicates(:,d), ...
            'replicates',alpha);

        if ~S.degenerateVariance

            approxLow = max(0,S.lower);

            approxHigh = min(1,S.upper);

            approxAvailable = true;

        end

        [low,high] = mc_replicate_tail_bounds( ...
            reshape(Y(:,d,:),N,R), ...
            threshold,alpha,'exceedance');

        available = true;

        if S.degenerateVariance

            status = ...
                'Conservative bound; degenerate replicate variance';

        elseif boundaryReplicates>0

            status = ...
                'Conservative bound; boundary replicates present';

        else

            status = ...
                'Conservative Hoeffding interval';

        end

    end

    eRows(end+1,:) = {
        d,threshold,estimate,low,high, ...
        sum(hits),N*R,boundaryReplicates, ...
        available,status, ...
        approxLow,approxHigh,approxAvailable
    };

end

%% Tables and metadata

result.mode = char(mode);

result.N = N;

result.R = R;

result.outputs = D;

result.confidenceLevel = 1-alpha;

if mode=="iid"

    result.quantileDefinition = ...
        'Inverse empirical CDF';

else

    result.quantileDefinition = ...
        'Mean of midpoint-interpolated replicate quantiles';

end

result.exceedanceDefinition = ...
    'Strictly greater than threshold';

result.quantiles = cell2table( ...
    qRows,'VariableNames',{
    'Output'
    'Probability'
    'Estimate'
    'CI_Low'
    'CI_High'
    'IntervalAvailable'
    'Status'
    'ApproxCI_Low'
    'ApproxCI_High'
    'ApproxIntervalAvailable'
}.');

result.exceedance = cell2table( ...
    eRows,'VariableNames',{
    'Output'
    'Threshold'
    'Estimate'
    'CI_Low'
    'CI_High'
    'TotalHits'
    'TotalSamples'
    'BoundaryReplicates'
    'IntervalAvailable'
    'Status'
    'ApproxCI_Low'
    'ApproxCI_High'
    'ApproxIntervalAvailable'
}.');

result.quantileReplicates = quantileReplicates;

result.exceedanceReplicates = exceedanceReplicates;

end
