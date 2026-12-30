function [low,high,epsilon] = ...
    mc_replicate_tail_bounds(Y,p,alpha,quantity)

% Distribution-free conservative bounds
% across independent randomized replicate designs.

validateattributes(Y,{'numeric'}, ...
    {'2d','real','finite','nonempty'});

validateattributes(p,{'numeric'}, ...
    {'scalar','real','finite'});

validateattributes(alpha,{'numeric'}, ...
    {'scalar','real','finite','>',0,'<',1});

Y = double(Y);

R = size(Y,2);

assert(R>=2);

epsilon = sqrt(log(2/alpha)/(2*R));

switch lower(char(quantity))

    case 'quantile'

        assert(p>0 && p<1);

        sorted = sort(Y(:));

        M = numel(sorted);

        pLow = p-epsilon;

        pHigh = p+epsilon;

        if pLow<=0

            low = -Inf;

        else

            k = max(1,ceil(M*pLow));

            low = sorted(k);

        end

        if pHigh>=1

            high = Inf;

        else

            k = floor(M*pHigh)+1;

            high = sorted(k);

        end

    case 'exceedance'

        estimates = mean(Y>p,1);

        estimate = mean(estimates);

        low = max(0,estimate-epsilon);

        high = min(1,estimate+epsilon);

    otherwise

        error('Unsupported tail quantity.');

end

end
