function [S,meta] = mc_sobol_first_order(U,Y,design)
%MC_SOBOL_FIRST_ORDER Jansen first-order Sobol indices.
%
% S: D-by-Q first-order sensitivity estimates.
% Independent input parameters are required.
% Negative finite-budget estimates are retained.

[~,YB,YAB,meta] = mc_sobol_prepare(U,Y,design);

D = meta.D;
N = meta.N;
Q = meta.Q;

V = meta.normalizedVariance;

valid = meta.validOutputs;

S = nan(D,Q);

%% Jansen estimator

for i = 1:D

    C = reshape(YAB(:,i,:),N,Q);

    numerator = mean((YB-C).^2,1);

    S(i,valid) = 1- ...
        numerator(valid)./(2*V(valid));

end

%% Diagnostics

meta.estimator = 'Jansen';

meta.indexType = 'first-order';

meta.clipped = false;

meta.negativeEstimates = S<0;

meta.sumFirstOrder = sum(S,1);

meta.confidenceIntervalsComputed = false;

end
