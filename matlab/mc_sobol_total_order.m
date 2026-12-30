function [ST,meta] = mc_sobol_total_order(U,Y,design)
%MC_SOBOL_TOTAL_ORDER Jansen total-order Sobol indices.
%
% ST: D-by-Q matrix of total-order sensitivity estimates.
%
% Standard Sobol decomposition requires independent
% input parameters.
%
% Finite-budget estimates above one are retained.

[YA,~,YAB,meta] = mc_sobol_prepare(U,Y,design);

D = meta.D;
N = meta.N;
Q = meta.Q;

V = meta.normalizedVariance;

valid = meta.validOutputs;

ST = nan(D,Q);

%% Jansen total-order estimator

for i = 1:D

    C = reshape(YAB(:,i,:),N,Q);

    numerator = mean((YA-C).^2,1);

    ST(i,valid) = numerator(valid)./(2*V(valid));

end

%% Diagnostics

meta.estimator = 'Jansen';

meta.indexType = 'total-order';

meta.clipped = false;

meta.aboveOneEstimates = ST>1;

meta.negativeEstimates = ST<0;

meta.sumTotalOrder = sum(ST,1);

meta.confidenceIntervalsComputed = false;

end
