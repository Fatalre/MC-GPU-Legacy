function test_mc_tail_uncertainty_v110

fprintf('\n========== TAIL UNCERTAINTY TEST ==========\n');

%% Known empirical quantiles and exceedance

Y = (1:100).';

probabilities = [0.025 0.5 0.975];

S = mc_tail_uncertainty( ...
    Y,probabilities,90,'iid');

assert(isequal( ...
    S.quantiles.Estimate,[3;50;98]));

assert(abs(S.exceedance.Estimate-0.1)<1e-12);

assert(S.exceedance.TotalHits==10);

assert(S.exceedance.CI_Low<0.1);

assert(S.exceedance.CI_High>0.1);

disp(S.quantiles);
disp(S.exceedance);

fprintf('Known quantiles and exceedance: PASS\n');

%% Exact binomial reference

expectedLow = betaincinv(0.025,10,91);

expectedHigh = betaincinv(0.975,11,90);

assert(abs( ...
    S.exceedance.CI_Low-expectedLow)<1e-12);

assert(abs( ...
    S.exceedance.CI_High-expectedHigh)<1e-12);

fprintf('Clopper-Pearson reference: PASS\n');

%% Zero observed exceedances

S = mc_tail_uncertainty( ...
    Y,0.95,100,'iid');

assert(S.exceedance.Estimate==0);

assert(S.exceedance.CI_Low==0);

assert(S.exceedance.CI_High>0);

expectedUpper = 1-0.025^(1/100);

assert(abs( ...
    S.exceedance.CI_High-expectedUpper)<1e-12);

fprintf('Zero-event uncertainty: PASS\n');

%% All observations exceed threshold

S = mc_tail_uncertainty( ...
    Y,0.5,0,'iid');

assert(S.exceedance.Estimate==1);

assert(S.exceedance.CI_Low<1);

assert(S.exceedance.CI_High==1);

fprintf('All-event uncertainty: PASS\n');

%% Insufficient data for extreme quantile

S = mc_tail_uncertainty( ...
    (1:10).',0.999,9,'iid');

assert(isinf(S.quantiles.CI_High));

fprintf('Unbounded extreme-quantile interval: PASS\n');

%% Replicate-based calculations

Y = zeros(100,1,4);

for r = 1:4

    Y(:,1,r) = (1:100).'+r-2;

end

S = mc_tail_uncertainty( ...
    Y,0.5,90,'replicates');

assert(abs(S.quantiles.Estimate-51)<1e-12);

assert(S.quantiles.IntervalAvailable);

assert(S.exceedance.IntervalAvailable);

fprintf('Replicate-based uncertainty: PASS\n');

%% Degenerate rare-event estimation

Y = ones(100,1,8);

S = mc_tail_uncertainty( ...
    Y,0.5,2,'replicates');

assert(S.exceedance.Estimate==0);

assert(S.exceedance.IntervalAvailable);

assert(S.exceedance.CI_Low==0);

assert(S.exceedance.CI_High>0);

assert(~S.exceedance.ApproxIntervalAvailable);

assert(isnan(S.exceedance.ApproxCI_Low));

assert(isnan(S.exceedance.ApproxCI_High));

assert(~S.quantiles.ApproxIntervalAvailable);

assert(S.quantiles.IntervalAvailable);

fprintf('Unresolved rare-event detection: PASS\n');

%% Multiple outputs

Y = [(1:100).',(101:200).'];

S = mc_tail_uncertainty( ...
    Y,[0.025 0.975],[90 190],'iid');

assert(height(S.quantiles)==4);

assert(height(S.exceedance)==2);

assert(all(abs( ...
    S.exceedance.Estimate-0.1)<1e-12));

fprintf('Multiple output support: PASS\n');

%% Conservative replicate bounds

Z = zeros(1000,16);

[lo,hi,epsilon] = mc_replicate_tail_bounds( ...
    Z,0.5,0.05,'exceedance');

assert(lo==0);
assert(hi>0);

assert(abs(epsilon-sqrt(log(40)/32))<1e-12);

assert(abs(hi-epsilon)<1e-12);

[lo,hi] = mc_replicate_tail_bounds( ...
    Z,0.5,0.05,'quantile');

assert(lo<=0 && hi>=0);

fprintf('Conservative replicate bounds: PASS\n');

fprintf('\nALL TAIL UNCERTAINTY TESTS PASSED\n');

end
