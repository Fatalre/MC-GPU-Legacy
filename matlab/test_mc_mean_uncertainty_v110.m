function test_mc_mean_uncertainty_v110

fprintf('\n========== MEAN UNCERTAINTY TEST ==========\n');

%% Known deterministic example

X = [1;2;3;4;5];

S = mc_mean_uncertainty(X,'iid',0.05);

assert(abs(S.estimate-3)<1e-12);

assert(abs(S.sampleSD-sqrt(2.5))<1e-12);

assert(abs(S.standardError-sqrt(0.5))<1e-12);

assert(S.degreesOfFreedom==4);

assert(abs(S.criticalValue-2.7764451051978)<1e-10);

assert(S.lower<3);
assert(S.upper>3);

fprintf('Known analytical example: PASS\n');

%% Student-t reference

for df = [1 2 4 7 15 31 100 1000]

    values = (1:df+1).';

    for alpha = [0.01 0.05 0.10]

        S = mc_mean_uncertainty( ...
            values,'iid',alpha);

        ref = tinv(1-alpha/2,df);

        assert(abs( ...
            S.criticalValue-ref)<1e-9*max(1,ref));

    end

end

fprintf('Student-t reference verification: PASS\n');

%% Multiple quantities of interest

X = [
    1 10
    2 20
    3 30
    4 40
    5 50
];

S = mc_mean_uncertainty(X,'iid');

assert(isequal(S.estimate,[3 30]));

assert(numel(S.standardError)==2);

fprintf('Multiple QoI support: PASS\n');

%% Replicate-based uncertainty

replicateMeans = [
    2.9 10.1
    3.1 10.0
    3.0 9.9
    3.2 10.2
    2.8 9.8
];

S = mc_mean_uncertainty( ...
    replicateMeans,'replicates');

expected = std(replicateMeans,0,1)/sqrt(5);

assert(all(abs( ...
    S.standardError-expected)<1e-12));

assert(S.independentCount==5);

assert(S.degreesOfFreedom==4);

fprintf('Independent replicate estimation: PASS\n');

%% Degenerate variance

S = mc_mean_uncertainty( ...
    ones(8,2),'replicates');

assert(all(S.degenerateVariance));

assert(all(S.standardError==0));

fprintf('Degenerate variance detection: PASS\n');

%% Invalid data

invalid = {
    @() mc_mean_uncertainty(1,'iid')
    @() mc_mean_uncertainty([1;NaN],'iid')
    @() mc_mean_uncertainty([1;Inf],'replicates')
    @() mc_mean_uncertainty([1;2],'unknown')
    @() mc_mean_uncertainty([1;2],'iid',0)
};

for k = 1:numel(invalid)

    rejected = false;

    try
        invalid{k}();
    catch
        rejected = true;
    end

    assert(rejected);

end

fprintf('Invalid input rejection: PASS\n');

fprintf('\nALL MEAN UNCERTAINTY TESTS PASSED\n');

end
