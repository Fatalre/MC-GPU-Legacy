function verify_stage9_ensemble_v10(refRoot)

seeds = [31001 31002 31003];

total = 0;

for seed = seeds

    folder = sprintf('seed_%d',seed);

    A = load(fullfile(refRoot, ...
        'mc_candidate17_v10',folder, ...
        'mc_results.mat'));

    B = load(fullfile(refRoot, ...
        'mc_candidate17_v10_resumable',folder, ...
        'mc_results.mat'));

    assert(isequal(A.P,B.P));

    assert(isequal(A.Qinputs,B.Qinputs));

    err = max(abs(A.Q-B.Q),[],1);

    fprintf('\nSeed: %d\n',seed);

    disp(err);

    assert(isequal(A.Q,B.Q));

    assert(isequal(A.energyClosure,B.energyClosure));

    assert(isequal(A.finite,B.finite));

    assert(isequaln(A.stats,B.stats));

    total = total+size(B.Q,1);

    fprintf('Complete ensemble: PASS\n');

end

assert(total==30000);

fprintf('\nVerified realizations: %d\n',total);

fprintf('FULL MONTE CARLO REPRODUCIBILITY PASSED\n');

end
