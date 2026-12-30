function verify_greenhouse_sensitivity_v120(refRoot,outDir)

C = greenhouse_sensitivity_context_v120(refRoot);

folder = fullfile(outDir,'sobol');

A = load(fullfile(folder, ...
    'greenhouse_sobol_results.mat'));

D = C.D;

N = max(A.sizes);

K = numel(A.sizes);

R = numel(A.seeds);

fprintf('\n========== GREENHOUSE GSA FINAL AUDIT ==========\n');

assert(D==11 && C.Q==8);

assert(R==16);

assert(N==2048);

assert(isequal(A.sizes,[256 512 1024 2048]));

assert(isequal(A.seeds,92001:92016));

assert(isequal(size(A.S),[D C.Q R K]));

assert(isequal(size(A.ST),[D C.Q R K]));

total = 0;

maximumClosure = 0;

%% Recompute sensitivity indices from preserved inputs

for r = 1:R

    seed = A.seeds(r);

    repDir = fullfile(folder, ...
        sprintf('seed_%d',seed));

    B = load(fullfile(repDir,'replicate_results.mat'));

    assert(B.seed==seed);

    [W,M] = mc_sobol_design(D,N,seed,'sobol');

    assert(isequal(W,B.W));

    assert(isequal(M,B.design));

    [P,X] = greenhouse_sensitivity_parameters_v120(W,C);

    assert(isequal(P,B.P));

    assert(isequal(X,B.X));

    assert(isequal(size(B.Q),[N*(D+2),C.Q]));

    assert(all(isfinite(B.Q),'all'));

    assert(all(B.diagnostics.Finite));

    energy = B.diagnostics.EnergyClosure;

    assert(all(isfinite(energy)));

    assert(all(energy>=0 & energy<=1e-3));

    maximumClosure = max(maximumClosure,max(energy));

    for k = 1:K

        n = A.sizes(k);

        rows = zeros(n*(D+2),1);

        for block = 0:D+1

            rows(block*n+(1:n)) = block*N+(1:n);

        end

        [Wn,Mn] = mc_sobol_design(D,n,seed,'sobol');

        assert(isequal(Wn,W(rows,:)));

        Qn = B.Q(rows,:);

        S = mc_sobol_first_order(Wn,Qn,Mn);

        ST = mc_sobol_total_order(Wn,Qn,Mn);

        assert(isequaln(S,A.S(:,:,r,k)));

        assert(isequaln(ST,A.ST(:,:,r,k)));

        assert(isequaln(S,B.Sr(:,:,k)));

        assert(isequaln(ST,B.STr(:,:,k)));

    end

    total = total+size(B.Q,1);

    fprintf('Replicate %d/%d | Seed %d: IDENTICAL\n', ...
        r,R,seed);

end

assert(total==425984);

%% Recompute statistical uncertainty

for k = 1:K

    B = mc_sobol_replicate_uncertainty( ...
        A.S(:,:,:,k),A.ST(:,:,:,k),A.seeds,0.05);

    assert(isequaln( ...
        B.firstOrder,A.reports{k}.firstOrder));

    assert(isequaln( ...
        B.totalOrder,A.reports{k}.totalOrder));

    assert(isequaln( ...
        B.interaction,A.reports{k}.interaction));

    fprintf('N=%d | Statistical tables: IDENTICAL\n', ...
        A.sizes(k));

end

%% Inspect dominant phase-transition parameter

T = A.results( ...
    A.results.N==N & ...
    string(A.results.QoI)=="PhaseProxy_35to40_Duration" & ...
    string(A.results.Parameter)=="PCM_PhaseTemperature",:);

fprintf('\n========== PCM PHASE TEMPERATURE ==========\n');

disp(T(:,{
    'IndexType','Estimate','CI_Low','CI_High','Resolved'
}));

%% Original checkpoint recovery, first replicate

seed = A.seeds(1);

repDir = fullfile(folder,sprintf('seed_%d',seed));

B = load(fullfile(repDir,'replicate_results.mat'));

[Q,E,info] = greenhouse_sensitivity_run_v120( ...
    C,B.W,repDir,B.design);

assert(isequal(Q,B.Q));

assert(isequal(E,B.diagnostics));

assert(info.newBlocks==0);

assert(info.resumedBlocks==ceil(size(Q,1)/C.batchSize));

fprintf('\nComplete checkpoint recovery: PASS\n');

%% Morris verification

M = load(fullfile(outDir,'morris', ...
    'greenhouse_morris_results.mat'));

[P,X] = greenhouse_sensitivity_parameters_v120(M.W,C);

assert(isequal(P,M.P));
assert(isequal(X,M.X));

[stats,EE] = mc_morris_effects(M.W,M.Q,M.design);

assert(isequaln(stats,M.stats));

assert(isequaln(EE,M.EE));

assert(all(M.diagnostics.Finite));

assert(all(M.diagnostics.EnergyClosure>=0 & ...
    M.diagnostics.EnergyClosure<=1e-3));

fprintf('Morris numerical reproduction: PASS\n');

%% Acceptance criteria

final = A.results(A.results.N==N,:);

assert(height(final)==264);

assert(all(final.Resolved));

assert(all(final.ValidReplicates==R));

fprintf('\nVerified Sobol evaluations: %d\n',total);

fprintf('Resolved indices: %d/%d\n', ...
    nnz(final.Resolved),height(final));

fprintf('Maximum energy closure: %.12e\n',maximumClosure);

fprintf('\nALL GREENHOUSE GSA AUDIT TESTS PASSED\n');

end
