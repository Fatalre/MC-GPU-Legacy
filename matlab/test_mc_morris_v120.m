function test_mc_morris_v120

fprintf('\n========== MORRIS SENSITIVITY ==========\n');

D = 4;

R = 128;

levels = 6;

seed = 42004;

tol = 1e-12;

%% Design reproducibility

before = rng;

[U,M] = mc_morris_design(D,R,levels,seed);

[U2,M2] = mc_morris_design(D,R,levels,seed);

assert(isequal(U,U2));

assert(isequal(M,M2));

U3 = mc_morris_design(D,R,levels,seed+1);

assert(~isequal(U,U3));

assert(isequal(before,rng));

fprintf('Fixed-seed reproducibility: PASS\n');
fprintf('Global RNG isolation: PASS\n');

%% Grid and evaluation budget

assert(isequal(size(U),[R*(D+1),D]));

assert(all(U>=0 & U<=1,'all'));

assert(all(abs(U*(levels-1)- ...
    round(U*(levels-1)))<=tol,'all'));

assert(abs(M.delta-0.6)<=tol);

assert(any(M.directions(:)>0));

assert(any(M.directions(:)<0));

fprintf('Normalized grid and budget: PASS\n');

%% Analytical linear model

coefficients = [2;-3;0;1];

Y = 1+U*coefficients;

[S,EE,info] = mc_morris_effects(U,Y,M);

assert(max(abs(S.mu-coefficients))<=tol);

assert(max(abs(S.muStar-abs(coefficients)))<=tol);

assert(max(abs(S.sigma))<=tol);

fprintf('\nLinear analytical model:\n');

disp(table((1:D).',S.mu,S.muStar,S.sigma, ...
    'VariableNames',{'Parameter','Mu','MuStar','Sigma'}));

fprintf('Analytical linear effects: PASS\n');

%% Nonlinear and interacting model outputs

Y = [
    U*coefficients, ...
    sum(U.^2,2), ...
    U(:,1).*U(:,2)
];

[S,EE,info] = mc_morris_effects(U,Y,M);

assert(isequal(size(EE),[R,D,3]));

assert(isequal(size(S.mu),[D,3]));

assert(max(abs(S.mu(:,1)-coefficients))<=tol);

assert(all(S.sigma(:,2)>0));

assert(all(S.muStar(:,2)>0));

assert(S.sigma(1,3)>0);
assert(S.sigma(2,3)>0);

assert(all(abs(S.muStar(3:4,3))<=tol));

fprintf('Nonlinear and interaction effects: PASS\n');

%% Independent exact interaction reference

for r = 1:R

    first = (r-1)*(D+1)+1;

    for k = 1:D

        j = M.order(r,k);

        a = first+k-1;

        if j==1

            expected = U(a,2);

        elseif j==2

            expected = U(a,1);

        else

            expected = 0;

        end

        assert(abs(EE(r,j,3)-expected)<=tol);

    end

end

fprintf('Analytical interaction reference: PASS\n');

%% Nested trajectory prefix

[Us,Ms] = mc_morris_design(D,8,levels,seed);

assert(isequal(Us,U(1:8*(D+1),:)));

assert(isequal(Ms.order,M.order(1:8,:)));

fprintf('Nested trajectory prefix: PASS\n');

%% Corrupted trajectory

Ubad = U;

Ubad(2,:) = Ubad(1,:);

rejected = false;

try

    mc_morris_effects(Ubad,Y,M);

catch ME

    rejected = strcmp( ...
        ME.identifier,'MCGPU:InvalidMorrisTrajectory');

end

assert(rejected);

fprintf('Invalid trajectory rejection: PASS\n');

%% Invalid grid levels

rejected = false;

try

    mc_morris_design(D,R,5,seed);

catch ME

    rejected = strcmp( ...
        ME.identifier,'MCGPU:InvalidMorrisLevels');

end

assert(rejected);

fprintf('Invalid grid rejection: PASS\n');

%% Sample count mismatch

rejected = false;

try

    mc_morris_effects(U,Y(1:end-1,:),M);

catch ME

    rejected = strcmp( ...
        ME.identifier,'MCGPU:SampleCountMismatch');

end

assert(rejected);

fprintf('Sample count mismatch rejection: PASS\n');

fprintf('\nALL MORRIS SENSITIVITY TESTS PASSED\n');

end
