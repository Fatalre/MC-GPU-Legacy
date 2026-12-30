function [stats,EE,meta] = mc_morris_effects(U,Y,design)
%MC_MORRIS_EFFECTS Elementary effects in unit cube.
%
% U: normalized Morris design.
% Y: corresponding model outputs.
% design: metadata from mc_morris_design.
%
% EE: R-by-D-by-Q array of elementary effects.
%
% stats.mu: mean effects.
% stats.muStar: mean absolute effects.
% stats.sigma: sample standard deviation.

validateattributes(U,{'double'}, ...
    {'2d','real','finite','nonempty','>=',0,'<=',1});

validateattributes(Y,{'double','single'}, ...
    {'2d','real','finite','nonempty'});

assert(isstruct(design));

assert(strcmp(design.method,'morris-oat'));

D = design.D;

R = design.R;

levels = design.levels;

validateattributes(D,{'numeric'}, ...
    {'scalar','integer','positive','finite'});

validateattributes(R,{'numeric'}, ...
    {'scalar','integer','>=',2,'finite'});

validateattributes(levels,{'numeric'}, ...
    {'scalar','integer','>=',4,'finite'});

assert(mod(levels,2)==0);

N = R*(D+1);

Q = size(Y,2);

assert(isequal(size(U),[N,D]));

assert(size(Y,1)==N, ...
    'MCGPU:SampleCountMismatch', ...
    'Model outputs must match the Morris design.');

assert(isequal(size(design.order),[R,D]));

assert(isequal(size(design.directions),[R,D]));

assert(all(ismember(design.directions,[-1 1]),'all'));

jump = levels/2;

delta = jump/(levels-1);

assert(design.jump==jump);

assert(abs(design.delta-delta)<=1e-12);

%% Verify grid

G = round(U*(levels-1));

assert(max(abs(U-G/(levels-1)),[],'all')<=1e-12, ...
    'MCGPU:InvalidMorrisGrid', ...
    'Design observations are outside the Morris grid.');

Y = double(Y);

EE = nan(R,D,Q);

%% Validate and evaluate every trajectory

for r = 1:R

    first = (r-1)*(D+1)+1;

    expected = design.order(r,:);

    assert(isequal(sort(expected),1:D), ...
        'MCGPU:InvalidMorrisTrajectory', ...
        'Each parameter must change exactly once.');

    for k = 1:D

        a = first+k-1;

        b = a+1;

        difference = G(b,:)-G(a,:);

        changed = find(difference~=0);

        j = expected(k);

        assert(isscalar(changed) && changed==j, ...
            'MCGPU:InvalidMorrisTrajectory', ...
            'Each step must change one expected parameter.');

        assert(difference(j)== ...
            jump*design.directions(r,j), ...
            'MCGPU:InvalidMorrisStep', ...
            'Incorrect Morris step size or direction.');

        dx = U(b,j)-U(a,j);

        effect = (Y(b,:)-Y(a,:))/dx;

        EE(r,j,:) = reshape(effect,1,1,Q);

    end

end

assert(all(isfinite(EE),'all'));

%% Statistical summaries

stats.mu = reshape(mean(EE,1),D,Q);

stats.muStar = reshape(mean(abs(EE),1),D,Q);

stats.sigma = reshape(std(EE,0,1),D,Q);

meta.method = 'morris';

meta.D = D;
meta.R = R;
meta.Q = Q;

meta.levels = levels;
meta.delta = delta;

meta.evaluationBudget = N;

meta.effectSpace = 'normalized-input';

meta.inferencePerformed = false;

end
