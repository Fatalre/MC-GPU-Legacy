function [U,design] = mc_morris_design(D,R,levels,seed)
%MC_MORRIS_DESIGN Randomized Morris OAT trajectories.
%
% D: number of input parameters.
% R: number of independent randomized trajectories.
% levels: even number of grid levels, at least four.
% seed: random stream seed.
%
% U: R*(D+1)-by-D normalized sample matrix.

validateattributes(D,{'numeric'}, ...
    {'scalar','integer','positive','finite'});

validateattributes(R,{'numeric'}, ...
    {'scalar','integer','>=',2,'finite'});

validateattributes(levels,{'numeric'}, ...
    {'scalar','integer','>=',4,'finite'});

validateattributes(seed,{'numeric'}, ...
    {'scalar','integer','>=',0,'<=',2^32-1});

assert(mod(levels,2)==0, ...
    'MCGPU:InvalidMorrisLevels', ...
    'Morris grid levels must be even.');

D = double(D);
R = double(R);
levels = double(levels);

%% Classical Morris step

jump = levels/2;

delta = jump/(levels-1);

%% Dedicated random stream

stream = RandStream('mt19937ar','Seed',seed);

%% Allocate integer grid trajectories

G = zeros(R*(D+1),D);

order = zeros(R,D);

directions = zeros(R,D);

for r = 1:R

    % Lower endpoint for every parameter.

    lower = randi(stream, ...
        [0,levels-1-jump],1,D);

    % Independent positive or negative directions.

    direction = 2*randi(stream,2,1,D)-3;

    permutation = randperm(stream,D);

    % Negative steps start at the upper endpoint.

    current = lower;

    current(direction<0) = ...
        current(direction<0)+jump;

    first = (r-1)*(D+1)+1;

    G(first,:) = current;

    for k = 1:D

        j = permutation(k);

        current(j) = ...
            current(j)+direction(j)*jump;

        G(first+k,:) = current;

    end

    order(r,:) = permutation;

    directions(r,:) = direction;

end

assert(all(G>=0 & G<=levels-1,'all'));

U = G/(levels-1);

%% Design metadata

design.method = 'morris-oat';

design.D = D;
design.R = R;
design.levels = levels;

design.jump = jump;
design.delta = delta;

design.seed = seed;

design.order = order;
design.directions = directions;

design.generator = 'mt19937ar';

design.normalizedInputs = true;

design.evaluationBudget = R*(D+1);

end
