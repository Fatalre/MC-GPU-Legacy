
function [plan,results] = mc_autoplan(model,P,opts,tolerance)

if ~isfield(opts,'precision')
    opts.precision = 'double';
end

if ~isfield(opts,'batchSize')
    opts.batchSize = 100000;
end

validateattributes(tolerance,{'numeric'}, ...
    {'real','finite','positive','vector'});

assert(isscalar(tolerance) || ...
    numel(tolerance) == model.nout);

N = size(P,1);

pilotN = min(N,2*opts.batchSize);

idx = round(linspace(1,N,pilotN));

pilot = P(idx,:);

testOpts = opts;
testOpts.checkpointDir = '';
testOpts.stopAfterBlocks = Inf;

candidates = ["cpu"];

try
    ngpu = gpuDeviceCount;
catch
    ngpu = 0;
end

if ngpu >= 1
    candidates(end+1) = "gpu";
end

if strcmp(opts.precision,'single')
    hasPTX = isfield(model,'ptx32');
else
    hasPTX = isfield(model,'ptx64');
end

if ngpu >= 1 && hasPTX
    candidates(end+1) = "ptx";
end

if ngpu >= 2 && N >= 2*opts.batchSize

    candidates(end+1) = "multigpu";

    if hasPTX
        candidates(end+1) = "multiptx";
    end

end

fprintf('\n========== AUTO BACKEND CALIBRATION ==========\n');
fprintf('Total samples: %d\n',N);
fprintf('Pilot samples: %d\n',pilotN);

refOpts = testOpts;
refOpts.backend = 'cpu';
refOpts.precision = 'double';

tic;
[Yref,~,refInfo] = mc_run(model,pilot,refOpts);
refTime = toc;

rows = {};

for backend = candidates

    fprintf('\nTesting backend: %s\n',backend);

    testOpts.backend = char(backend);

    try

        if backend == "cpu" && ...
                strcmp(opts.precision,'double')

            Y = Yref;
            info = refInfo;
            elapsed = refTime;

        else

            timer = tic;

            [Y,~,info] = mc_run(model,pilot,testOpts);

            elapsed = toc(timer);

        end

        errors = max(abs(double(Y)-Yref),[],1);

        maxError = max(errors);

        valid = all(errors <= tolerance(:).');

        estimated = elapsed + ...
            (N-pilotN)/pilotN*info.computeSeconds;

        rows(end+1,:) = { ...
            char(backend),elapsed, ...
            info.computeSeconds,estimated, ...
            maxError,valid};

    catch ME

        fprintf('Backend rejected: %s\n',ME.message);

        rows(end+1,:) = { ...
            char(backend),NaN,NaN,Inf,Inf,false};

    end
end

results = cell2table(rows,'VariableNames',{ ...
    'Backend','Pilot_Total_s','Pilot_Compute_s', ...
    'Estimated_Total_s','Maximum_Error','Passed'});

disp(results);

valid = results(results.Passed,:);

assert(~isempty(valid), ...
    'No backend passed the accuracy requirement.');

valid = sortrows(valid,'Estimated_Total_s');

plan.options = opts;
plan.options.backend = valid.Backend{1};

plan.backend = valid.Backend{1};
plan.precision = opts.precision;

plan.totalSamples = N;
plan.pilotSamples = pilotN;
plan.tolerance = tolerance;
plan.calibration = results;

fprintf('\nSELECTED BACKEND: %s\n',plan.backend);

end

