function audit_greenhouse_uq_inputs_v10(refRoot)

sourceDir = fullfile(refRoot,'matlab');

addpath(sourceDir,'-begin');

F = load(fullfile(refRoot, ...
    'frozen_candidate17','baseline_snapshot.mat'));

file = fullfile(sourceDir,'data2.csv');

fprintf('\n========== RAW DATA AUDIT ==========\n');

names = {
    'thermo1','thermo2','thermo3','thermo4', ...
    'thermo5','thermo6','thermo7','thermo8', ...
    'light_level','Time (s)'
};

opts = detectImportOptions(file, ...
    'Delimiter',';', ...
    'VariableNamingRule','preserve');

opts.DataLines = [3 Inf];

assert(all(ismember(names,opts.VariableNames)));

opts = setvartype(opts,names,'string');

T = readtable(file,opts);

A = zeros(height(T),numel(names));

for k = 1:numel(names)

    A(:,k) = str2double( ...
        replace(string(T.(names{k})),",","."));

end

bad = any(~isfinite(A),2);

fprintf('Total rows: %d\n',height(T));

fprintf('Invalid rows: %d\n',nnz(bad));

assert(~any(bad), ...
    'Invalid rows detected; do not compress time axis.');

time = A(:,10);

dt = diff(time);

fprintf('Initial time: %.6f s\n',time(1));

fprintf('Final time: %.6f s\n',time(end));

fprintf('Duration: %.6f h\n', ...
    (time(end)-time(1))/3600);

fprintf('Minimum time step: %.6f s\n',min(dt));

fprintf('Median time step: %.6f s\n',median(dt));

fprintf('Maximum time step: %.6f s\n',max(dt));

assert(all(dt>0));

assert(all(abs(dt-10)<1e-9), ...
    'Nonuniform raw time grid.');

Uraw = [A(:,1),A(:,9)/1e5,A(:,8)];

Yraw = A(:,2:7);

fprintf('\nRaw input ranges:\n');

disp([min(Uraw,[],1);max(Uraw,[],1)]);

fprintf('Raw output ranges:\n');

disp([min(Yraw,[],1);max(Yraw,[],1)]);

%% Reproduce historical preprocessing

fprintf('\n========== RESAMPLING AUDIT ==========\n');

z = iddata(Yraw,Uraw,10);

z = idresamp(z,[1 6]);

U60 = double(z.u);
Y60 = double(z.y);

assert(z.Ts==60);

assert(all(isfinite(U60),'all'));
assert(all(isfinite(Y60),'all'));

fprintf('Resampled rows: %d\n',size(U60,1));

idx0 = find(U60(:,2)>0.002,1,'first');

if isempty(idx0)
    idx0 = 1;
end

W = round((12*3600)/z.Ts);

first = max(1,idx0-W);

last = min(size(U60,1),idx0+W);

Uwindow = U60(first:last,:);

Ywindow = Y60(first:last,:);

fprintf('Historical window: %d:%d\n',first,last);

fprintf('Window rows: %d\n',size(Uwindow,1));

fprintf('Rows before historical window: %d\n',first-1);

fprintf('Rows after historical window: %d\n', ...
    size(U60,1)-last);

%% Compare with frozen historical dataset

fprintf('\n========== FROZEN SPLIT COMPARISON ==========\n');

Utrain = Uwindow(1:2:end,:);
Ytrain = Ywindow(1:2:end,:);

Uvalidation = Uwindow(2:2:end,:);
Yvalidation = Ywindow(2:2:end,:);

assert(isequal(size(Utrain),size(F.Ue)));

assert(isequal(size(Uvalidation),size(F.Uv)));

trainInputError = max(abs(Utrain-F.Ue),[],'all');

trainOutputError = max(abs(Ytrain-F.Ye),[],'all');

validationInputError = max(abs( ...
    Uvalidation-F.Uv),[],'all');

validationOutputError = max(abs( ...
    Yvalidation-F.Yv),[],'all');

fprintf('Train input difference: %.12e\n',trainInputError);

fprintf('Train output difference: %.12e\n',trainOutputError);

fprintf('Validation input difference: %.12e\n', ...
    validationInputError);

fprintf('Validation output difference: %.12e\n', ...
    validationOutputError);

fprintf('Stored train Ts: %.6f s\n',F.TsTrain);

fprintf('Stored validation Ts: %.6f s\n',F.TsValidation);

fprintf('Actual nominal odd/even interval: %.6f s\n', ...
    2*z.Ts);

fprintf('Contiguous window duration: %.6f h\n', ...
    (size(Uwindow,1)-1)*z.Ts/3600);

fprintf('Stored train duration: %.6f h\n', ...
    (size(F.Ue,1)-1)*F.TsTrain/3600);

%% Parameter audit

fprintf('\n========== PARAMETER AUDIT ==========\n');

params = F.params;

disp(params);

fprintf('Parameters: %d\n',height(params));

fprintf('Free parameters: %d\n',nnz(~params.Fixed));

fprintf('Fixed parameters: %d\n',nnz(params.Fixed));

%% Archived covariance availability

fprintf('\n========== COVARIANCE AUDIT ==========\n');

S = load(F.modelFile,'nlgr');

covariance = [];

covarianceStatus = "Not available";

try

    covariance = getcov(S.nlgr);

    fprintf('Covariance size: %d x %d\n', ...
        size(covariance,1),size(covariance,2));

    if isempty(covariance)

        covarianceStatus = "Empty";

    elseif isnumeric(covariance) && ...
            all(isfinite(covariance),'all')

        covarianceStatus = ...
            "Finite matrix; parameter mapping requires verification";

        fprintf('Covariance rank: %d\n',rank(covariance));

        fprintf('Covariance diagonal:\n');

        disp(diag(covariance).');

    else

        covarianceStatus = ...
            "Non-finite or unsupported representation";

    end

catch ME

    covarianceStatus = string(ME.message);

end

disp(covarianceStatus);

%% Preserve audit without modifying the archived model

outDir = fullfile(refRoot,'uq_candidate17');

if ~isfolder(outDir)
    mkdir(outDir);
end

save(fullfile(outDir,'input_audit.mat'), ...
    'Uraw','Yraw','time','U60','Y60', ...
    'Uwindow','Ywindow','first','last','idx0', ...
    'params','covariance','covarianceStatus', ...
    'trainInputError','trainOutputError', ...
    'validationInputError','validationOutputError', ...
    '-v7.3');

writetable(params,fullfile(outDir,'parameter_audit.csv'));

fprintf('\nGREENHOUSE UQ INPUT AUDIT COMPLETED\n');

end
