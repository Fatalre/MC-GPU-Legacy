function C = greenhouse_sensitivity_context_v120(refRoot)
% Load the frozen v1.0.0 greenhouse UQ context.

base = fullfile(refRoot,'uq_candidate17');

S = load(fullfile(base,'uq_specification.mat'));

D = load(fullfile(base,'uq_domain_verification.mat'), ...
    'selectedStep');

R = load(fullfile(base,'physical_refinement.mat'), ...
    'U','x0','Ts');

V = load(fullfile(base,'qoi_gpu_verification.mat'), ...
    'startRow','tolCPU','tolRef');

%% Verify frozen study configuration

assert(numel(S.names)==11);

assert(numel(S.pNominal)==31);

assert(numel(S.qoiNames)==8);

assert(isequal(S.groupCorrelation,eye(11)));

assert(all(strcmp(S.distribution,'uniform')));

assert(numel(S.groups)==11);

assert(numel(S.transforms)==11);

assert(all(S.lower<S.upper));

assert(all(S.pLower<=S.pNominal));

assert(all(S.pUpper>=S.pNominal));

ids = [S.groups{:}];

assert(numel(unique(ids))==numel(ids));

assert(all(ids>=1 & ids<=31));

assert(isequal(size(R.U),[17280 3]));

assert(numel(R.x0)==9);

assert(all(isfinite(R.U),'all'));

assert(all(isfinite(R.x0)));

assert(R.Ts==10);

assert(D.selectedStep==2.5);

assert(V.startRow==8641);

%% Context

C.spec = S;

C.U = R.U;

C.x0 = R.x0;

C.Ts = R.Ts;

C.h = D.selectedStep;

C.startRow = V.startRow;

C.tolCPU = V.tolCPU(:).';

C.tolRef = V.tolRef(:).';

C.D = numel(S.names);

C.Q = numel(S.qoiNames);

C.variant = 'fma';

C.gpuIndex = 1;

C.batchSize = 2000;

C.researchManifest = fileread(fullfile( ...
    base,'STAGE6_SHA256SUMS'));

C.softwareManifest = fileread(fullfile( ...
    base,'STAGE6_SOFTWARE_SHA256SUMS'));

end
