function [R,meta] = mc_sensitivity_pearson(P,Y)
%MC_SENSITIVITY_PEARSON Pearson correlation screening.
%
% P: N-by-D matrix of input parameters.
% Y: N-by-Q matrix of model outputs.
% R: D-by-Q matrix of Pearson coefficients.
%
% Constant or numerically degenerate columns
% produce NaN coefficients.
%
% This function provides descriptive screening,
% not causal or variance-based sensitivity indices.

validateattributes(P,{'double','single'}, ...
    {'2d','real','finite','nonempty'});

validateattributes(Y,{'double','single'}, ...
    {'2d','real','finite','nonempty'});

N = size(P,1);

assert(size(Y,1)==N, ...
    'MCGPU:SampleCountMismatch', ...
    'Input and output sample counts must match.');

assert(N>=2, ...
    'MCGPU:InsufficientSamples', ...
    'At least two observations are required.');

P = double(P);
Y = double(Y);

%% Normalize centered columns

[Xn,validP] = normalizeColumns(P);

[Yn,validY] = normalizeColumns(Y);

%% Pearson correlation matrix

R = Xn.'*Yn;

% Correct possible rounding beyond [-1,1].

R = min(max(R,-1),1);

% Correlation is undefined for degenerate columns.

R(~validP,:) = NaN;

R(:,~validY) = NaN;

%% Metadata

meta.method = 'pearson';

meta.N = N;

meta.inputDimension = size(P,2);

meta.outputDimension = size(Y,2);

meta.undefinedInputs = ~validP;

meta.undefinedOutputs = ~validY;

meta.validPairs = validP(:)*validY(:).'>0;

meta.precision = 'double';

meta.inferencePerformed = false;

end


function [Z,valid] = normalizeColumns(A)

% Scaling reduces overflow and underflow risks.

scale = max(abs(A),[],1);

scale(scale==0) = 1;

A = A./scale;

A = A-mean(A,1);

lengths = vecnorm(A,2,1);

valid = isfinite(lengths) & lengths>0;

Z = zeros(size(A));

Z(:,valid) = A(:,valid)./lengths(valid);

end
