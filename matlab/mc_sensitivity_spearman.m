function [R,meta] = mc_sensitivity_spearman(P,Y)
%MC_SENSITIVITY_SPEARMAN Spearman rank correlation.
%
% P: N-by-D sampled input parameter matrix.
% Y: N-by-Q model output matrix.
% R: D-by-Q Spearman correlation matrix.
%
% Average ranks are used for tied observations.
% Constant columns produce undefined correlations.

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

%% Average ranks

[Pr,inputTies] = mc_rank_columns(P);

[Yr,outputTies] = mc_rank_columns(Y);

%% Pearson correlation of ranks

[R,meta] = mc_sensitivity_pearson(Pr,Yr);

%% Metadata

meta.method = 'spearman';

meta.rankMethod = 'average-ranks';

meta.inputTieCounts = inputTies;

meta.outputTieCounts = outputTies;

meta.inferencePerformed = false;

end
