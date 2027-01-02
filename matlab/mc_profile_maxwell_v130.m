function [profile,splitProfile] = mc_profile_maxwell_v130()
%MC_PROFILE_MAXWELL_V130 Experimentally calibrated Maxwell profile.
%
% Hardware:
%   GPU 1: NVIDIA Quadro M6000
%   GPU 2: NVIDIA Quadro M4000
%
% Validated only for the RK4Nine FP64 FMA benchmark.

model = model_rk4nine('fma');

profile = struct();

profile.schema = 1;

profile.modelName = model.name;
profile.modelArgs = model.args64;
profile.kernelName = 'mc_cuda9_fma';

profile.gpuIndex = 1;
profile.gpuName = "Quadro M6000";

profile.gpuIndices = [1 2];

profile.gpuNames = [
    "Quadro M6000"
    "Quadro M4000"
];

profile.coldGpuMinN = 2000;
profile.warmGpuMinN = 3000;
profile.warmDualMinN = 75000;

profile.singleBatchSize = 1000000;
profile.singleThreads = 256;

profile.dualBatchSize = 500000;
profile.dualThreads = 128;
profile.dualSplit = 0.74;

splitProfile = struct();

splitProfile.schema = 1;

splitProfile.modelName = model.name;
splitProfile.modelArgs = model.args64;

splitProfile.precision = 'double';

splitProfile.gpuIndices = profile.gpuIndices;
splitProfile.gpuNames = profile.gpuNames;

splitProfile.batchSize = profile.dualBatchSize;
splitProfile.ptxThreads = profile.dualThreads;

splitProfile.labels = "Dual-PTX-FMA";
splitProfile.splits = profile.dualSplit;

end
