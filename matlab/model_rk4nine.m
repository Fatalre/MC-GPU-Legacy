
function model = model_rk4nine(variant)

if nargin == 0
    variant = 'strict';
end

variant = char(variant);

assert(ismember(variant,{'strict','fma'}));

base = fileparts(fileparts(mfilename('fullpath')));

file = fullfile(base,'bin', ...
    ['mc_cuda9_' variant '.ptx']);

model.name = 'Nine-state thermal benchmark';

model.nout = 9;

model.kernel64 = @rk4nine;
model.kernel32 = @rk4nine_fp32;

model.args64 = {20,45,60,1440};

model.args32 = { ...
    single(20),single(45),single(60),1440};

model.ptx64.file = file;
model.ptx64.entry = 'mc_solve9_fp64';

model.ptx64.prototype = [ ...
    'const double *, double *, ' ...
    'int, double, int, double, double'];

model.ptx64.args = { ...
    60,int32(1440),20,45};

model.ptx32.file = file;
model.ptx32.entry = 'mc_solve9_fp32';

model.ptx32.prototype = [ ...
    'const float *, float *, ' ...
    'int, float, int, float, float'];

model.ptx32.args = { ...
    single(60),int32(1440), ...
    single(20),single(45)};

end

