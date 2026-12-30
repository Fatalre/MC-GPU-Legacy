from pathlib import Path
import re

base = Path(__file__).resolve().parent

source = base / "greenhouse_rk4_gpu64_energy.m"

target = base.parent / "cuda" / "greenhouse9_ptx.cu"

s = source.read_text()

body = s.split("    function [", 1)[1].splitlines()[1:]

lines = [
    "#include <cuda_runtime.h>",
    "#include <math.h>",
    "",
    "template<typename T>",
    "__device__ __forceinline__ T square(T x) { return x*x; }",
    "",
    "template<typename T>",
    "__device__ __forceinline__ T tmax(T a,T b) {",
    "    return a>b?a:b;",
    "}",
    "",
    "template<typename T>",
    "__device__ __forceinline__ T tmin(T a,T b) {",
    "    return a<b?a:b;",
    "}",
    "",
    "__device__ __forceinline__ float texp(float x) {",
    "    return expf(x);",
    "}",
    "",
    "__device__ __forceinline__ double texp(double x) {",
    "    return exp(x);",
    "}",
    "",
    "__device__ __forceinline__ float tabs(float x) {",
    "    return fabsf(x);",
    "}",
    "",
    "__device__ __forceinline__ double tabs(double x) {",
    "    return fabs(x);",
    "}",
    "",
    "template<typename T>",
    "__device__ __forceinline__",
    "void solve(",
    "    const T* P,const T* U,const T* X0,",
    "    const int* stopRows,T* out,",
    "    int N,int nHist,int nsub,T h)",
    "{",
    "    int i = blockIdx.x*blockDim.x+threadIdx.x;",
    "    if (i>=N) return;",
]

seen = set()

for raw in body:

    if raw == "    end":
        break

    line = raw.strip()

    if not line:
        continue

    if line == "for k = 1:last-1":
        lines.append(
            "    for(int k=0;k<stopRows[i]-1;++k) {"
        )
        continue

    if line == "for j = 1:nsub":
        lines.append(
            "        for(int j=0;j<nsub;++j) {"
        )
        continue

    if line == "end":
        lines.append("    }")
        continue

    match = re.fullmatch(
        r"(\w+)\s*=\s*(.+);",
        line
    )

    if not match:
        raise RuntimeError(
            f"Unsupported MATLAB expression: {line}"
        )

    name, expr = match.groups()

    expr = re.sub(
        r"Pg\(idx,(\d+)\)",
        lambda m: f"P[{int(m[1])-1}*N+i]",
        expr
    )

    expr = re.sub(
        r"X0g\((\d+)\)",
        lambda m: f"X0[{int(m[1])-1}]",
        expr
    )

    expr = re.sub(
        r"Ug\(k,(\d+)\)",
        lambda m: f"U[{int(m[1])-1}*nHist+k]",
        expr
    )

    expr = re.sub(
        r"\(\((\w+)-p11\)/width\)\^2",
        r"square((\1-p11)/width)",
        expr
    )

    expr = expr.replace(
        "sqrt(pi)",
        "T(1.7724538509055159)"
    )

    expr = re.sub(r"\bmax\(", "tmax(", expr)
    expr = re.sub(r"\bmin\(", "tmin(", expr)
    expr = re.sub(r"\bexp\(", "texp(", expr)
    expr = re.sub(r"\babs\(", "tabs(", expr)

    expr = re.sub(
        r"\b1e-([36])\b",
        r"T(1e-\1)",
        expr
    )

    if name == "alpha":
        expr = "tmin(tmax(p24,T(0)),T(1))"

    assert "^" not in expr, expr

    declaration = "T " if name not in seen else ""

    seen.add(name)

    lines.append(
        f"        {declaration}{name} = {expr};"
    )

outputs = (
    [f"x{i}" for i in range(1,10)]
    + ["pcmOut","Epcm","Eexternal","Eabsolute"]
)

for index, name in enumerate(outputs):

    assert name in seen

    lines.append(
        f"    out[{index}*N+i] = {name};"
    )

lines.append("}")

for bits, dtype in [(64,"double"),(32,"float")]:

    lines += [
        "",
        'extern "C" __global__',
        f"void greenhouse{bits}(",
        f"    const {dtype}* P,",
        f"    const {dtype}* U,",
        f"    const {dtype}* X0,",
        "    const int* stopRows,",
        f"    {dtype}* out,",
        f"    int N,int nHist,int nsub,{dtype} h)",
        "{",
        f"    solve<{dtype}>(",
        "        P,U,X0,stopRows,out,N,nHist,nsub,h);",
        "}",
    ]

target.write_text("\n".join(lines)+"\n")

print("Generated:",target)
print("CUDA lines:",len(lines))
