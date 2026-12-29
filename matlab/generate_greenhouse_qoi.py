from pathlib import Path

base = Path(__file__).resolve().parent.parent

source = base / "cuda" / "greenhouse9_ptx.cu"
target = base / "cuda" / "greenhouse9_qoi.cu"

s = source.read_text()

# Retain the existing verified device solver.

s = s.split('extern "C"', 1)[0]

def change(old, new):
    global s

    if s.count(old) != 1:
        raise RuntimeError(f"Unexpected source structure: {old}")

    s = s.replace(old, new, 1)

change("void solve(", "void solveQoI(")

change(
    "    const int* stopRows,T* out,",
    "    T* out,"
)

change(
    "    int N,int nHist,int nsub,T h)",
    "    int N,int nHist,int nsub,int startRow,T h)"
)

old_loop = "    for(int k=0;k<stopRows[i]-1;++k) {"

new_loop = """
    // Accumulate QoIs directly during the verified integration.

    T qAirMin = T(0);
    T qAirMax = T(0);
    T qPCMMax = T(0);

    T qPCMHeatMax = T(0);
    T qGravelMax = T(0);
    T qGravelFinal = T(0);

    T qPCM0 = T(0);

    T qg30 = T(0);
    T qg40 = T(0);
    T qg50 = T(0);
    T qg60 = T(0);

    T qClosure = T(0);

    int phaseCount = 0;
    int qValid = 1;

    for(int k=0;k<nHist;++k) {

        // Numerical diagnostics at every historical sample.

        if (!(isfinite(x1) && isfinite(x2) &&
              isfinite(x3) && isfinite(x4) &&
              isfinite(x5) && isfinite(x6) &&
              isfinite(x7) && isfinite(x8) &&
              isfinite(x9) && isfinite(Epcm) &&
              isfinite(Eexternal) && isfinite(Eabsolute))) {

            qValid = 0;
        }

        T stored =
            p1*(x1-X0[0]) +
            p13*(x3-X0[2]) +
            p14*(x4-X0[3]) +
            p15*(x5-X0[4]) +
            p16*(x6-X0[5]) +
            p27*(x9-X0[8]) +
            Epcm;

        T residual = tabs(stored-Eexternal) /
                     tmax(T(1),Eabsolute);

        qClosure = tmax(qClosure,residual);

        // Begin Day 2 without resetting thermal states.

        if (k==startRow) {

            qAirMin = x1;
            qAirMax = x1;

            qPCMMax = alpha*x2+(1-alpha)*x7;

            qPCM0 = Epcm;

            qg30 = x3;
            qg40 = x4;
            qg50 = x5;
            qg60 = x6;
        }

        if (k>=startRow) {

            T pcmObservation = alpha*x2+(1-alpha)*x7;

            qAirMin = tmin(qAirMin,x1);
            qAirMax = tmax(qAirMax,x1);

            qPCMMax = tmax(qPCMMax,pcmObservation);

            T deltaPCM = Epcm-qPCM0;

            T deltaGravel =
                p13*(x3-qg30) +
                p14*(x4-qg40) +
                p15*(x5-qg50) +
                p16*(x6-qg60);

            qPCMHeatMax = tmax(qPCMHeatMax,deltaPCM);
            qGravelMax = tmax(qGravelMax,deltaGravel);

            qGravelFinal = deltaGravel;

            // Match MATLAB's 10-second left-endpoint count.
            // Do not extend the final recorded observation.

            if (k<nHist-1 && x7>=T(35) && x7<=T(40)) {

                ++phaseCount;

            }

        }

        // Final state has already been included in the QoIs.

        if (k==nHist-1) break;
"""

change(old_loop, new_loop)

old_output = """        T pcmOut = alpha*x2+(1-alpha)*x7;
    out[0*N+i] = x1;
    out[1*N+i] = x2;
    out[2*N+i] = x3;
    out[3*N+i] = x4;
    out[4*N+i] = x5;
    out[5*N+i] = x6;
    out[6*N+i] = x7;
    out[7*N+i] = x8;
    out[8*N+i] = x9;
    out[9*N+i] = pcmOut;
    out[10*N+i] = Epcm;
    out[11*N+i] = Eexternal;
    out[12*N+i] = Eabsolute;
}"""

new_output = """
    out[0*N+i] = qAirMin;
    out[1*N+i] = qAirMax;
    out[2*N+i] = qAirMax-qAirMin;

    out[3*N+i] = qPCMMax;

    out[4*N+i] = qPCMHeatMax/T(1000);
    out[5*N+i] = qGravelMax/T(1000);
    out[6*N+i] = qGravelFinal/T(1000);

    out[7*N+i] = T(phaseCount)*T(nsub)*h/T(3600);

    out[8*N+i] = qClosure;
    out[9*N+i] = T(qValid);
}
"""

change(old_output, new_output)

s += """
extern "C" __global__
void greenhouse_qoi64(
    const double* P,
    const double* U,
    const double* X0,
    double* out,
    int N,
    int nHist,
    int nsub,
    int startRow,
    double h)
{
    solveQoI<double>(
        P,U,X0,out,N,nHist,nsub,startRow,h);
}
"""

target.write_text(s)

print("QoI CUDA source generated:", target)
print("The existing greenhouse9_ptx.cu remains unchanged.")
