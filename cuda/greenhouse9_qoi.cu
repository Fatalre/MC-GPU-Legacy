#include <cuda_runtime.h>
#include <math.h>

template<typename T>
__device__ __forceinline__ T square(T x) { return x*x; }

template<typename T>
__device__ __forceinline__ T tmax(T a,T b) {
    return a>b?a:b;
}

template<typename T>
__device__ __forceinline__ T tmin(T a,T b) {
    return a<b?a:b;
}

__device__ __forceinline__ float texp(float x) {
    return expf(x);
}

__device__ __forceinline__ double texp(double x) {
    return exp(x);
}

__device__ __forceinline__ float tabs(float x) {
    return fabsf(x);
}

__device__ __forceinline__ double tabs(double x) {
    return fabs(x);
}

template<typename T>
__device__ __forceinline__
void solveQoI(
    const T* P,const T* U,const T* X0,
    T* out,
    int N,int nHist,int nsub,int startRow,T h)
{
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=N) return;
        T p1 = P[0*N+i];
        T p2 = P[1*N+i];
        T p3 = P[2*N+i];
        T p4 = P[3*N+i];
        T p5 = P[4*N+i];
        T p6 = P[5*N+i];
        T p7 = P[6*N+i];
        T p8 = P[7*N+i];
        T p9 = P[8*N+i];
        T p10 = P[9*N+i];
        T p11 = P[10*N+i];
        T p12 = P[11*N+i];
        T p13 = P[12*N+i];
        T p14 = P[13*N+i];
        T p15 = P[14*N+i];
        T p16 = P[15*N+i];
        T p17 = P[16*N+i];
        T p18 = P[17*N+i];
        T p19 = P[18*N+i];
        T p20 = P[19*N+i];
        T p21 = P[20*N+i];
        T p22 = P[21*N+i];
        T p23 = P[22*N+i];
        T p24 = P[23*N+i];
        T p25 = P[24*N+i];
        T p26 = P[25*N+i];
        T p27 = P[26*N+i];
        T p28 = P[27*N+i];
        T p29 = P[28*N+i];
        T p30 = P[29*N+i];
        T p31 = P[30*N+i];
        T x1 = X0[0];
        T x2 = X0[1];
        T x3 = X0[2];
        T x4 = X0[3];
        T x5 = X0[4];
        T x6 = X0[5];
        T x7 = X0[6];
        T x8 = X0[7];
        T x9 = X0[8];
        T Epcm = p1*0;
        T Eexternal = p1*0;
        T Eabsolute = p1*0;
        T Cin = tmax(p1,T(1e-6));
        T Cg1 = tmax(p13,T(1e-6));
        T Cg2 = tmax(p14,T(1e-6));
        T Cg3 = tmax(p15,T(1e-6));
        T Cg4 = tmax(p16,T(1e-6));
        T Cfloor = tmax(p27,T(1e-6));
        T width = tmax(p12,T(1e-3));
        T tauPCM = tmax(p23,T(1e-3));
        T tauWater = tmax(p26,T(1e-3));
        T alpha = tmin(tmax(p24,T(0)),T(1));
        T latent = p10/(T(1.7724538509055159)*width);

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

        T Tout = U[0*nHist+k];
        T I = U[1*nHist+k];
        T Tw = U[2*nHist+k];
        for(int j=0;j<nsub;++j) {
        T k1_1 = (p2*(Tout-x1)+p3*I+p4*(x2-x1)+p5*(x3-x1)+p6*(x4-x1)+p7*(x5-x1)+p8*(x6-x1)+p22*(20-x1)+p29*(x9-x1))/Cin;
        T k1_2 = (p4*(x1-x2)+p25*I+p30*(x9-x2))/tmax(p9+latent*texp(-square((x7-p11)/width)),T(1e-6));
        T k1_3 = (p17*(x8-x3)+p5*(x1-x3)+p21*(x4-x3))/Cg1;
        T k1_4 = (p18*(x8-x4)+p6*(x1-x4)+p21*((x3-x4)+(x5-x4)))/Cg2;
        T k1_5 = (p19*(x8-x5)+p7*(x1-x5)+p21*((x4-x5)+(x6-x5)))/Cg3;
        T k1_6 = (p20*(x8-x6)+p8*(x1-x6)+p21*(x5-x6))/Cg4;
        T k1_7 = (x2-x7)/tauPCM;
        T k1_8 = (Tw-x8)/tauWater;
        T k1_9 = (p28*(Tout-x9)+p29*(x1-x9)+p30*(x2-x9)+p31*I)/Cfloor;
        T e1q1 = p2*(Tout-x1);
        T e1q2 = p3*I;
        T e1q3 = p25*I;
        T e1q4 = p31*I;
        T e1q5 = p22*(20-x1);
        T e1q6 = p28*(Tout-x9);
        T e1q7 = p17*(x8-x3);
        T e1q8 = p18*(x8-x4);
        T e1q9 = p19*(x8-x5);
        T e1q10 = p20*(x8-x6);
        T ep1 = p4*(x1-x2)+p25*I+p30*(x9-x2);
        T ee1 = e1q1+e1q2+e1q3+e1q4+e1q5+e1q6+e1q7+e1q8+e1q9+e1q10;
        T ea1 = tabs(e1q1)+tabs(e1q2)+tabs(e1q3)+tabs(e1q4)+tabs(e1q5)+tabs(e1q6)+tabs(e1q7)+tabs(e1q8)+tabs(e1q9)+tabs(e1q10);
        T s2_1 = x1+h/2*k1_1;
        T s2_2 = x2+h/2*k1_2;
        T s2_3 = x3+h/2*k1_3;
        T s2_4 = x4+h/2*k1_4;
        T s2_5 = x5+h/2*k1_5;
        T s2_6 = x6+h/2*k1_6;
        T s2_7 = x7+h/2*k1_7;
        T s2_8 = x8+h/2*k1_8;
        T s2_9 = x9+h/2*k1_9;
        T k2_1 = (p2*(Tout-s2_1)+p3*I+p4*(s2_2-s2_1)+p5*(s2_3-s2_1)+p6*(s2_4-s2_1)+p7*(s2_5-s2_1)+p8*(s2_6-s2_1)+p22*(20-s2_1)+p29*(s2_9-s2_1))/Cin;
        T k2_2 = (p4*(s2_1-s2_2)+p25*I+p30*(s2_9-s2_2))/tmax(p9+latent*texp(-square((s2_7-p11)/width)),T(1e-6));
        T k2_3 = (p17*(s2_8-s2_3)+p5*(s2_1-s2_3)+p21*(s2_4-s2_3))/Cg1;
        T k2_4 = (p18*(s2_8-s2_4)+p6*(s2_1-s2_4)+p21*((s2_3-s2_4)+(s2_5-s2_4)))/Cg2;
        T k2_5 = (p19*(s2_8-s2_5)+p7*(s2_1-s2_5)+p21*((s2_4-s2_5)+(s2_6-s2_5)))/Cg3;
        T k2_6 = (p20*(s2_8-s2_6)+p8*(s2_1-s2_6)+p21*(s2_5-s2_6))/Cg4;
        T k2_7 = (s2_2-s2_7)/tauPCM;
        T k2_8 = (Tw-s2_8)/tauWater;
        T k2_9 = (p28*(Tout-s2_9)+p29*(s2_1-s2_9)+p30*(s2_2-s2_9)+p31*I)/Cfloor;
        T e2q1 = p2*(Tout-s2_1);
        T e2q2 = p3*I;
        T e2q3 = p25*I;
        T e2q4 = p31*I;
        T e2q5 = p22*(20-s2_1);
        T e2q6 = p28*(Tout-s2_9);
        T e2q7 = p17*(s2_8-s2_3);
        T e2q8 = p18*(s2_8-s2_4);
        T e2q9 = p19*(s2_8-s2_5);
        T e2q10 = p20*(s2_8-s2_6);
        T ep2 = p4*(s2_1-s2_2)+p25*I+p30*(s2_9-s2_2);
        T ee2 = e2q1+e2q2+e2q3+e2q4+e2q5+e2q6+e2q7+e2q8+e2q9+e2q10;
        T ea2 = tabs(e2q1)+tabs(e2q2)+tabs(e2q3)+tabs(e2q4)+tabs(e2q5)+tabs(e2q6)+tabs(e2q7)+tabs(e2q8)+tabs(e2q9)+tabs(e2q10);
        T s3_1 = x1+h/2*k2_1;
        T s3_2 = x2+h/2*k2_2;
        T s3_3 = x3+h/2*k2_3;
        T s3_4 = x4+h/2*k2_4;
        T s3_5 = x5+h/2*k2_5;
        T s3_6 = x6+h/2*k2_6;
        T s3_7 = x7+h/2*k2_7;
        T s3_8 = x8+h/2*k2_8;
        T s3_9 = x9+h/2*k2_9;
        T k3_1 = (p2*(Tout-s3_1)+p3*I+p4*(s3_2-s3_1)+p5*(s3_3-s3_1)+p6*(s3_4-s3_1)+p7*(s3_5-s3_1)+p8*(s3_6-s3_1)+p22*(20-s3_1)+p29*(s3_9-s3_1))/Cin;
        T k3_2 = (p4*(s3_1-s3_2)+p25*I+p30*(s3_9-s3_2))/tmax(p9+latent*texp(-square((s3_7-p11)/width)),T(1e-6));
        T k3_3 = (p17*(s3_8-s3_3)+p5*(s3_1-s3_3)+p21*(s3_4-s3_3))/Cg1;
        T k3_4 = (p18*(s3_8-s3_4)+p6*(s3_1-s3_4)+p21*((s3_3-s3_4)+(s3_5-s3_4)))/Cg2;
        T k3_5 = (p19*(s3_8-s3_5)+p7*(s3_1-s3_5)+p21*((s3_4-s3_5)+(s3_6-s3_5)))/Cg3;
        T k3_6 = (p20*(s3_8-s3_6)+p8*(s3_1-s3_6)+p21*(s3_5-s3_6))/Cg4;
        T k3_7 = (s3_2-s3_7)/tauPCM;
        T k3_8 = (Tw-s3_8)/tauWater;
        T k3_9 = (p28*(Tout-s3_9)+p29*(s3_1-s3_9)+p30*(s3_2-s3_9)+p31*I)/Cfloor;
        T e3q1 = p2*(Tout-s3_1);
        T e3q2 = p3*I;
        T e3q3 = p25*I;
        T e3q4 = p31*I;
        T e3q5 = p22*(20-s3_1);
        T e3q6 = p28*(Tout-s3_9);
        T e3q7 = p17*(s3_8-s3_3);
        T e3q8 = p18*(s3_8-s3_4);
        T e3q9 = p19*(s3_8-s3_5);
        T e3q10 = p20*(s3_8-s3_6);
        T ep3 = p4*(s3_1-s3_2)+p25*I+p30*(s3_9-s3_2);
        T ee3 = e3q1+e3q2+e3q3+e3q4+e3q5+e3q6+e3q7+e3q8+e3q9+e3q10;
        T ea3 = tabs(e3q1)+tabs(e3q2)+tabs(e3q3)+tabs(e3q4)+tabs(e3q5)+tabs(e3q6)+tabs(e3q7)+tabs(e3q8)+tabs(e3q9)+tabs(e3q10);
        T s4_1 = x1+h*k3_1;
        T s4_2 = x2+h*k3_2;
        T s4_3 = x3+h*k3_3;
        T s4_4 = x4+h*k3_4;
        T s4_5 = x5+h*k3_5;
        T s4_6 = x6+h*k3_6;
        T s4_7 = x7+h*k3_7;
        T s4_8 = x8+h*k3_8;
        T s4_9 = x9+h*k3_9;
        T k4_1 = (p2*(Tout-s4_1)+p3*I+p4*(s4_2-s4_1)+p5*(s4_3-s4_1)+p6*(s4_4-s4_1)+p7*(s4_5-s4_1)+p8*(s4_6-s4_1)+p22*(20-s4_1)+p29*(s4_9-s4_1))/Cin;
        T k4_2 = (p4*(s4_1-s4_2)+p25*I+p30*(s4_9-s4_2))/tmax(p9+latent*texp(-square((s4_7-p11)/width)),T(1e-6));
        T k4_3 = (p17*(s4_8-s4_3)+p5*(s4_1-s4_3)+p21*(s4_4-s4_3))/Cg1;
        T k4_4 = (p18*(s4_8-s4_4)+p6*(s4_1-s4_4)+p21*((s4_3-s4_4)+(s4_5-s4_4)))/Cg2;
        T k4_5 = (p19*(s4_8-s4_5)+p7*(s4_1-s4_5)+p21*((s4_4-s4_5)+(s4_6-s4_5)))/Cg3;
        T k4_6 = (p20*(s4_8-s4_6)+p8*(s4_1-s4_6)+p21*(s4_5-s4_6))/Cg4;
        T k4_7 = (s4_2-s4_7)/tauPCM;
        T k4_8 = (Tw-s4_8)/tauWater;
        T k4_9 = (p28*(Tout-s4_9)+p29*(s4_1-s4_9)+p30*(s4_2-s4_9)+p31*I)/Cfloor;
        T e4q1 = p2*(Tout-s4_1);
        T e4q2 = p3*I;
        T e4q3 = p25*I;
        T e4q4 = p31*I;
        T e4q5 = p22*(20-s4_1);
        T e4q6 = p28*(Tout-s4_9);
        T e4q7 = p17*(s4_8-s4_3);
        T e4q8 = p18*(s4_8-s4_4);
        T e4q9 = p19*(s4_8-s4_5);
        T e4q10 = p20*(s4_8-s4_6);
        T ep4 = p4*(s4_1-s4_2)+p25*I+p30*(s4_9-s4_2);
        T ee4 = e4q1+e4q2+e4q3+e4q4+e4q5+e4q6+e4q7+e4q8+e4q9+e4q10;
        T ea4 = tabs(e4q1)+tabs(e4q2)+tabs(e4q3)+tabs(e4q4)+tabs(e4q5)+tabs(e4q6)+tabs(e4q7)+tabs(e4q8)+tabs(e4q9)+tabs(e4q10);
        x1 = x1+h/6*(k1_1+2*k2_1+2*k3_1+k4_1);
        x2 = x2+h/6*(k1_2+2*k2_2+2*k3_2+k4_2);
        x3 = x3+h/6*(k1_3+2*k2_3+2*k3_3+k4_3);
        x4 = x4+h/6*(k1_4+2*k2_4+2*k3_4+k4_4);
        x5 = x5+h/6*(k1_5+2*k2_5+2*k3_5+k4_5);
        x6 = x6+h/6*(k1_6+2*k2_6+2*k3_6+k4_6);
        x7 = x7+h/6*(k1_7+2*k2_7+2*k3_7+k4_7);
        x8 = x8+h/6*(k1_8+2*k2_8+2*k3_8+k4_8);
        x9 = x9+h/6*(k1_9+2*k2_9+2*k3_9+k4_9);
        Epcm = Epcm+h/6*(ep1+2*ep2+2*ep3+ep4);
        Eexternal = Eexternal+h/6*(ee1+2*ee2+2*ee3+ee4);
        Eabsolute = Eabsolute+h/6*(ea1+2*ea2+2*ea3+ea4);
    }
    }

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
