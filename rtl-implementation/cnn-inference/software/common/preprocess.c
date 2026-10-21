#include "preprocess.h"
#include "model_data.h"
#include <math.h>
int ecg_preprocess(const double raw[5000][2], uint32_t packed[2500]) {
    static double y[2500][2];
    double sum[2]={0,0},lo[2]={INFINITY,INFINITY},hi[2]={-INFINITY,-INFINITY};
    for(int i=0;i<5000;i++) for(int c=0;c<2;c++) if(!isfinite(raw[i][c])) return -1;
    for(int t=0;t<2500;t++) for(int c=0;c<2;c++) {
        double v=0;
        for(int k=0;k<127;k++) {
            int j=2*t+63-k;
            if(j>=0&&j<5000) v+=ecg_fir[k]*raw[j][c];
        }
        y[t][c]=v;sum[c]+=v;if(v<lo[c])lo[c]=v;if(v>hi[c])hi[c]=v;
    }
    if(hi[0]==lo[0]||hi[1]==lo[1]) return -1;
    for(int t=0;t<2500;t++) {
        uint16_t q[2];
        for(int c=0;c<2;c++) {
            double v=(y[t][c]-sum[c]/2500)/ecg_scales[c];
            if(v>8)v=8;
            if(v< -8)v=-8;
            /* Match golden's final float32 cast BEFORE integer quantization. */
            double normalized=(double)(float)v;
            int32_t n=(int32_t)nearbyint(normalized/(8.0/32767));
            if(n>32767)n=32767;
            if(n< -32767)n=-32767;
            q[c]=(uint16_t)(int16_t)n;
        }
        packed[t]=(uint32_t)q[0]|((uint32_t)q[1]<<16);
    }
    return 0;
}
