#include <iostream>
#include <cmath>
#include <vector>
using namespace std;

void layer_norm(
    float *out,
    float *mean,
    float *rstd,
    int B,int T,int C,
    const float *inp,
    const float *weights,
    const float *bias,
    float eps=1e-5f)
{
    for(int b=0;b<B;b++){
        for(int t=0;t<T;t++){
            int seq_idx=b*T+t;
            const float *x=inp+seq_idx*C;
            float *y=out+seq_idx*C;
            float sum=0;
            //mean
            for(int i=0;i<C;i++){
                sum+=x[i];
            }
            float m=sum/C;
            if(mean) mean[seq_idx]=m;
            //variance
            float var_sum=0;
            for(int i=0;i<C;i++){
                float x_cap=x[i]-m;
                var_sum+=x_cap*x_cap;
            }
            float v=var_sum/C;
            float r=1/sqrt(v+eps);
            if(rstd) rstd[seq_idx]=r;
            //normalization
            for(int i=0;i<C;i++){
                float x_hat=(x[i]-m)*r;
                y[i]=x_hat*weights[i]+bias[i];
            }
        }
    }
}
int main(){
    int B=1,T=2,C=4;
    vector<float> inp = {0.5f, 1.5f, -0.5f, 2.5f,   1.0f, 2.0f, 3.0f, 4.0f};
    vector<float> weights={1,1,1,1};
    vector<float> bias={0,0,0,0};
    vector<float> out(B*T*C,0);
    vector<float> mean(B*T,0);
    vector<float> rstd(B*T,0);
    layer_norm(out.data(),mean.data(),rstd.data(),B,T,C,inp.data(),weights.data(),bias.data());
    for (int t = 0; t < T; ++t) {
        std::cout << "Token " << t << " layer normalized: ";
        for (int i = 0; i < C; ++i) {
            std::cout << out[t * C + i] << " ";
        }
        std::cout << "\n";
    }
    return 0;
}