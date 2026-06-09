#include <iostream>
#include <vector>
#include <cmath>
#include <random>
using namespace std;
using Matrix=vector< vector<float>>;

void linear(const Matrix &inp,const Matrix &weights,const vector<float> &bias,Matrix &out){
    int T=inp.size(), C=inp[0].size(), OC=weights[0].size();

    for(int i=0;i<T;i++){
        for(int j=0;j<OC;j++){
            float sum=0;
            for(int k=0;k<C;k++){
                sum+=inp[i][k]*weights[k][j];
            }
            out[i][j]=sum+bias[j];
        }
    }
}
void gelu(Matrix &inp){
    int T=inp.size();
    int OC=inp[0].size();
    float root_pi=sqrt(2.0f/M_PI);
    for(int i=0;i<T;i++){
        for(int j=0;j<OC;j++){
            float x=inp[i][j];
            inp[i][j]=0.5f*x*(1.0f+tanhf(root_pi*(x+0.044715f*x*x*x)));
        }
    }
}
int main(){
    Matrix inp = {
        {1.0f, -0.5f},
        {-1.5f, 2.0f}
    };
    srand(time(0));
    int T=inp.size();
    int C=inp[0].size();
    int Hidden_C=4*C;
    Matrix w1(C, vector<float>(Hidden_C,0.0f));
    vector<float> b1(Hidden_C);
    Matrix w2(Hidden_C, vector<float>(C,0.0f));
    vector<float> b2(C);
    for(int i=0;i<C;i++){
        for(int j=0;j<Hidden_C;j++){
            w1[i][j]=(float)rand()/RAND_MAX-0.5f;
        }
    }
    for(int i=0;i<Hidden_C;i++){
        b1[i]=(float)rand()/RAND_MAX-0.5f;
    }
    for(int i=0;i<Hidden_C;i++){
        for(int j=0;j<C;j++){
            w2[i][j]=(float)rand()/RAND_MAX-0.5f;
        }
    }
    for(int i=0;i<C;i++){
        b2[i]=(float)rand()/RAND_MAX-0.5f;
    }
    Matrix out1(T,vector<float>(Hidden_C,0.0f));
    Matrix out2(T,vector<float>(C,0.0f));
    linear(inp,w1,b1,out1);
    gelu(out1);
    linear(out1,w2,b2,out2);
    for(int i=0;i<T;i++){
        for(int j=0;j<C;j++){
            cout<<out2[i][j]<<" ";
        }
        cout<<endl;
    }
}