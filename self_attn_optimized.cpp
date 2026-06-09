#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <limits>
using namespace std;
using Matrix=vector< vector<float>>;

void softmax(vector<float> &S){
    float max=*max_element(S.begin(),S.end());
    float sum=0;
    for(int i=0;i<S.size();i++){
        S[i]=exp(S[i]-max);
        sum+=S[i];
    }
    for(int i=0;i<S.size();i++){
        S[i]/=sum;
    }
}
Matrix self_attn(Matrix Q,Matrix K,Matrix V, bool causal=false){
    int n=Q.size(),d=Q[0].size(),dv=V[0].size();
    Matrix O(n, vector<float>(dv,0));
    float scale=1.0f/sqrt(d);
    for(int i=0;i<n;i++){
        vector<float> S(n,0);
        for(int j=0;j<n;j++){
            if(causal && j>i){
                S[j]= -numeric_limits<float>::infinity();
                continue;
            }
            float dot_prod=0;
            for(int k=0;k<d;k++){
                dot_prod+=Q[i][k]*K[j][k];
            }
            S[j]=dot_prod*scale;
        }
        softmax(S);
        for(int k=0;k<n;k++){
            cout<<S[k]<<" ";
        }
        cout<<endl;
        for(int j=0;j<dv;j++){
            float accum=0;
            for(int k=0;k<n;k++){
                accum+=S[k]*V[k][j];
            }
            O[i][j]=accum;
        }
    }
    return O;
}
int main(){
    Matrix Q = {
        {1.0f, 0.0f, 2.0f},
        {0.0f, 2.0f, 1.0f}
    };

    Matrix K = {
        {1.0f, 0.0f, 2.0f},
        {0.0f, 2.0f, 1.0f}
    };

    Matrix V = {
        {10.0f, 0.0f, 0.0f},
        {0.0f,  5.0f, 1.0f}
    };
    Matrix out=self_attn(Q,K,V,true);
    for(int i=0;i<out.size();i++){
        for(auto &o:out[i]){
            cout<<o<<" ";
        }
        cout<<endl;
    }
}