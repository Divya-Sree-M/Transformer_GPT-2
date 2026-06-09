#include <iostream>
#include <vector>
#include <algorithm>
#include <cmath>
using namespace std;
using Matrix=vector<vector<float>>;
using Tensor=vector<Matrix>;

void cross_entropy(const Tensor &logits,int &B,int &T,int &V,float &loss){
    Matrix prob;
    const int ignore_idx=-100;
    for(int t=0;t<T-1;t++){
        prob.push_back(logits[0][t]);
    }
    vector<int> labels={1,2};
    float tot_loss=0.0f;
    for(int t=0;t<T-1;t++){
        float max=*max_element(prob[t].begin(),prob[t].end());
        float sum=0.0f;
        for(int v=0;v<V;v++){
            prob[t][v]=exp(prob[t][v]-max);
            sum+=prob[t][v];
        }
        for(int v=0;v<V;v++){
            prob[t][v]/=sum;
        }
        tot_loss+=-log(prob[t][labels[t]]);
    }
    loss=tot_loss/(T-1);
}
int main(){
    Tensor logits = {
        {
            {2.0, 5.0, 1.0, 0.5}, // Logits at position 0
            {1.0, 1.5, 4.0, 0.2}, // Logits at position 1
            {0.5, 0.5, 0.5, 3.0}  // Logits at position 2
        }
    };
    int B=logits.size();
    int T=logits[0].size();
    int V=logits[0][0].size();
    float loss=0.0f;
    cross_entropy(logits,B,T,V,loss);
    cout<<loss<<endl;
}