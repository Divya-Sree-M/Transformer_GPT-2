#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
using namespace std;

vector<float> softmax(const vector<float> &logits){
    vector <float> probs(logits.size());
    float max=*max_element(logits.begin(),logits.end());
    float sum=0;
    for(int i=0;i<logits.size();i++){
        probs[i]=exp(logits[i]-max);
        sum+=probs[i];
    }
    for(auto &prob:probs){
        prob/=sum;
    }
    return probs;
}
int main(){
    const vector <float> logits={2.0f, 1.0f, 0.1f};
    vector <float> probs=softmax(logits);
    float sum=0;
    for(auto prob:probs){
        cout<<prob<<" ";
        sum+=prob;
    }
    if((sum-1)<1e-5)
    cout<<"\nVerification success\n";
    else cout<<"\nVerification failed\n";
}