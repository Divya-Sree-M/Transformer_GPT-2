#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
using namespace std;
using Matrix=vector<vector<float>>;

void softmax(vector<float>&S,int valid_ele){
    float max=*max_element(S.begin(),S.begin()+valid_ele);
    float sum=0.0f;
    for(size_t i=0;i<valid_ele;i++){
        S[i]-=max;
        sum+=exp(S[i]);
    }
    for(size_t i=0;i<valid_ele;i++){
        S[i]=exp(S[i])/sum;
    }
}
void multi_head(Matrix &Q,Matrix &K,Matrix &V,int num_heads,Matrix &out){
    int emb_dim=Q[0].size();
    int seq_len=Q.size();
    int head_dim=emb_dim/num_heads;
    float scale=1.0f/sqrt((float)head_dim);
    for(int h=0;h<num_heads;h++){
        Matrix scores(seq_len,vector<float>(seq_len,0.0f));
        for(int i=0;i<seq_len;i++){
            for(int j=0;j<seq_len;j++){
                if(j>i) continue;
                float accum=0.0f;
                int col_off=h*head_dim;
                for(int k=0;k<head_dim;k++){
                    accum+=Q[i][k+col_off]*K[j][k+col_off];
                }
                scores[i][j]=accum*scale;
            }
            softmax(scores[i],i+1);
            int col_off=h*head_dim;
            for(int j=0;j<head_dim;j++){
                float accum=0.0f;
                for(int k=0;k<=i;k++){
                    accum+=scores[i][k]*V[k][j+col_off];
                }
                out[i][j+col_off]=accum;
            }
        }
    }
}
int main() {
    int seq_len = 3;   
    int embed_dim = 4;
    int num_heads = 2; 

    Matrix Q(seq_len, std::vector<float>(embed_dim, 1.0f));
    Matrix K(seq_len, std::vector<float>(embed_dim, 1.0f));
    Matrix V(seq_len, std::vector<float>(embed_dim, 2.0f));
    Matrix out(seq_len,vector<float>(embed_dim,0.0f));
    multi_head(Q, K, V, num_heads,out);

    std::cout << "Attention Output (2D Matrix Style):\n";
    for (const auto& row : out) {
        for (float val : row) std::cout << val << " ";
        std::cout << "\n";
    }
    return 0;
}