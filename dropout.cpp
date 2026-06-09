#include <iostream>
#include <random>
using namespace std;
using Matrix=vector<vector<float>>;

void dropout(Matrix &inp,float &prob){
    srand(time(0));
    float scale=1.0f/(1.0f-prob);
    for(int i=0;i<inp.size();i++){
        for(int j=0;j<inp[0].size();j++){
            float x=(float)rand()/RAND_MAX;
            if(x<0.3)
            inp[i][j]=0.0f;
        }
    }
}
int main(){
    Matrix inp={
        {1.0, 2.0, 3.0},
        {4.0, 5.0, 6.0},
        {7.0, 8.0, 9.0}
    };
    float prob=0.3;
    dropout(inp,prob);
    for(int i=0;i<inp.size();i++){
        for(int j=0;j<inp[0].size() ;j++){
            cout<<inp[i][j]<<" ";
        }
        cout<<endl;
    }
}