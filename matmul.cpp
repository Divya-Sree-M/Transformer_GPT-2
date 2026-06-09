#include <iostream>
#include <vector>
using namespace std;
using Matrix=vector< vector<float>>;

Matrix matmul(const Matrix &A,const Matrix &B){
    int N=A.size();
    int M=A[0].size();
    int K=B[0].size();
    Matrix C(N,vector<float>(K,0));
    for(int i=0;i<N;i++){
        for(int j=0;j<M;j++){
            float accum=0;
            for(int k=0;k<K;k++){
                accum+=A[i][k]*B[k][j];
            }
            C[i][j]=accum;
        }
    }
    return C;
}
void backprop(const Matrix &A,const Matrix &B,const Matrix &dC, Matrix &dA, Matrix &dB){
    int N=A.size();
    int M=A[0].size();
    int K=B[0].size();
    dA=Matrix(N,vector<float>(M,0));
    dB=Matrix(M,vector<float>(K,0));
    for(int i=0;i<N;i++){
        for(int j=0;j<M;j++){
            float sum=0;
            for(int k=0;k<K;k++){
                sum+=dC[i][k]*B[j][k];
            }
            dA[i][j]=sum;
        }
    }
    for(int i=0;i<M;i++){
        for(int j=0;j<K;j++){
            float sum=0;
            for(int k=0;k<N;k++){
                sum+=A[k][i]*dC[k][j];
            }
            dB[i][j]=sum;
        }
    }
}
void print(Matrix &mat){
    for(int i=0;i<mat.size();i++){
        for(int j=0;j<mat[0].size();j++){
            cout<<mat[i][j]<<" ";
        }
        cout<<endl;
    }
}
int main(){
    Matrix A = {{1.0f, 2.0f}, 
                {3.0f, 4.0f}};
                
    Matrix B = {{5.0f, 6.0f}, 
                {7.0f, 8.0f}};
    cout<<"Matrix C:\n";
    Matrix C=matmul(A,B);
    print(C);
    Matrix dC = {{1.0f, 1.0f}, 
                 {1.0f, 1.0f}};
    Matrix dA,dB;
    backprop(A,B,dC,dA,dB);
    cout<<"Matrix dA:\n";
    print(dA);
    cout<<"Matrix dB:\n";
    print(dB);
}