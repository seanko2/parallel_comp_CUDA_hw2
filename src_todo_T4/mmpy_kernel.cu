// ;-*- mode: c;-*-
// Matrix multiply device code
#include <assert.h>
#include <math.h>
#include "../src/utils.h"
#include "../src/types.h"
#include "mytypes.h"
using namespace std;

#include <stdio.h>

#ifdef NAIVE
__global__ void matMul(int N, _FTYPE_ *C, _FTYPE_ *A, _FTYPE_ *B) {
    //I, J is the coordinates in C that we are calculating
    int I =  blockIdx.y*blockDim.y + threadIdx.y;
    int J =  blockIdx.x*blockDim.x + threadIdx.x;

    if((I < N) && (J < N)){
        _FTYPE_ _c = 0;
        for (unsigned int k = 0; k < N; k++) {
            _FTYPE_ a = A[I * N + k];
            _FTYPE_ b = B[k * N + J];
            _c += a * b;
        }
        C[I * N + J] = _c;
    }
}

#else
//You should be changing the kernel here for the non naive implementation.
__global__ mmpy(int N, _FTYPE_ *C, _FTYPE_ *A, _FTYPE_ *B){
//local shared storage

//__shared__ double As[TILEDIM_M][TILEDIM_K], Bs[TILEDIM_K][TILEDIM_N];
extern __shared__ double sharedMem[]; // shared_memory is 1d
double *As = sharedMem; //As points to start of shared_memory
double *Bs = As + (TILEDIM_M * TILEDIM_K); // We need space for M X K doubles for A  

//Within block
int ty = threadIdx.y; 
int tx = threadIdx.x;


int by = blockIdx.y; //row tile we want to compute for result matrix
int bx = blockIdx.x; //col tile we want to compute for result matrix
            //blockDim.y
int I = by * TILEDIM_M + ty;  // a thread block deals with M X N tile of C. Block dim = (N cols, M rows)
int J = bx * TILEDIM_N + tx;
double Cij = 0;

for (int kk=0; kk< N / TILEDIM_K; kk++){
    As[ty * TILEDIM_K + tx] = A[I*N + kk*TILEDIM_K+tx];
    Bs[ty * TILEDIM_K + tx] = B[(kk*TILEDIM_K+ty)*N + J];
    __syncthreads();

    for (int k=0; k< TILEDIM_K; k++){
    
        Cij+= As[ty][k] * Bs[k][tx];   
    }
    __syncthreads();
    }

//remainder tile for when N / TW 

C[I*N + J] = Cij;   

}
#endif
