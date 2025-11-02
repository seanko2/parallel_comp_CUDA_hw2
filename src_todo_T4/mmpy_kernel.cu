// ;-*- mode: c;-*-
// Matrix multiply device code
#include <assert.h>
#include <math.h>
#include <iostream>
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
__global__ void matMul(int N, _FTYPE_ *C, _FTYPE_ *A, _FTYPE_ *B){
    //local shared storage

    //__shared__ double As[TILEDIM_M][TILEDIM_K], Bs[TILEDIM_K][TILEDIM_N];
    int tileDimK = min(TILEDIM_K, N);
    int tileDimM = min(TILEDIM_M, N);
    int tileDimN = min(TILEDIM_N, N);
    extern __shared__ _FTYPE_ sharedMem[]; // shared_memory is 1d
    _FTYPE_ *As = sharedMem; //As points to start of shared_memory
    _FTYPE_ *Bs = As + (TILEDIM_M * tileDimK); // We need space for M X K doubles for A  

    //Within block
    int ty = threadIdx.y; 
    int tx = threadIdx.x;

    int by = blockIdx.y; //row tile we want to compute for result matrix
    int bx = blockIdx.x; //col tile we want to compute for result matrix
                //blockDim.y
    int I = by * TILEDIM_M + ty;  // a thread block deals with M X N tile of C. Block dim = (N cols, M rows)
    int J = bx * TILEDIM_N + tx;
    _FTYPE_ Cij = 0;

    for (int kk=0; kk< N / tileDimK; kk++){ //loop over tiles in K dimension
        if (I < N && J < N) {
            printf("I: %d, J: %d \n", I, J);
            As[ty * tileDimK + tx] = A[I*N + kk*tileDimK+tx]; //packed row major
            Bs[ty * tileDimK + tx] = B[(kk*tileDimK+ty)*N + J]; //packed row major 
            __syncthreads();

            for (int k=0; k< tileDimK; k++){ 
                Cij+= As[ty * tileDimK + k] * Bs[k * tileDimK + tx];   
            }
            __syncthreads();
        }
    }
    // print current block and thread info and As, Bs
    /* for (int m=0; m< TILEDIM_M; m++){
        for (int n=0; n< TILEDIM_N; n++){
            printf("Block (%d,%d) Thread (%d,%d) C[%d,%d] partial sum: %f\n", by, bx, ty, tx, by*TILEDIM_M + m, bx*TILEDIM_N + n, Cij);
        }
    } */
    if (threadIdx.x == 0 && threadIdx.y == 0 && blockIdx.x == 0 && blockIdx.y == 0) {
        printf("As contents:\n");
        for (int i = 0; i < tileDimK * tileDimK; i++) {
            printf("%f ", As[i]);
        }
        printf("\n");
    }
    if (threadIdx.x == 0 && threadIdx.y == 0 && blockIdx.x == 0 && blockIdx.y == 0) {
        printf("Bs contents:\n");
        for (int i = 0; i < tileDimK * tileDimK; i++) {
            printf("%f ", Bs[i]);
        }
        printf("\n");
    }

    C[I*N + J] = Cij;   
}
#endif