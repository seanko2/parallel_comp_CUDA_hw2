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
  
    extern __shared__ _FTYPE_ sharedMem[]; // shared_memory is 1d
    _FTYPE_ *As = sharedMem; //As points to start of shared_memory
    _FTYPE_ *Bs = As + (TILEDIM_M * TILEDIM_K); // We need space for M X K doubles for A  

    //Within block
    int ty = threadIdx.y; 
    int tx = threadIdx.x;

    int by = blockIdx.y; //row tile we want to compute for result matrix
    int bx = blockIdx.x; //col tile we want to compute for result matrix
    
    //TILEDIM_M = blockDim.y if one block does 1 tile
    int I = by * TILEDIM_M + ty;  // a thread block deals with M X N tile of C. Block dim = (N cols, M rows)
    int J = bx * TILEDIM_N + tx;
    _FTYPE_ Cij[4] = {0,0,0,0};

    int numTiles = ceilf(N / float(TILEDIM_K));

    //We are decreasing the blockDim.y by 1/4, BlockDim.y = 8 BlockDim.x = 32
    //Dealing with a 32 x 32 tile of C still
    
    for (int kk=0; kk< numTiles; kk++){ //loop over tiles in K dimension
      //printf("numtiles: %i\n", numTiles);
      //kk * TILEDIM_K + tx is that global column index of A
      //tx is the column within tile and ty is the row within the tile
      if (I < N && kk * TILEDIM_K + tx < N){
          As[ty * TILEDIM_K + tx] = A[I*N + kk*TILEDIM_K + tx]; 
      }
      if ((I + 8)< N && kk * TILEDIM_K + tx < N){
          As[(ty + 8) * TILEDIM_K + tx] = A[(I + 8)*N + kk*TILEDIM_K + tx];
      }
      if ((I + 16)< N && kk * TILEDIM_K + tx < N){
          As[(ty + 16) * TILEDIM_K + tx] = A[(I + 16)*N + kk*TILEDIM_K + tx];
      }
      if ((I + 24)< N && kk * TILEDIM_K + tx < N){
          As[(ty + 24) * TILEDIM_K + tx] = A[(I + 24)*N + kk*TILEDIM_K + tx];
      }
      
      if (J < N && kk * TILEDIM_K + ty < N){  
          Bs[ty * TILEDIM_N + tx] = B[(kk*TILEDIM_K + ty)*N + J];
      }
    
      if (J < N && kk * TILEDIM_K + ty + 8 < N){
          Bs[(ty + 8) * TILEDIM_N + tx] = B[(kk*TILEDIM_K + ty + 8)*N + J];  
      }

      if (J < N && kk * TILEDIM_K + ty + 16 < N){
          Bs[(ty + 16) * TILEDIM_N + tx] = B[(kk*TILEDIM_K + ty + 16)*N + J];      
      }
      
      if (J < N && kk * TILEDIM_K + ty + 24 < N){
          Bs[(ty + 24) * TILEDIM_N + tx] = B[(kk*TILEDIM_K + ty + 24)*N + J];  
      }
      __syncthreads();
      int tileSize = min(TILEDIM_K, N - (kk * TILEDIM_K));
    
      for (int k=0; k< tileSize; k++){ 
                  Cij[0]+= As[ty * TILEDIM_K + k] * Bs[k * TILEDIM_N + tx];
                  Cij[1]+= As[(ty + 8) * TILEDIM_K + k] * Bs[k * TILEDIM_N + tx];
                  Cij[2]+= As[(ty + 16) * TILEDIM_K + k] * Bs[k * TILEDIM_N + tx];
                  Cij[3]+= As[(ty + 24) * TILEDIM_K + k] * Bs[k * TILEDIM_N + tx];
          }
      __syncthreads();
    }


    if (I < N && J < N){
          C[I*N + J] = Cij[0];
      }
    
    if (I + 8 < N && J < N){
       C[(I + 8) * N + J] = Cij[1];
    }  
    if (I + 16 < N && J < N){
       C[(I + 16) * N + J] = Cij[2];
    }
    if (I + 24 < N && J < N){
       C[(I + 24) * N + J] = Cij[3];
    }
  }
    #endif

/* 
    ****PRINT COMMANDS*****
    //printf("I: %d, J: %d \n", I, J); 
    
    
    print current block and thread info and As, Bs
    /* for (int m=0; m< TILEDIM_M; m++){
        for (int n=0; n< TILEDIM_N; n++){
            printf("Block (%d,%d) Thread (%d,%d) C[%d,%d] partial sum: %f\n", by, bx, ty, tx, by*TILEDIM_M + m, bx*TILEDIM_N + n, Cij);
        }
    }

    ***PRINT TILE***
       if (threadIdx.x == 0 && threadIdx.y == 0 && blockIdx.x == 0 && blockIdx.y == 0) {
        printf("=== Tile kk=%d ===\n", kk);
        printf("As contents (TILEDIM_M=%d x TILEDIM_K=%d):\n", TILEDIM_M, TILEDIM_K);
        for (int row = 0; row < TILEDIM_M; row++) {
            for (int col = 0; col < TILEDIM_K; col++) {
                printf("%f ", As[row * TILEDIM_K + col]);
            }
            printf("\n");
        }
      }
        printf("\n");
        if (threadIdx.x == 0 && threadIdx.y == 0 && blockIdx.x == 0 && blockIdx.y == 0) {
        printf("=== Tile kk=%d ===\n", kk);
        printf("Bs contents (TILEDIM_K=%d x TILEDIM_N=%d):\n", TILEDIM_K, TILEDIM_N);
        for (int row = 0; row < tileSize; row++) {
            for (int col = 0; col < TILEDIM_N; col++) {
                printf("%f ", Bs[row * TILEDIM_K + col]);
            }
            printf("\n");
        }
        }
      }*/