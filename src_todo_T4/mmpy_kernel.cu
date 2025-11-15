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
    const int SHARED_PADDING_K = 4;
    const int SHARED_PADDING_N = 0;
  
    extern __shared__ _FTYPE_ sharedMem[]; // shared_memory is 1d
    _FTYPE_ *As = sharedMem; //As points to start of shared_memory
    _FTYPE_ *Bs = As + (TILEDIM_M * (TILEDIM_K + SHARED_PADDING_K)); // We need space for M X K doubles for A

    //Within block
    int ty = threadIdx.y; 
    int tx = threadIdx.x;

    int by = blockIdx.y; //row tile we want to compute for result matrix
    int bx = blockIdx.x; //col tile we want to compute for result matrix
    
    // a thread block deals with M X N tile of C
    int I = by * TILEDIM_M + ty * TILESCALE_M;  
    int J = bx * TILEDIM_N + tx * TILESCALE_N;
    
    _FTYPE_ C_sub[TILESCALE_M * TILESCALE_N];
    //initialize a TS_M x TS_N tile of C
    for (int i = 0; i < TILESCALE_M * TILESCALE_N; i ++){
        C_sub[i] = 0;
    }

    int numTiles = ceilf(N / float(TILEDIM_K + SHARED_PADDING_K));

    for (int kk=0; kk< numTiles; kk++){ //loop over tiles in K dimension
      //printf("numtiles: %i\n", numTiles);

      //**LOADING**
      //Load A tile into shared memory
      for (int m = 0; m < TILESCALE_M; m++ ){
        int A_glob_row = I + m;
        //int partialAs_shared_loc = (ty * TILESCALE_M + m) * TILEDIM_K;
        int As_shared_loc_partial = (ty * TILESCALE_M + m) * (TILEDIM_K+SHARED_PADDING_K); 
        for(int k = 0; k < TILESCALE_K; k ++){
          int A_glob_col = kk * TILEDIM_K + tx * TILESCALE_K + k;
          int As_shared_loc = As_shared_loc_partial + (tx * TILESCALE_K + k); 
          
          if(A_glob_row < N && A_glob_col < N ){
              As[As_shared_loc] = A[A_glob_row * N + A_glob_col];
          }  
          else {
              As[As_shared_loc] = 0.0;
          }
        }
      }
      // Load B tile into shared memory
      for (int k = 0; k < TILESCALE_K; k++){
          int B_glob_row = kk * TILEDIM_K + ty * TILESCALE_K + k;  // row in B (K dimension)
          int Bs_shared_loc_partial = (ty * TILESCALE_K + k) * (TILEDIM_N+SHARED_PADDING_N);
          for (int n = 0; n < TILESCALE_N; n++){
            int B_glob_col = J + n;  // col in global B 
            int Bs_shared_loc = Bs_shared_loc_partial + (tx * TILESCALE_N + n);
            
            if(B_glob_row < N && B_glob_col < N){
                Bs[Bs_shared_loc] = B[B_glob_row * N + B_glob_col];
            }
            else {
                Bs[Bs_shared_loc] = 0.0;
            }
          }
      }
      __syncthreads();
    
      //**COMPUTATION**
      for (int k=0; k< TILEDIM_K; k++){ 
          //load col of length (Tilescale_M) length of As
          _FTYPE_ As_curr_col[TILESCALE_M];
          for(int m = 0; m < TILESCALE_M; m++){
              int shared_row = ty * TILESCALE_M + m;
              As_curr_col[m] = As[shared_row * (TILEDIM_K+SHARED_PADDING_K) + k];
          }
    
          //load (Tilescale_N) length row of Bs
          _FTYPE_ Bs_curr_row[TILESCALE_N];
          for(int n = 0; n < TILESCALE_N; n++){
              int shared_col = tx * TILESCALE_N + n;
              Bs_curr_row[n] = Bs[k * (TILEDIM_N+SHARED_PADDING_N) + shared_col];
          }
          
          for(int i = 0; i < TILESCALE_M; i ++){
            for(int j = 0; j < TILESCALE_N; j ++){
              C_sub[i * TILESCALE_N + j] += As_curr_col[i] * Bs_curr_row[j];
            }
          }
      }
      __syncthreads(); 
    }

//Store back into global memory
    for (int m = 0; m < TILESCALE_M; m ++){
      int row = I + m;
      for (int n = 0; n < TILESCALE_N; n ++){
        int col = J + n;
        if(row < N && col < N){
          C[row * N + col] = C_sub[m * TILESCALE_N + n];
        }
      }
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