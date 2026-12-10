#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include "cpu_common/gemm_cpu.h"
static float rnd(unsigned*s){*s=*s*1103515245u+12345u;return ((*s>>8)&0xffff)/32768.0f-1.0f;}
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1e3+t.tv_nsec/1e6;}
int main(){unsigned sd=3;int bad=0;
 size_t gs[][2]={{512,1000},{25,7},{2048,1001},{9,3},{4096,4096},{1,5}};
 for(int c=0;c<6;c++){size_t ni=gs[c][0],no=gs[c][1];float*W=malloc(ni*no*4),*x=malloc(ni*4),*b=malloc(no*4),*y=malloc(no*4);
  for(size_t i=0;i<ni*no;i++)W[i]=rnd(&sd);for(size_t i=0;i<ni;i++)x[i]=rnd(&sd);for(size_t i=0;i<no;i++)b[i]=rnd(&sd);
  gemv_cpu(W,x,b,y,ni,no);double mx=0,mr=0;for(size_t i=0;i<no;i++){double s=b[i];for(size_t j=0;j<ni;j++)s+=(double)W[i*ni+j]*x[j];mx=fmax(mx,fabs(s-y[i]));mr=fmax(mr,fabs(s));}
  if(mx/(mr+1e-9)>1e-5){bad++;printf("FAIL gemv %zu %zu %.2e\n",ni,no,mx/mr);}free(W);free(x);free(b);free(y);}
 size_t ms[][3]={{64,32,400},{7,9,13},{256,64,256},{1,5,3},{80,80,33}};
 for(int c=0;c<5;c++){size_t M=ms[c][0],K=ms[c][1],N=ms[c][2];float*a=malloc(M*K*4),*b=malloc(K*N*4),*o=malloc(M*N*4);
  for(size_t i=0;i<M*K;i++)a[i]=rnd(&sd);for(size_t i=0;i<K*N;i++)b[i]=rnd(&sd);matmul_cpu(a,b,o,M,K,N);double mx=0,mr=0;
  for(size_t m=0;m<M;m++)for(size_t n=0;n<N;n++){double s=0;for(size_t k=0;k<K;k++)s+=(double)a[m*K+k]*b[k*N+n];mx=fmax(mx,fabs(s-o[m*N+n]));mr=fmax(mr,fabs(s));}
  if(mx/(mr+1e-9)>1e-5){bad++;printf("FAIL mm %zu %zu %zu\n",M,K,N);}free(a);free(b);free(o);}
 {size_t ni=25088,no=4096;float*W=malloc(ni*no*4),*x=malloc(ni*4),*y=malloc(no*4);for(size_t i=0;i<ni*no;i++)W[i]=1e-3f*(i%7);for(size_t i=0;i<ni;i++)x[i]=1;
  double t=now();gemv_cpu(W,x,NULL,y,ni,no);t=now()-t;printf("gemv VGG FC1 (25088x4096): %.1f ms = %.1f GB/s\n",t,ni*no*4/1e6/t);}
 printf("FALHAS: %d\n",bad);return bad;}
