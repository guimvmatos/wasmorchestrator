#include <stdio.h>
#include "cpu_common/conv_cpu.h"
// referência: laço direto (o código antigo)
static void ref(const float*in,const float*w,const float*bias,const float*a,const float*b,int act,float*out,int co_,int ci_,int h,int wd,int kh,int kw,int s,int p,int g){
 int oh=(h+2*p-kh)/s+1, ow=(wd+2*p-kw)/s+1, cpg=ci_/g, opg=co_/g;
 for(int co=0;co<co_;co++){int gi=co/opg;for(int i=0;i<oh;i++)for(int j=0;j<ow;j++){double sum=0;
  for(int ci=0;ci<cpg;ci++)for(int ki=0;ki<kh;ki++)for(int kj=0;kj<kw;kj++){int y=i*s-p+ki,x=j*s-p+kj;if(y>=0&&y<h&&x>=0&&x<wd)sum+=in[(gi*cpg+ci)*h*wd+y*wd+x]*w[((co*cpg+ci)*kh+ki)*kw+kj];}
  out[(co*oh+i)*ow+j]=cc_epi((float)sum,co,bias,a,b,act);}}}
static float rnd(unsigned*s){*s=*s*1103515245u+12345u;return ((*s>>8)&0xffff)/32768.0f-1.0f;}
int main(){int cases[][9]={{3,32,32,64,7,7,2,3,1},{64,14,14,64,3,3,1,1,1},{64,9,11,128,1,1,2,0,1},{32,13,13,48,3,3,2,1,1},
 {17,7,7,70,3,3,1,1,1},{32,10,10,32,3,3,1,1,32},{64,8,8,128,3,3,1,1,2},{256,7,7,512,1,1,1,0,1},{3,20,20,16,3,3,2,1,1},
 {128,7,7,96,3,3,1,1,1},{40,15,17,72,3,3,1,1,1},{16,9,9,24,3,3,1,0,1},{64,16,16,64,1,1,1,0,1},{300,12,12,10,3,3,1,1,1},{48,23,23,5,5,5,1,2,1}};
 int bad=0;unsigned sd=1;
 for(int c=0;c<15;c++){int*q=cases[c];int ci=q[0],h=q[1],wd=q[2],co=q[3],kh=q[4],kw=q[5],s=q[6],p=q[7],g=q[8];
  int oh=(h+2*p-kh)/s+1,ow=(wd+2*p-kw)/s+1;int ni=ci*h*wd,nw=co*(ci/g)*kh*kw,no=co*oh*ow;
  float*x=malloc(ni*4),*w=malloc(nw*4),*bi=malloc(co*4),*aa=malloc(co*4),*bb=malloc(co*4),*o1=malloc(no*4),*o2=malloc(no*4);
  for(int i=0;i<ni;i++)x[i]=rnd(&sd);for(int i=0;i<nw;i++)w[i]=rnd(&sd)*0.1f;for(int i=0;i<co;i++){bi[i]=rnd(&sd);aa[i]=rnd(&sd);bb[i]=rnd(&sd);}
  for(int act=0;act<3;act++)for(int bn=0;bn<2;bn++){
   ref(x,w,bi,bn?aa:NULL,bb,act,o1,co,ci,h,wd,kh,kw,s,p,g);conv_cpu(x,w,bi,bn?aa:NULL,bb,act,o2,co,ci,h,wd,kh,kw,s,p,g);
   double mx=0,mr=0;for(int i=0;i<no;i++){double d=fabs(o1[i]-o2[i]);if(d>mx)mx=d;if(fabs(o1[i])>mr)mr=fabs(o1[i]);}
   double rel=mx/(mr+1e-9);if(rel>1e-5){bad++;printf("FAIL caso %d act %d bn %d rel %.2e\n",c,act,bn,rel);}}
 }
 // tempo: conv 3x3 64->64 em 56x56 (camada típica da ResNet-18)
 {int ci=64,h=56,co=64;float*x=malloc(ci*h*h*4),*w=malloc(co*ci*9*4),*o=malloc(co*h*h*4);for(int i=0;i<ci*h*h;i++)x[i]=rnd(&sd);for(int i=0;i<co*ci*9;i++)w[i]=rnd(&sd);
  #include <time.h>
  struct timespec t0,t1;clock_gettime(CLOCK_MONOTONIC,&t0);for(int r=0;r<5;r++)conv_cpu(x,w,NULL,NULL,NULL,1,o,co,ci,h,h,3,3,1,1,1);clock_gettime(CLOCK_MONOTONIC,&t1);
  double ms=((t1.tv_sec-t0.tv_sec)*1e3+(t1.tv_nsec-t0.tv_nsec)/1e6)/5;double gf=2.0*co*ci*9*h*h/1e9;printf("3x3 64->64 56x56: %.2f ms = %.1f GFLOP/s (nativo)\n",ms,gf/(ms/1e3));
  clock_gettime(CLOCK_MONOTONIC,&t0);ref(x,w,NULL,NULL,NULL,1,o,co,ci,h,h,3,3,1,1,1);clock_gettime(CLOCK_MONOTONIC,&t1);ms=(t1.tv_sec-t0.tv_sec)*1e3+(t1.tv_nsec-t0.tv_nsec)/1e6;printf("referência direta: %.1f ms\n",ms);}
 printf("FALHAS: %d\n",bad);return bad;}
