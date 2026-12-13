#include <stdio.h>
#include "../cpu_common/conv_cpu.h"
static double ref1(const float*in,const float*w,int co,int ci,int h,int wi,int p,int y,int x,int c){double s=0;
 for(int k=0;k<ci;k++)for(int i=0;i<3;i++)for(int j=0;j<3;j++){int iy=y+i-p,ix=x+j-p;if(iy<0||ix<0||iy>=h||ix>=wi)continue;s+=(double)in[(k*h+iy)*wi+ix]*w[((c*ci+k)*3+i)*3+j];}return s;}
int main(){int fails=0;double worst=0;
 int cs[][5]={{8,8,9,9,1},{16,24,13,11,1},{64,64,28,28,1},{12,20,7,10,0},{32,8,15,15,1},{9,13,6,6,1}};
 for(int q=0;q<6;q++){int ci=cs[q][0],co=cs[q][1],h=cs[q][2],wi=cs[q][3],p=cs[q][4];
  for(int act=0;act<3;act++){
  int oh=h+2*p-2,ow=wi+2*p-2;
  float*in=malloc(4*ci*h*wi),*w=malloc(4*co*ci*9),*o=malloc(4*co*oh*ow),*bi=malloc(4*co),*a=malloc(4*co),*b=malloc(4*co);
  for(int i=0;i<ci*h*wi;i++)in[i]=(rand()%2000-1000)/1000.f;for(int i=0;i<co*ci*9;i++)w[i]=(rand()%2000-1000)/3000.f;
  for(int i=0;i<co;i++){bi[i]=(rand()%100)/100.f;a[i]=1+(rand()%50)/100.f;b[i]=(rand()%100-50)/100.f;}
  conv_cpu(in,w,bi,a,b,act,o,co,ci,h,wi,3,3,1,p,1);
  double mx=0,mr=0;for(int c=0;c<co;c++)for(int y=0;y<oh;y++)for(int x=0;x<ow;x++){double v=(ref1(in,w,co,ci,h,wi,p,y,x,c)+bi[c])*a[c]+b[c];if(act==1)v=v>0?v:0;if(act==2)v=v/(1+exp(-v));double e=fabs(v-o[(c*oh+y)*ow+x]);if(e>mx)mx=e;if(fabs(v)>mr)mr=fabs(v);}
  double rel=mx/(mr+1e-9);if(rel>worst)worst=rel;if(rel>1e-4)fails++;printf("ci%d co%d %dx%d p%d act%d rel %.2e\n",ci,co,h,wi,p,act,rel);}}
 printf("falhas %d pior %.2e\n",fails,worst);}
