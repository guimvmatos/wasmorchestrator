#include <stdio.h>
#include "../cpu_common/conv_cpu.h"
#include <time.h>
int main(){int fails=0;double worst=0;
 int cs[][6]={{16,9,9,3,1,1},{32,20,20,3,1,1},{64,40,40,3,1,1},{8,7,10,3,1,0},{12,13,11,3,2,1},{5,6,6,5,1,2},{128,80,80,3,1,1}};
 for(int q=0;q<7;q++){int ch=cs[q][0],h=cs[q][1],wi=cs[q][2],k=cs[q][3],s=cs[q][4],p=cs[q][5];
 for(int act=0;act<3;act++){int oh=(h+2*p-k)/s+1,ow=(wi+2*p-k)/s+1;
  float*in=malloc(4*ch*h*wi),*w=malloc(4*ch*k*k),*o=malloc(4*ch*oh*ow),*bi=malloc(4*ch),*a=malloc(4*ch),*b=malloc(4*ch);
  for(int i=0;i<ch*h*wi;i++)in[i]=(rand()%2000-1000)/1000.f;for(int i=0;i<ch*k*k;i++)w[i]=(rand()%2000-1000)/3000.f;
  for(int i=0;i<ch;i++){bi[i]=(rand()%100)/100.f;a[i]=1+(rand()%50)/100.f;b[i]=(rand()%100-50)/100.f;}
  conv_cpu(in,w,bi,a,b,act,o,ch,ch,h,wi,k,k,s,p,ch);
  double mx=0,mr=0;for(int c=0;c<ch;c++)for(int y=0;y<oh;y++)for(int x=0;x<ow;x++){double v=0;for(int i=0;i<k;i++)for(int j=0;j<k;j++){int iy=y*s+i-p,ix=x*s+j-p;if(iy<0||ix<0||iy>=h||ix>=wi)continue;v+=(double)in[(c*h+iy)*wi+ix]*w[(c*k+i)*k+j];}
   v=(v+bi[c])*a[c]+b[c];if(act==1)v=v>0?v:0;if(act==2)v=v/(1+exp(-v));double e=fabs(v-o[(c*oh+y)*ow+x]);if(e>mx)mx=e;if(fabs(v)>mr)mr=fabs(v);}
  double rel=mx/(mr+1e-9);if(rel>worst)worst=rel;if(rel>1e-5)fails++;}}
 printf("depthwise: falhas %d pior %.2e\n",fails,worst);
 // tempo: 128 canais 80x80
 int ch=128,h=80;float*in=calloc(ch*h*h,4),*w=calloc(ch*9,4),*o=malloc(4*ch*h*h);
 clock_t t=clock();for(int r=0;r<20;r++)conv_cpu(in,w,NULL,NULL,NULL,2,o,ch,ch,h,h,3,3,1,1,ch);
 double ms=(double)(clock()-t)/CLOCKS_PER_SEC*1000/20; printf("dw 128x80x80 novo %.2f ms (%.2f GMAC/s)\n",ms,ch*h*h*9/ms/1e6);
}
