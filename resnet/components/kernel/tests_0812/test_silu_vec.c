#include <stdio.h>
#include "../cpu_common/conv_cpu.h"
int main(){double w=0;for(float v=-100;v<100;v+=0.000713f){float o[4]={v,v*0.5f,-v,v*0.1f};cc_silu_vec(o,4);float in[4]={v,v*0.5f,-v,v*0.1f};
 for(int q=0;q<4;q++){double x=in[q],ref=x/(1+exp(-x));double e=fabs(o[q]-ref)/(fabs(ref)+1e-30);if(fabs(ref)>1e-30&&e>w)w=e;}}
 printf("silu vetorial rel max %.2e\n",w);}
