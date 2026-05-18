#include <stdint.h>
void entry(const float* i, float* o);
void _start(){
    float i[127]={0}; float o[14];
    while(1) entry(i,o);
}