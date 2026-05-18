
#include <stdint.h>
#include <time.h>

extern void entry(const float* input, float* output);

double run_latency(const float* dummy_input, float* dummy_output, int iters) {
    for(int i=0; i<20; i++) entry(dummy_input, dummy_output);
    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);
    for(int i=0; i<iters; i++) entry(dummy_input, dummy_output);
    clock_gettime(CLOCK_MONOTONIC, &end);
    return ((double)(end.tv_sec - start.tv_sec) * 1e6 + (end.tv_nsec - start.tv_nsec) / 1e3) / iters;
}

void run_parity(const float* inputs, float* outputs, int num_samples, int obs_dim, int action_dim) {
    for(int i=0; i<num_samples; i++) {
        entry(&inputs[i * obs_dim], &outputs[i * action_dim]);
    }
}
