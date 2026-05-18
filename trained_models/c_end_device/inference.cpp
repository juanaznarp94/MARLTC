#include "models/your_model.c"
#include <stdio.h>
#include <stdint.h>

// Quantization Parameters from your header
#define INPUT_SCALE 0.018855497241020203f
#define INPUT_ZERO_POINT -12
#define OUTPUT_SCALE 0.054231012341020203f // Replace with 'mlp_2' or final layer scale
#define OUTPUT_ZERO_POINT 0

// Buffers - Note the change to int8_t for the input
static int8_t observations_quantized[127];
static int8_t action_logits_quantized[5]; 

float read_sensor(int index) { return 0.5f; } 
void execute_action(int action) { printf("Executing action: %d\n", action); }

/**
 * Converts float sensor data to int8 based on model requirements
 */
int8_t quantize(float value) {
    int32_t q = (int32_t)(value / INPUT_SCALE) + INPUT_ZERO_POINT;
    if (q > 127) return 127;
    if (q < -128) return -128;
    return (int8_t)q;
}

void run_inference_cycle() {
    // 1. Pre-processing: Quantize the float inputs
    for(int i = 0; i < 127; i++) {
        float raw_val = read_sensor(i);
        observations_quantized[i] = quantize(raw_val);
    }

    // 2. Inference: Pass the int8 buffers to the onnx2c entry function
    // Ensure your 'entry' function signature matches (int8_t*, int8_t*)
    entry(observations_quantized, action_logits_quantized);

    // 3. Post-processing: Find the best action in the quantized space
    // (We don't need to dequantize to find the 'MAX' value, as quantization is monotonic)
    int best_action = 0;
    int8_t max_val = action_logits_quantized[0];
    
    for(int i = 1; i < 5; i++) {
        if(action_logits_quantized[i] > max_val) {
            max_val = action_logits_quantized[i];
            best_action = i;
        }
    }

    printf("Best Action Index: %d (Raw Score: %d)\n", best_action, max_val);
    execute_action(best_action);
}

int main() {
    printf("Starting Quantized Inference...\n");
    run_inference_cycle();
    return 0;
}