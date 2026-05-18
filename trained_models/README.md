# Trained models

This directory contains the automated pipeline for converting trained Ray RLlib PyTorch models into highly optimized, bare-metal C code for deployment on constrained LoRa devices.

The pipeline handles model export, static quantization (INT8), C code generation, and rigorous benchmarking to ensure the compiled C code matches the original PyTorch model in both decision parity and performance.

## Directory Structure

```
trained_models/
│
├── log_files/              # [INPUT] Contains the original PyTorch/Ray RLlib checkpoints
├── onnx_exports/           # [OUTPUT] Generated ONNX models (FP32, FP16, INT8)
├── c_exports/              # [OUTPUT] Generated bare-metal C files and compiled shared libraries
│
├── onnx_converter.py       # Script 1: Converts Checkpoints -> ONNX
├── benchmark_models.py     # Script 2: Compiles to C and benchmarks all engines
└── model_comparison.csv    # [OUTPUT] Final benchmark results
```

## Quick Start

1. Generate ONNX Models:
```Bash
python onnx_converter.py
```
2. Compile to C & Benchmark:
(Ensure ONNX2C_EXEC path is set inside the script before running).
```Bash
python benchmark_models.py
```

## Ready to be deployed
Take the .c files from the `c_end_device` and models from the `c_exports/` folders. They contain the model weights and math logic. You can drop them directly into your microcontroller project (Arduino, ESP32, etc.)—no external libraries required.
