import torch
import numpy as np
import onnxruntime as ort
import time
import os
import csv
import subprocess
import ctypes
from pathlib import Path
from ray.rllib.policy.policy import Policy

# ---------------- CONFIG ----------------
np.random.seed(42)
torch.manual_seed(42)

base_path = Path(__file__).parent.resolve()
onnx_export_dir = base_path / "onnx_exports"
c_export_dir = base_path / "c_exports"
csv_output = base_path / "model_comparison.csv"

c_export_dir.mkdir(parents=True, exist_ok=True)

# Path to your compiled onnx2c executable
ONNX2C_EXEC = "/home/juanaznar/git/onnx2c/build/onnx2c"

OBS_DIM = 127
BENCHMARK_ITERS = 300
SWEEP_STEPS = 10

# Paper Label Mapping
CHECKPOINT_TO_PAPER_LABEL = {
    "checkpoint-PDR-LOW-202411301730": "MARLTC-S-EE",
    "checkpoint-PDR-HIGH-202411301943": "MARLTC-S-PDR",
    "checkpoint-PDR-VAR-202411302129": "MARLTC-D-PDR",
}

# ---------------- C WRAPPER (For Python-based Testing) ----------------
C_WRAPPER_CODE = """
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
"""

wrapper_path = c_export_dir / "c_benchmark_wrapper.c"
with open(wrapper_path, "w") as f:
    f.write(C_WRAPPER_CODE)


# ---------------- HELPERS ----------------
def find_policy_folder(checkpoint_path):
    for p in checkpoint_path.rglob("policy_state.pkl"):
        return p.parent
    return None


def extract_logits(res):
    if isinstance(res, dict):
        if res.get("action_dist_inputs") is not None:
            return res["action_dist_inputs"]
        if res.get("behavioural_logits") is not None:
            return res["behavioural_logits"]
        return next(iter(res.values()))
    return res


def build_sweep_dataset():
    vals = np.linspace(-1.0, 1.0, SWEEP_STEPS)
    inputs = []
    for i in range(OBS_DIM):
        for v in vals:
            x = torch.zeros(1, OBS_DIM)
            x[0, i] = v
            inputs.append(x)
    return torch.cat(inputs, dim=0)


# ---------------- MAIN ----------------
checkpoint_dirs = sorted(
    [d for d in base_path.iterdir() if d.is_dir() and d.name.startswith("checkpoint-")]
)
data_rows = []
parity_inputs = build_sweep_dataset()
parity_np = parity_inputs.numpy().astype(np.float32)

for ckpt_dir in checkpoint_dirs:
    ckpt_name = ckpt_dir.name
    paper_label = CHECKPOINT_TO_PAPER_LABEL.get(ckpt_name, ckpt_name)
    policy_folder = find_policy_folder(ckpt_dir)
    onnx_variants = list(onnx_export_dir.glob(f"{ckpt_name}*.onnx"))

    if not policy_folder or not onnx_variants:
        continue

    try:
        # --- PYTORCH Engine ---
        policy = Policy.from_checkpoint(str(policy_folder))
        pt_model = getattr(policy, "model", getattr(policy, "module", None))
        pt_model.eval()
        dummy_np = np.random.randn(1, OBS_DIM).astype(np.float32)
        dummy_torch = torch.from_numpy(dummy_np)

        with torch.no_grad():
            for _ in range(20):
                pt_model({"obs": dummy_torch})
            t0 = time.perf_counter()
            for _ in range(BENCHMARK_ITERS):
                pt_model({"obs": dummy_torch})
            pt_lat = ((time.perf_counter() - t0) / BENCHMARK_ITERS) * 1e6
            pt_logits = extract_logits(pt_model({"obs": parity_inputs})).cpu().numpy()

        pt_actions = np.argmax(pt_logits, axis=1)
        action_dim = pt_logits.shape[1]

        data_rows.append(
            {
                "model": paper_label,
                "variant": "original",
                "engine": "pytorch",
                "size_kb": os.path.getsize(policy_folder / "policy_state.pkl") / 1024,
                "latency_us": pt_lat,
                "decision_parity_pct": 100.0,
            }
        )
        print(f"\n[PT] {paper_label} processed.")

        for onnx_path in sorted(onnx_variants):
            variant = (
                onnx_path.name.replace(ckpt_name, "").replace(".onnx", "").strip("_") or "fp32"
            )

            # --- ONNX Engine ---
            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            in_name = sess.get_inputs()[0].name
            for _ in range(20):
                sess.run(None, {in_name: dummy_np})
            t0 = time.perf_counter()
            for _ in range(BENCHMARK_ITERS):
                sess.run(None, {in_name: dummy_np})
            onx_lat = ((time.perf_counter() - t0) / BENCHMARK_ITERS) * 1e6
            onx_actions = np.argmax(sess.run(None, {in_name: parity_np})[0], axis=1)
            onx_parity = np.mean(pt_actions == onx_actions) * 100

            data_rows.append(
                {
                    "model": paper_label,
                    "variant": variant,
                    "engine": "onnx",
                    "size_kb": os.path.getsize(onnx_path) / 1024,
                    "latency_us": onx_lat,
                    "decision_parity_pct": onx_parity,
                }
            )

            # --- C Engine (Export -> Patch -> True Bare-Metal Binary) ---
            c_file_path = c_export_dir / f"{onnx_path.stem}.c"
            so_file_path = c_export_dir / f"{onnx_path.stem}.so"
            bin_file_path = c_export_dir / f"{onnx_path.stem}.bin"
            elf_path = c_export_dir / f"{onnx_path.stem}.elf"

            # 1. Export C code from ONNX
            with open(c_file_path, "w") as c_out:
                subprocess.run(
                    [ONNX2C_EXEC, "-d", "batch_size:1", str(onnx_path)], stdout=c_out, check=True
                )

            # 2. Patch onnx2c INT8 Bug (undeclared i1 index)
            with open(c_file_path, "r") as f:
                c_code = f.read()
            c_code = c_code.replace("_zero_point[i1]", "_zero_point[0]").replace(
                "_scale[i1]", "_scale[0]"
            )
            with open(c_file_path, "w") as f:
                f.write(c_code)

            # 3. Compile .so Shared Library (For Python-side Latency/Parity Benchmark)
            # Optimized for size (-Os) and stripped of symbols (-s)
            subprocess.run(
                [
                    "gcc",
                    "-Os",
                    "-s",
                    "-shared",
                    "-fPIC",
                    "-flto",
                    str(c_file_path),
                    str(wrapper_path),
                    "-o",
                    str(so_file_path),
                    "-lm",
                ],
                check=True,
            )

            # 4. Compile ABSOLUTE MINIMUM Binary (.bin) for IoT proof
            # Use _start instead of main and -nostdlib to strip all OS overhead
            standalone_c = f"""#include <stdint.h>
void entry(const float* i, float* o);
void _start(){{
    float i[{OBS_DIM}]={{0}}; float o[{action_dim}];
    while(1) entry(i,o);
}}"""
            standalone_path = c_export_dir / f"main_{onnx_path.stem}.c"
            with open(standalone_path, "w") as f:
                f.write(standalone_c)

            # Compile to ELF with maximum stripping
            subprocess.run(
                [
                    "gcc",
                    "-Os",
                    "-s",
                    "-static",
                    "-ffreestanding",
                    "-nostdlib",
                    "-Wl,--gc-sections",
                    "-fno-stack-protector",
                    "-flto",
                    str(c_file_path),
                    str(standalone_path),
                    "-o",
                    str(elf_path),
                    "-lm",
                ],
                check=True,
            )

            # Extract RAW binary bytes (removes ELF headers)
            subprocess.run(
                ["objcopy", "-O", "binary", str(elf_path), str(bin_file_path)], check=True
            )
            if elf_path.exists():
                elf_path.unlink()

            # 5. Execute Benchmarking via ctypes
            c_lib = ctypes.CDLL(str(so_file_path))
            f_ptr = ctypes.POINTER(ctypes.c_float)
            c_lib.run_latency.argtypes = [f_ptr, f_ptr, ctypes.c_int]
            c_lib.run_latency.restype = ctypes.c_double
            c_lib.run_parity.argtypes = [f_ptr, f_ptr, ctypes.c_int, ctypes.c_int, ctypes.c_int]

            c_dummy_out = np.zeros(action_dim, dtype=np.float32)
            c_parity_out = np.zeros((len(parity_np), action_dim), dtype=np.float32)

            # Data conversion for ctypes
            c_lat = c_lib.run_latency(
                dummy_np.ctypes.data_as(f_ptr), c_dummy_out.ctypes.data_as(f_ptr), BENCHMARK_ITERS
            )
            c_lib.run_parity(
                parity_np.ctypes.data_as(f_ptr),
                c_parity_out.ctypes.data_as(f_ptr),
                len(parity_np),
                OBS_DIM,
                action_dim,
            )
            c_parity = np.mean(pt_actions == np.argmax(c_parity_out, axis=1)) * 100

            data_rows.append(
                {
                    "model": paper_label,
                    "variant": variant,
                    "engine": "c-compiled",
                    "size_kb": os.path.getsize(bin_file_path) / 1024,
                    "latency_us": c_lat,
                    "decision_parity_pct": c_parity,
                }
            )

            print(
                f"  -> {paper_label}-{variant} (C): Parity={c_parity:.2f}% | Latency={c_lat:.1f}us | BinSize={os.path.getsize(bin_file_path)/1024:.1f}KB"
            )

    except Exception as e:
        print(f"Error in {ckpt_name}: {e}")

# ---------------- SAVE RESULTS ----------------
if data_rows:
    with open(csv_output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=data_rows[0].keys())
        writer.writeheader()
        writer.writerows(data_rows)
    print(f"\nBenchmark complete. Results saved to {csv_output.name}")
