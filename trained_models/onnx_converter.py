import torch
import numpy as np
from pathlib import Path
import os
from ray.rllib.policy.policy import Policy

# Quantization imports
from onnxruntime.quantization import quantize_static, QuantType, QuantFormat, CalibrationDataReader

try:
    from onnxconverter_common import convert_float_to_float16
    import onnx

    HAS_CONVERTER = True
except ImportError:
    HAS_CONVERTER = False

# 1. Paths
current_dir = Path(__file__).parent.resolve()
base_dir = current_dir
output_dir = base_dir / "onnx_exports"
output_dir.mkdir(exist_ok=True, parents=True)


# 2. Wrapper for RLModule API
class RLlibONNXWrapper(torch.nn.Module):
    def __init__(self, rllib_model):
        super().__init__()
        self.model = rllib_model

    def forward(self, obs):
        batch = {"obs": obs}
        outputs = self.model(batch)
        if isinstance(outputs, dict):
            if "action_dist_inputs" in outputs:
                return outputs["action_dist_inputs"]
            elif "behavioural_logits" in outputs:
                return outputs["behavioural_logits"]
            else:
                return next(iter(outputs.values()))
        return outputs


def find_policy_path(checkpoint_root):
    for p in checkpoint_root.rglob("policy_state.pkl"):
        return p.parent
    return None


class CalibrationReader(CalibrationDataReader):
    def __init__(self, dummy_tensor):
        # "observations" must match the input_names=["observations"] from torch.onnx.export
        self.data = [{"observations": dummy_tensor.numpy()}]
        self.iterator = iter(self.data)

    def get_next(self):
        return next(self.iterator, None)


def apply_quantization(fp32_path, dummy_input):
    """Generates INT8 and FP16 versions of the provided ONNX file."""

    # --- INT8 Static Quantization ---
    int8_path = str(fp32_path).replace(".onnx", "_int8.onnx")
    print(f"    [Quantizing] Creating INT8 (Static): {Path(int8_path).name}")

    quantize_static(
        model_input=str(fp32_path),
        model_output=int8_path,
        calibration_data_reader=CalibrationReader(dummy_input),
        quant_format=QuantFormat.QDQ,
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QInt8,
        per_channel=False,
    )

    # --- Float16 Quantization ---
    if HAS_CONVERTER:
        fp16_path = str(fp32_path).replace(".onnx", "_fp16.onnx")
        print(f"    [Quantizing] Creating FP16: {Path(fp16_path).name}")
        model_fp32 = onnx.load(str(fp32_path))
        model_fp16 = convert_float_to_float16(model_fp32)
        onnx.save(model_fp16, fp16_path)
    else:
        print("    [Skip] onnxconverter-common not installed, skipping FP16.")


# Iterate through all checkpoint folders
for checkpoint_folder in base_dir.glob("checkpoint-*"):
    if not checkpoint_folder.is_dir():
        continue

    print(f"\n--- Processing: {checkpoint_folder.name} ---")
    policy_path = find_policy_path(checkpoint_folder)

    if policy_path is None:
        print(f"  [Error] No policy_state.pkl found in {checkpoint_folder.name}")
        continue

    try:
        # 3. Load the Policy
        policy = Policy.from_checkpoint(str(policy_path))
        raw_model = getattr(policy, "model", getattr(policy, "module", None))

        if raw_model is None:
            print("  [Error] Could not find underlying model/module.")
            continue

        raw_model.eval()
        onnx_compatible_model = RLlibONNXWrapper(raw_model)

        # 4. Prepare Dummy Input
        obs_shape = policy.observation_space.shape
        dummy_input = torch.randn(1, *obs_shape)

        # 5. Export Base FP32 ONNX
        output_filename = output_dir / f"{checkpoint_folder.name}.onnx"

        torch.onnx.export(
            onnx_compatible_model,
            dummy_input,
            str(output_filename),
            export_params=True,
            opset_version=12,
            input_names=["observations"],
            output_names=["actions"],
            dynamic_axes={"observations": {0: "batch_size"}, "actions": {0: "batch_size"}},
        )
        print(f"  [Success] Exported Base FP32: {output_filename.name}")

        # 6. Apply Quantization Mechanisms
        apply_quantization(output_filename, dummy_input)

    except Exception as e:
        print(f"  [Failed] {e}")

print("\nAll tasks complete. Check 'onnx_exports' for FP32, INT8, and FP16 versions.")
