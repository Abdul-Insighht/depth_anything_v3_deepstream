# ONNX Export for Depth Anything V3

Exports DA3 models to ONNX for TensorRT / DeepStream deployment. Exported models go to `../models/` (gitignored).

---

## Setup

```bash
conda create -n da3-export python=3.11
conda activate da3-export
pip install -r requirements.txt
pip install -e path/to/depth-anything-3
```

> torch 2.6 is required — newer versions trigger `torch.export` which fails on DA3's data-dependent ops. Opset 17 forces the old TorchScript exporter.

---

## How to Export

Run from inside `path/to/depth-anything-3` so `depth_anything_3` is importable:

```bash
conda activate da3-export
cd path/to/depth-anything-3

python /path/to/depth_anything_v3_deepstream/export/export.py \
    --model-dir <model-id> \
    --height <H> --width <W> \
    --output-dir /path/to/depth_anything_v3_deepstream/models/ \
    --opset 17
```

---

## Models

### DA3METRIC-LARGE

```bash
python /path/to/depth_anything_v3_deepstream/export/export.py \
    --model-dir depth-anything/DA3METRIC-LARGE \
    --height 504 --width 504 \
    --output-dir /path/to/depth_anything_v3_deepstream/models/ \
    --opset 17
```

```
Input   image: [1, 3, 504, 504]  float32
Output  depth: [1, 1, 504, 504]  float32
```

Metric depth: `depth_m = focal_px * raw_output / 300.0`

**Required patch — `src/depth_anything_3/api.py`:**

```python
# Before
autocast_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

# After
autocast_dtype = torch.float16  # bfloat16 not supported by ONNX
```

---

## Why DA3-SMALL/BASE/LARGE Cannot Be Exported

These variants use DualDPT + RoPE positional encoding. RoPE contains two ONNX-incompatible patterns: `int(positions.max())` (data-dependent shape) and `torch.cartesian_prod` (no ONNX symbolic). DA3METRIC-LARGE and DA3MONO-LARGE use standard DPT with no RoPE.
