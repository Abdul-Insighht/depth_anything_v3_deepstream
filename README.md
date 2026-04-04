# depth_anything_v3_deepstream: Real-time Depth Anything V3 with NVIDIA DeepStream

Real-time monocular depth estimation using [Depth Anything V3](https://github.com/ByteDance-Seed/Depth-Anything-3) as a production DeepStream 8.0 / TensorRT pipeline. Supports USB cameras, video files, and RTSP streams on desktop GPUs and NVIDIA Jetson.

![Demo](assets/demo.gif)

## Features

- **Real-time inference**: Full TensorRT FP16 pipeline via DeepStream 8.0
- **Metric depth**: DA3METRIC-LARGE (ViT-L) with TensorRT FP16 acceleration
- **GPU-accelerated visualization**: Percentile-normalized inferno colormap via CUDA (no CPU round-trips)
- **Flexible input**: Camera (V4L2), video file, RTSP stream, generic URI

## Benchmarks

Measured on RTX 5070 Laptop GPU (8 GiB), DeepStream 8.0, TensorRT FP16, 504×504, batch size 1.

| Model | Params | FPS | GPU Mem |
|-------|--------|-----|---------|
| DA3-SMALL | 34M | 30 | 522 MiB |
| DA3-BASE | 135M | 30 | 744 MiB |
| DA3-LARGE-1.1 | 411M | 30 | 1312 MiB |
| DA3-GIANT-1.1 | 1.15B | 12 | 2898 MiB |
| DA3METRIC-LARGE | 334M | 30 | 1208 MiB |
| DA3MONO-LARGE | 334M | 30 | 1208 MiB |

## Installation

### Dependencies

- NVIDIA DeepStream SDK 8.0
- CUDA Toolkit + TensorRT (bundled with DeepStream)
- GStreamer 1.0

### Model Export

The ONNX model is exported from the official DA3 checkpoint using the export script from [ros2-depth-anything-v3-trt](https://github.com/ika-rwth-aachen/ros2-depth-anything-v3-trt). See [`onnx/EXPORT_NOTES.md`](onnx/EXPORT_NOTES.md) for the exact steps, conda environment, and script modifications used to produce the current model.

The exported file lives at `onnx/DA3METRIC-LARGE.onnx`. On first run, DeepStream builds the TensorRT FP16 engine and caches it alongside the ONNX file — this takes ~90s on an RTX 3090 and is a one-time cost.

### Build

```bash
cd depth_anything_v3_deepstream
mkdir build && cd build
cmake ..
make -j$(nproc)
```

## Usage

```bash
# USB camera
./depth_anything_v3_deepstream --source-type camera --source-uri /dev/video0

# Video file
./depth_anything_v3_deepstream --source-type file --source-uri /path/to/video.mp4

# RTSP stream
./depth_anything_v3_deepstream --source-type rtsp \
  --source-uri rtsp://192.168.1.100:8554/stream
```

### Options

| Flag | Description | Default |
|------|-------------|---------|
| `--source-type` | `camera`, `file`, `rtsp`, `uri` | `camera` |
| `--source-uri` | Device path, file path, or stream URL | `/dev/video0` |
| `--framerate` | Target frame rate | `30` |
| `--config` | Path to nvinfer config file | see `configs/` |
| `--debug` | Emit pipeline DOT file | `false` |

## Docker

```bash
docker compose build
docker compose run --rm depth_anything_v3_deepstream bash
# Then build and run as above
```

## Architecture

```
Source → nvstreammux → nvinfer(DA3METRIC-LARGE) → depth_probe → nveglglessink
```

DA3 is a standalone encoder-decoder — unlike multi-task pipelines that share a backbone, the full model runs in a single `nvinfer` element. The pad probe extracts the depth tensor from `NvDsInferTensorMeta` and applies GPU-accelerated percentile normalization and inferno colormap rendering directly to the display surface.

The raw model output can be converted to metric depth in meters via:
```
metric_depth_m = focal_pixels × raw_output / 300.0
```
where `focal_pixels = (fx + fy) / 2` from the camera intrinsic matrix.

## License

- Code: Apache-2.0
- Depth Anything V3: see [upstream license](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/main/LICENSE)
- NVIDIA DeepStream SDK: NVIDIA proprietary

## References

- [Depth Anything V3](https://github.com/ByteDance-Seed/Depth-Anything-3)
- [ros2-depth-anything-v3-trt](https://github.com/ika-rwth-aachen/ros2-depth-anything-v3-trt) — ONNX export script
- [NVIDIA DeepStream SDK](https://developer.nvidia.com/deepstream-sdk)
- [dinov3_deepstream](https://github.com/Raessan/dinov3_deepstream) — related multi-task pipeline by the same author
