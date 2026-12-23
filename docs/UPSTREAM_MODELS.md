# Upstream models

For a new recording, [request access and set up the checkpoints](MODEL_WEIGHTS.md), then run each model in its own environment. The [tracking demo](../demo/README.md) consumes the exported files below.

| Model | Required output |
| --- | --- |
| [SAM 3](https://github.com/facebookresearch/sam3) | A binary mask of the same target in each frame |
| [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects) | One colored object mesh generated from a clear view and its mask |
| [VGGT-Ω](https://github.com/facebookresearch/vggt-omega) | Per-frame depth and camera intrinsics mapped back to the RGB resolution |

## Prepare a new recording

Export one target per directory. Align every array to the original RGB grid and use the same zero-padded frame ID in every folder.

```text
data/raw/
├── rgb/000000.png          # RGB image
├── masks/000000.png        # nonzero pixels mark the target
├── depth/000000.npy        # H × W camera-axis depth, floating point
├── intrinsics/000000.npy   # 3 × 3 OpenCV intrinsics, in pixels
└── mesh.ply                # triangle mesh with vertex colors
```

For a fixed calibration, replace `intrinsics/` with one `cam_K.txt`. Use [prepare_scene.py](../demo/prepare_scene.py) to convert estimated depth to the object scale and write a [tracker scene](../demo/README.md#input-format).

```bash
python demo/prepare_scene.py --input data/raw --output data/my_object
```

## Depth and scale

The monocular reconstruction and generated mesh can have different scales. The marker demo uses the mesh bounding-box diagonal as the object diameter D. For each frame, compute the diagonal b of the target mask's bounding box in pixels and the median positive depth z inside the mask. The scale estimate is `sqrt(fx * fy) * D / (b * z)`.

Replace missing scales with the median valid scale across the recording. Smooth with a centered five-frame median, multiply each depth map by its smoothed scale, clip to [0.05, 5.0] in the sample's mesh units and store the rounded result times 1,000 as uint16 PNG. Invalid depths remain zero. Use the elementwise median intrinsics for a fixed camera calibration. If mesh and depth already share the same units, skip rescaling. An arbitrary generated mesh scale does not establish physical distances in meters.

## Local model files

Follow the [tracker setup](MODEL_WEIGHTS.md#tracker-setup) for DINOv3 and LoFTR. The SHA-256 of the ViT-B/16 file used for the sample is `9a21ac3df0c63839d62612dda6f454d816c25611cc7a52966ed5a5a94921dc8b`.

To reuse downloaded DINOv3 files, pass `--dino-repo /path/to/dinov3 --weights /path/to/model.safetensors` to `run_demo.py`. For offline use, populate the PyTorch cache on a connected machine and copy the checkpoint to the same cache location on the target machine.

```bash
cache="$(python -c 'import torch; print(torch.hub.get_dir())')/checkpoints"
mkdir -p "$cache"
curl -fL https://cmp.felk.cvut.cz/~mishkdmy/models/loftr_outdoor.ckpt -o "$cache/loftr_outdoor.ckpt"
echo "21f5bec5968178e8bc8b7633441836fe5de4f47d861dd2cd7dc38e271b0479ec  $cache/loftr_outdoor.ckpt" | sha256sum -c -
```
