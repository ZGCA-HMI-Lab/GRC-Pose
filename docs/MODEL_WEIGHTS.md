# Model weights

| Starting point | What to set up |
| --- | --- |
| New RGB video | [Three upstream models](#upstream-models) to prepare the scene, then the [tracker](#tracker-setup) |
| [12-frame marker demo](../README.md#full-tracker-on-the-prepared-marker-scene) or a prepared scene | [Tracker only](#tracker-setup). The scene already contains the masks, mesh, depth and calibration. |
| [96-frame replay](../demo/README.md#checkpoint-replay) | No downloads. The candidate bank and [recording-specific checkpoint](../demo/weights/marker_demo_posterior_seed41.pt) are bundled. |

Run shell commands from the GRC-Pose repository root in the [grc-pose environment](../README.md#installation). For an older installation, add the download client with `python -m pip install "huggingface-hub[cli]==0.36.2" PyYAML`.

## Upstream models

### 1. Request access

Sign in to Hugging Face and submit a separate request on each model page. The three checkpoints are distributed by Meta under their respective terms.

| Access request | What to download | Output for GRC-Pose |
| --- | --- | --- |
| [SAM 3D Objects](https://huggingface.co/facebook/sam-3d-objects) | The complete `checkpoints/` directory, including `pipeline.yaml` | A vertex-colored triangle mesh |
| [VGGT-Ω](https://huggingface.co/facebook/VGGT-Omega) | `vggt_omega_1b_512.pt` | Depth and intrinsics for each frame |
| [SAM 3](https://huggingface.co/facebook/sam3) | `sam3.pt` (base model) | A binary mask for each frame |

### 2. Download and check

Once approved, use a [read token](https://huggingface.co/settings/tokens) from the same account. Enter it at the login prompt. The [download script](../demo/setup_weights.py) uses the Hugging Face client’s saved login.

```bash
hf auth login
hf auth whoami
python demo/setup_weights.py upstream
python demo/setup_weights.py upstream --check
```

To download a single model, replace `upstream` with `sam3d`, `vggt` or `sam3`. To reuse existing files, arrange them as shown below or symlink the corresponding directories. Pass `--root /path/to/checkpoints` to use another location for either download or inspection.

```text
checkpoints/
├── sam-3d-objects/checkpoints/
│   ├── pipeline.yaml
│   └── …                       # companion configs and weights
├── vggt-omega/vggt_omega_1b_512.pt
└── sam3/sam3.pt
```

`--check` works offline. It checks for missing files, empty files and Git LFS pointers, including the files referenced by the SAM 3D pipeline. It does not load models or verify tensor contents. If a download returns 401 or 403, check the account shown by `hf auth whoami`, the token’s read permissions and the approval on that specific model page. Retry only the affected model.

### 3. Load the checkpoints and export a scene

Start with a short clip of one target. Put only its RGB frames in `data/raw/rgb/` as zero-padded PNGs of the same size, e.g. `000000.png`, `000001.png`. Use a fresh directory for each recording. Install each project in its **own environment** using the linked instructions. In each example, replace `/path/to/GRC-Pose` with the absolute repository path and adjust the checkpoint path if you used `--root`.

**SAM 3** · [Installation and video example](https://github.com/facebookresearch/sam3#installation)

Use the base SAM 3 checkpoint. Replace `"marker"` with a prompt that identifies one object in the first frame. The example follows that object's ID, writing an empty mask when it is absent. Inspect the masks before generating the mesh.

```python
from pathlib import Path
import numpy as np
from PIL import Image
from sam3.model_builder import build_sam3_predictor

root = Path("/path/to/GRC-Pose")
scene = root / "data/raw"
frames = sorted((scene / "rgb").glob("*.png"))
(scene / "masks").mkdir(exist_ok=True)
predictor = build_sam3_predictor(
    version="sam3", checkpoint_path=str(root / "checkpoints/sam3/sam3.pt")
)
session = predictor.handle_request(
    {"type": "start_session", "resource_path": str(scene / "rgb")}
)["session_id"]
try:
    first = predictor.handle_request({
        "type": "add_prompt", "session_id": session, "frame_index": 0, "text": "marker"
    })["outputs"]
    if len(first["out_obj_ids"]) != 1:
        raise ValueError("Choose a more specific prompt or select one target ID")
    target = first["out_obj_ids"][0]
    for result in predictor.handle_stream_request({
        "type": "propagate_in_video", "session_id": session,
        "propagation_direction": "forward", "start_frame_index": 0
    }):
        frame = frames[result["frame_index"]]
        out = result["outputs"]
        match = np.flatnonzero(out["out_obj_ids"] == target)
        with Image.open(frame) as image:
            mask = Image.new("L", image.size)
        if len(match):
            pixels = out["out_binary_masks"][match[0]]
            mask = Image.fromarray(np.asarray(pixels, dtype=np.uint8).squeeze() * 255)
        mask.save(scene / "masks" / frame.name)
finally:
    predictor.handle_request({"type": "close_session", "session_id": session})
```

**SAM 3D Objects** · [Environment setup](https://github.com/facebookresearch/sam-3d-objects/blob/main/doc/setup.md) · [Inference example](https://github.com/facebookresearch/sam-3d-objects#single-or-multi-object-3d-generation)

Run this snippet from the SAM 3D Objects checkout. Choose a clear view and its matching mask. The tracker needs the colored triangle mesh from `output["glb"]`. The upstream example’s `splat.ply` contains Gaussians and cannot be used as a triangle mesh.

The default pipeline also loads MoGe and DINOv2. See [offline setup](#offline-setup) for machines without internet access.

```python
import sys
from pathlib import Path

sys.path.insert(0, "notebook")
from inference import Inference, load_image, load_mask

root = Path("/path/to/GRC-Pose")
scene = root / "data/raw"
config = root / "checkpoints/sam-3d-objects/checkpoints/pipeline.yaml"
generate = Inference(str(config), compile=False)
frame = sorted((scene / "rgb").glob("*.png"))[0].name  # choose a clear view
output = generate(load_image(scene / "rgb" / frame), load_mask(scene / "masks" / frame), seed=42)
mesh = output["glb"]
if mesh is None or not len(mesh.faces) or mesh.visual.kind != "vertex":
    raise ValueError("Expected a triangle mesh with vertex colors")
mesh.export(str(scene / "mesh.ply"))
```

**VGGT-Ω** · [Installation and inference example](https://github.com/facebookresearch/vggt-omega#quick-start)

Use the 1B-512 model for the recording workflow. The 256 text-alignment and 416 reproduction checkpoints target other protocols. This short-clip example assumes the same resolution in every frame and a width-to-height ratio between 0.5 and 2.0, so the upstream loader only resizes the images.

```python
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.nn.functional import interpolate
from vggt_omega.models import VGGTOmega
from vggt_omega.utils.load_fn import load_and_preprocess_images
from vggt_omega.utils.pose_enc import encoding_to_camera

root = Path("/path/to/GRC-Pose")
checkpoint = root / "checkpoints/vggt-omega/vggt_omega_1b_512.pt"
model = VGGTOmega().cuda().eval()
model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
scene = root / "data/raw"
frames = sorted((scene / "rgb").glob("*.png"))
sizes = set()
for path in frames:
    with Image.open(path) as image:
        sizes.add(image.size)
if len(sizes) != 1:
    raise ValueError("Use RGB frames with a common resolution")
w, h = sizes.pop()
if not 0.5 <= w / h <= 2.0:
    raise ValueError("Align RGB and masks to the same crop before inference")
images = load_and_preprocess_images([str(p) for p in frames], image_resolution=512).cuda()
with torch.inference_mode():
    predictions = model(images)
    _, intrinsics = encoding_to_camera(
        predictions["pose_enc"], predictions["images"].shape[-2:]
    )
    depth = predictions["depth"][0].permute(0, 3, 1, 2).float()
    depth = interpolate(depth, (h, w), mode="bilinear", align_corners=False)[:, 0]
    K = intrinsics[0].float().clone()
    K[:, 0] *= w / images.shape[-1]
    K[:, 1] *= h / images.shape[-2]

for name in ("depth", "intrinsics"):
    (scene / name).mkdir(exist_ok=True)
for path, z, k in zip(frames, depth.cpu().numpy(), K.cpu().numpy(), strict=True):
    np.save(scene / "depth" / f"{path.stem}.npy", z)
    np.save(scene / "intrinsics" / f"{path.stem}.npy", k)
```

For other image layouts, undo any crop, padding and resizing for both depth and intrinsics, or align all inputs to the same cropped grid. See the [raw scene layout and scale conversion](UPSTREAM_MODELS.md#prepare-a-new-recording). Return to the GRC-Pose environment for [tracking](../README.md#track-your-own-object).

## Tracker setup

For the full tracker on the marker demo or on a new recording, request access to [DINOv3 ViT-B/16](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m). After approval, run `hf auth login` if you have not already signed in. Install the tested [DINOv3 source revision](https://github.com/facebookresearch/dinov3/tree/31703e4cbf1ccb7c4a72daa1350405f86754b6d1) once.

```bash
git clone https://github.com/facebookresearch/dinov3.git third_party/dinov3
git -C third_party/dinov3 checkout 31703e4cbf1ccb7c4a72daa1350405f86754b6d1
```

Return to [Full tracker on the prepared marker scene](../README.md#full-tracker-on-the-prepared-marker-scene). On first use, `run_demo.py` downloads the approved weights to `checkpoints/dinov3/model.safetensors` if that file is missing. PyTorch caches LoFTR Outdoor separately. You can reuse an existing installation with `python run_demo.py --dino-repo /path/to/dinov3 --weights /path/to/model.safetensors`. An explicit `--weights` path disables DINOv3 downloads.

## Offline setup

**Tracker.** On a connected machine, fetch the weights ahead of time and follow the [LoFTR cache instructions](UPSTREAM_MODELS.md#local-model-files). Transfer both files and the DINOv3 source checkout to the target machine.

```bash
python demo/setup_weights.py dinov3
python demo/setup_weights.py dinov3 --check
```

**SAM 3D Objects.** The upstream bundle check covers the files referenced by the pipeline's top-level configuration. Two additional dependencies are normally fetched at inference time. Keep the original bundle intact and make the changes below in a local copy.

- Download [MoGe](https://huggingface.co/Ruicheng/moge-vitl) with `hf download Ruicheng/moge-vitl model.pt`. Set `depth_model.model.pretrained_model_name_or_path` in `pipeline.yaml` to the absolute path of the transferred `model.pt`.
- Cache [DINOv2](https://github.com/facebookresearch/dinov2) on a connected machine with `python -c "import torch; torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14_reg')"`. Copy the source checkout and `checkpoints/dinov2_vitl14_reg4_pretrain.pth` from `torch.hub.get_dir()` to the corresponding cache on the target. To avoid a GitHub lookup, set `source: local` and `repo_or_dir: /absolute/path/to/facebookresearch_dinov2_main` alongside every `dino_model: dinov2_vitl14_reg` entry in both `ss_generator.yaml` and `slat_generator.yaml`.

**SAM 3.** If the first prompt fails with a cuBLAS error, check whether `LD_LIBRARY_PATH` loads a system CUDA toolkit ahead of the libraries supplied with PyTorch. Run SAM 3 in its own environment with the matching CUDA libraries.
