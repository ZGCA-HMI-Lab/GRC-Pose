# GRC-Pose Project Page

Project page: <https://zgca-hmi-lab.github.io/GRC-Pose/>

Repository: <https://github.com/ZGCA-HMI-Lab/GRC-Pose>

This directory is the GitHub Pages artifact for GRC-Pose. It contains the project page, the paper figures and videos, and an interactive 3D gallery with 16 recorded keyframes per example.

## Preview locally

From the repository root:

```bash
cd grc-pose-site
python -m http.server 4173
```

Open <http://127.0.0.1:4173/>. In **3D Demo**, choose an **Example** and drag **Keyframe** to inspect its RGB image, point cloud and tracked meshes.

## Video presentation

The 94-second project film appears under **TL;DR**. At 76 seconds, the whiteboard and pouring clips show the original RGB video, a close-up of the projected SAM 3D mesh, and the reconstructed scene. From 84 to 88 seconds, colored trails follow points on the surfaces of a white mug, a coffee pot, a toy dinosaur and a bamboo plate. Each inset shows a synchronized RGB close-up. The lower row projects the same poses onto the camera views as 3D boxes and coordinate axes.

The 3D tracking highlight follows a white mug and a toy dinosaur in HOT3D. For each frame, the left column pairs the original RGB view with a close-up of the projected 3D box and pose axes. The right panel shows the same instant in the reconstructed scene.

The interactive comparison shows a mug and a phone from HOT3D, plus a sugar box and a bleach bottle from YCBInEOAT. The phone clip uses frames 390–545 of `P0014_9a25ec6a`. All methods share a crop and a calibrated SAM 3D mesh. **Outside crop** indicates that the projected mesh falls entirely outside the displayed region.

The four videos linked under **Original comparisons** retain their full layouts, frame timing, labels and metrics from the paper supplement.

The two self-collected examples are continuous excerpts from task-scale videos:

| Example | Source interval | Duration | Retained presentation |
| --- | --- | --- | --- |
| Marker | 34.8–43.0 s | 8.2 s | Cap removal and writing; RGB input, SAM 3 mask, 2D marker pose, reconstructed 3D scene |
| Cup | 99.0–107.4 s | 8.4 s | Pouring and hand interaction; RGB input, SAM 3 mask, 2D cup pose, reconstructed 3D scene |

Both excerpts retain their 1920 × 1080 canvas at 10 fps. Their bottom-left panel now shows a synchronized RGB crop with the projected object box and pose axes. The marker view follows the marker through writing and put-away. The pouring view highlights the cup pose. The manifest records source descriptions and edit intervals without exposing machine-specific paths.

To transcode the original source clips into a separate checkout, provide the supplementary directory and self-collected source video. The script writes the original layouts and does not recreate the edited film or custom crops.

```bash
python grc-pose-site/scripts/prepare_video_media.py \
  --ffmpeg /path/to/ffmpeg \
  --supplementary-dir /path/to/supplementary/videos \
  --self-demo /path/to/self-collected-demo.mp4
```

The preparation helper requires `ffmpeg` and Pillow (`python -m pip install Pillow`).

Choose a baseline to compare synchronized videos side by side. Select **Wipe** to drag the divider across the same frame. The 3D viewer loads point clouds in small groups as you move through the sequence.
