# 3D example gallery

Run the gallery from the repository root.

```bash
python grc-pose-site/interactive-3d/app_3d.py --host 127.0.0.1 --port 7863
```

Open [the gallery](http://127.0.0.1:7863) in a WebGL browser. Choose one of three sequences under **Example**. The gallery opens with a single-object **Mug** view. Drag **Keyframe** or use the arrow keys to step through 16 recorded frames in chronological order. Each step updates the RGB image, scene points and poses of the visible objects together. Hover a tracked object to reveal its teal silhouette and name, then drag the 3D view to orbit and scroll to zoom. In the first two mug frames, the viewer adjusts tabletop point depths along camera rays so the table meets the mesh base while preserving its RGB projection. Saved scene points and tracking poses remain unchanged.

To view your own tracking results, follow the [3D visualization instructions](../../README.md#3d-visualization).
