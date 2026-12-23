import * as THREE from "./vendor/three.module.js";
import { OrbitControls } from "./vendor/OrbitControls.js";

const assetRoot = new URL("../visualization/web/", import.meta.url);
// OpenCV camera axes (right, down, forward) become a conventional Z-up view.
const VIEWER_FROM_CAMERA = new THREE.Matrix4().set(
  1, 0, 0, 0,
  0, 0, 1, 0,
  0, -1, 0, 0,
  0, 0, 0, 1
);
const OBJECT_LABELS = {
  mug_white: "Mug",
  keyboard: "Keyboard",
  mouse: "Mouse",
  dino_toy: "Dinosaur",
  plate_bamboo: "Plate",
  cellphone: "Phone",
};
const byId = (id) => document.getElementById(id);
const ui = {
  select: byId("case-select"),
  frameRange: byId("frame-range"),
  frameValue: byId("frame-value"),
  status: byId("status"),
  viewport: byId("viewport"),
  rgbInset: byId("rgb-inset"),
  tooltip: byId("object-tooltip"),
};

const state = {
  frame: 0,
  pointLimit: 75000,
  pointSize: 1.1,
  pendingFrame: null,
  current: null,
  resources: null,
};

let renderer;
let scene;
let camera;
let orbit;
let root;
const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();
let silhouette;
let hoveredResource = null;
let cursor = null;
let pickPending = false;
let hoverTimer;

const layerState = {
  frustum: true,
  points: true,
  meshes: true,
  background: true,
};

function assetURL(path) {
  return new URL(path, assetRoot).href;
}

function caseURL(caseId, path) {
  return assetURL(`cases/${caseId}/${path}`);
}

function caseLabel(meta) {
  return meta.objects.map((name) => OBJECT_LABELS[name] || name).join(", ");
}

async function fetchTyped(url, Type) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Could not load ${url}`);
  return new Type(await response.arrayBuffer());
}

function sceneChunkDescriptors(meta) {
  if (Array.isArray(meta.scene_chunks) && meta.scene_chunks.length) return meta.scene_chunks;
  return [{
    start_frame: 0,
    frame_count: meta.frame_count,
    scene_xyz: meta.scene_xyz,
    scene_rgb: meta.scene_rgb,
  }];
}

function sceneChunkIndexForFrame(meta, frame) {
  const chunks = sceneChunkDescriptors(meta);
  const index = chunks.findIndex((chunk) => (
    frame >= Number(chunk.start_frame) && frame < Number(chunk.start_frame) + Number(chunk.frame_count)
  ));
  if (index < 0) throw new Error(`No scene chunk covers frame ${frame}`);
  return index;
}

function trimSceneChunks(resources, anchorIndex) {
  if (resources.sceneChunks.size <= 3) return;
  const keep = new Set(
    [...resources.sceneChunks.keys()]
      .sort((left, right) => Math.abs(left - anchorIndex) - Math.abs(right - anchorIndex))
      .slice(0, 3)
  );
  resources.sceneChunks.forEach((_, index) => {
    if (!keep.has(index)) resources.sceneChunks.delete(index);
  });
}

async function loadSceneChunk(resources, chunkIndex) {
  const cached = resources.sceneChunks.get(chunkIndex);
  if (cached) return cached;
  const pending = resources.chunkLoads.get(chunkIndex);
  if (pending) return pending;
  const descriptor = sceneChunkDescriptors(resources.meta)[chunkIndex];
  if (!descriptor) throw new Error(`Invalid scene chunk ${chunkIndex}`);
  const request = Promise.all([
    fetchTyped(caseURL(resources.meta.id, descriptor.scene_xyz), Uint16Array),
    fetchTyped(caseURL(resources.meta.id, descriptor.scene_rgb), Uint8Array),
  ]).then(([sceneXYZ, sceneRGB]) => {
    const chunk = { ...descriptor, sceneXYZ, sceneRGB };
    resources.chunkLoads.delete(chunkIndex);
    resources.sceneChunks.set(chunkIndex, chunk);
    trimSceneChunks(resources, chunkIndex);
    return chunk;
  }).catch((error) => {
    resources.chunkLoads.delete(chunkIndex);
    throw error;
  });
  resources.chunkLoads.set(chunkIndex, request);
  return request;
}

function preloadSceneChunk(resources, chunkIndex) {
  if (chunkIndex < 0 || chunkIndex >= sceneChunkDescriptors(resources.meta).length) return;
  loadSceneChunk(resources, chunkIndex).catch((error) => console.warn("Scene prefetch failed:", error));
}

function setStatus(text, error = false) {
  ui.status.classList.toggle("error", error);
  ui.status.textContent = text;
}

function setControlsDisabled(disabled) {
  [ui.select, ui.frameRange].forEach(
    (element) => {
      element.disabled = disabled;
    }
  );
}

function initRenderer() {
  renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.setClearColor(0x0b1625, 1);
  ui.viewport.appendChild(renderer.domElement);

  scene = new THREE.Scene();
  camera = new THREE.PerspectiveCamera(45, 1, 0.01, 1000);
  camera.up.set(0, 0, 1);
  camera.position.set(1.5, 1.5, 1.0);
  orbit = new OrbitControls(camera, renderer.domElement);
  orbit.enableDamping = true;
  orbit.dampingFactor = 0.08;
  orbit.target.set(0, 0, 0);
  orbit.update();
  scene.add(new THREE.HemisphereLight(0xffffff, 0x76838c, 2.4));
  const keyLight = new THREE.DirectionalLight(0xffffff, 1.4);
  keyLight.position.set(2, -3, 4);
  scene.add(keyLight);
  root = new THREE.Group();
  scene.add(root);
  silhouette = makeSilhouette();
  const canvas = renderer.domElement;
  for (const type of ["pointerdown", "pointerleave", "pointercancel"]) {
    canvas.addEventListener(type, clearHover);
  }
  for (const type of ["pointermove", "pointerup"]) {
    canvas.addEventListener(type, (event) => {
      if (event.buttons || event.pointerType === "touch") return;
      cursor = { x: event.clientX, y: event.clientY };
      pickPending = true;
    });
  }
  orbit.addEventListener("change", () => {
    silhouette.visible = false;
    ui.tooltip.classList.remove("visible");
    ui.tooltip.setAttribute("aria-hidden", "true");
    clearTimeout(hoverTimer);
    if (cursor) hoverTimer = setTimeout(() => { pickPending = true; }, 120);
  });
  window.addEventListener("blur", clearHover);

  const resize = () => {
    clearHover();
    const rect = ui.viewport.getBoundingClientRect();
    const width = Math.max(1, Math.round(rect.width));
    const height = Math.max(1, Math.round(rect.height));
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    if (state.resources?.focus) frameObjects();
  };
  new ResizeObserver(resize).observe(ui.viewport);
  resize();
}

function disposeObject(object) {
  object.traverse((child) => {
    if (child.geometry) child.geometry.dispose();
    if (child.material) {
      const materials = Array.isArray(child.material) ? child.material : [child.material];
      materials.forEach((material) => material.dispose());
    }
  });
}

function clearResources() {
  clearHover();
  if (state.resources?.group) {
    disposeObject(state.resources.group);
    root.remove(state.resources.group);
  }
  state.resources = null;
  ui.rgbInset.getContext("2d").clearRect(0, 0, ui.rgbInset.width, ui.rgbInset.height);
}

// Draw the visible silhouette, including openings such as a mug handle.
// A depth-tested mask keeps other tracked objects in front of the selection.
function makeSilhouette() {
  const mask = new THREE.WebGLRenderTarget(1, 1, { samples: renderer.getPixelRatio() > 1 ? 0 : 4 });
  const maskScene = new THREE.Scene();
  maskScene.background = new THREE.Color(0);
  const selected = new THREE.MeshBasicMaterial({ side: THREE.DoubleSide });
  const occluder = new THREE.MeshBasicMaterial({ side: THREE.DoubleSide, color: 0 });
  const pixel = new THREE.Vector2();
  const material = new THREE.ShaderMaterial({
    uniforms: {
      mask: { value: mask.texture },
      pixel: { value: pixel },
      color: { value: new THREE.Color(0x63ead1) },
    },
    transparent: true,
    depthTest: false,
    depthWrite: false,
    vertexShader: `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = vec4(position.xy, 0., 1.);
      }`,
    fragmentShader: `
      varying vec2 vUv;
      uniform sampler2D mask;
      uniform vec2 pixel;
      uniform vec3 color;
      void main() {
        float center = texture2D(mask, vUv).r;
        float rim = 0.;
        for (int i = 0; i < 8; ++i) {
          float angle = float(i) * 0.78539816;
          vec2 offset = vec2(cos(angle), sin(angle)) * pixel * 2.5;
          rim = max(rim, texture2D(mask, vUv + offset).r);
        }
        gl_FragColor = vec4(color, max(0., rim - center));
        #include <colorspace_fragment>
      }`,
  });
  const overlay = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), material);
  overlay.frustumCulled = false;
  overlay.visible = false;
  overlay.renderOrder = 10;
  scene.add(overlay);

  // Reuse the mask while the pointer moves across the same stationary object.
  overlay.updateMask = (target, meshes) => {
    const canvas = renderer.domElement;
    mask.setSize(canvas.width, canvas.height);
    pixel.set(1 / canvas.clientWidth, 1 / canvas.clientHeight);
    for (const mesh of meshes) {
      const proxy = new THREE.Mesh(mesh.geometry, mesh === target ? selected : occluder);
      proxy.matrixAutoUpdate = false;
      proxy.matrix.copy(mesh.matrixWorld);
      maskScene.add(proxy);
    }
    renderer.setRenderTarget(mask);
    renderer.render(maskScene, camera);
    renderer.setRenderTarget(null);
    maskScene.clear();
    overlay.visible = true;
  };
  return overlay;
}

function clearHover() {
  clearTimeout(hoverTimer);
  cursor = null;
  pickPending = false;
  hoveredResource = null;
  silhouette.visible = false;
  ui.tooltip.classList.remove("visible");
  ui.tooltip.setAttribute("aria-hidden", "true");
  renderer.domElement.style.cursor = "";
}

function updateHover() {
  pickPending = false;
  if (!cursor || !state.resources || ui.frameRange.disabled) return;
  const rect = renderer.domElement.getBoundingClientRect();
  const x = cursor.x - rect.left;
  const y = cursor.y - rect.top;
  pointer.set(2 * x / rect.width - 1, 1 - 2 * y / rect.height);
  camera.updateMatrixWorld();
  root.updateMatrixWorld();
  raycaster.setFromCamera(pointer, camera);
  const meshes = state.resources.meshes.map(({ mesh }) => mesh).filter(mesh => mesh.visible);
  const hit = raycaster.intersectObjects(meshes, false)[0];
  if (!hit) {
    clearHover();
    return;
  }
  const resource = state.resources.meshes.find(({ mesh }) => mesh === hit.object);
  if (resource !== hoveredResource || !silhouette.visible) {
    silhouette.updateMask(hit.object, meshes);
    hoveredResource = resource;
    ui.tooltip.textContent = resource.label;
    ui.tooltip.classList.add("visible");
    ui.tooltip.setAttribute("aria-hidden", "false");
    renderer.domElement.style.cursor = "pointer";
  }
  // Flip the label near the edges so it never covers the pointer.
  const left = x + 22 + ui.tooltip.offsetWidth <= rect.width ? x + 14 : x - 14 - ui.tooltip.offsetWidth;
  const top = y + 22 + ui.tooltip.offsetHeight <= rect.height ? y + 14 : y - 14 - ui.tooltip.offsetHeight;
  ui.tooltip.style.left = `${Math.max(8, left)}px`;
  ui.tooltip.style.top = `${Math.max(8, top)}px`;
}

function makePoints(caseData) {
  const capacity = caseData.meta.point_capacity;
  const positions = new Float32Array(capacity * 3);
  const colors = new Float32Array(capacity * 3);
  const geometry = new THREE.BufferGeometry();
  const position = new THREE.BufferAttribute(positions, 3).setUsage(THREE.DynamicDrawUsage);
  const color = new THREE.BufferAttribute(colors, 3).setUsage(THREE.DynamicDrawUsage);
  geometry.setAttribute("position", position);
  geometry.setAttribute("color", color);
  geometry.setDrawRange(0, 0);
  const material = new THREE.PointsMaterial({
    size: state.pointSize,
    sizeAttenuation: false,
    vertexColors: true,
    transparent: false,
    // Keep dense scene support behind the foreground mesh in the mug views.
    // The reconstructed desk contains small depth outliers that otherwise
    // paint through the mesh even after the pose has been aligned.
    depthWrite: !(caseData.meta.foreground_objects?.length),
  });
  const points = new THREE.Points(geometry, material);
  points.frustumCulled = false;
  caseData.group.add(points);
  caseData.points = { points, position, color, positions, colors };
}

function makeCameraGuide(caseData) {
  const frustumGeometry = new THREE.BufferGeometry();
  const frustumPositions = new Float32Array(16 * 3);
  frustumGeometry.setAttribute("position", new THREE.BufferAttribute(frustumPositions, 3).setUsage(THREE.DynamicDrawUsage));
  const frustum = new THREE.LineSegments(
    frustumGeometry,
    new THREE.LineBasicMaterial({ color: 0x1f5d74 })
  );
  caseData.group.add(frustum);
  caseData.cameraGuide = { frustum, frustumPositions };
}

function matrixFromRowMajor(values, offset) {
  return new THREE.Matrix4().set(
    values[offset], values[offset + 1], values[offset + 2], values[offset + 3],
    values[offset + 4], values[offset + 5], values[offset + 6], values[offset + 7],
    values[offset + 8], values[offset + 9], values[offset + 10], values[offset + 11],
    values[offset + 12], values[offset + 13], values[offset + 14], values[offset + 15]
  );
}

function cameraFrameTransform(resources, frame) {
  const centerOffset = frame * 3;
  const rotationOffset = frame * 9;
  const center = resources.cameraCenters.subarray(centerOffset, centerOffset + 3);
  const rotation = resources.cameraRotations.subarray(rotationOffset, rotationOffset + 9);
  // `rotation` is world-from-camera.  Its transpose maps a world point into
  // the current camera frame.
  const r00 = rotation[0];
  const r01 = rotation[3];
  const r02 = rotation[6];
  const r10 = rotation[1];
  const r11 = rotation[4];
  const r12 = rotation[7];
  const r20 = rotation[2];
  const r21 = rotation[5];
  const r22 = rotation[8];
  return {
    center,
    r00,
    r01,
    r02,
    r10,
    r11,
    r12,
    r20,
    r21,
    r22,
    tx: -(r00 * center[0] + r01 * center[1] + r02 * center[2]),
    ty: -(r10 * center[0] + r11 * center[1] + r12 * center[2]),
    tz: -(r20 * center[0] + r21 * center[1] + r22 * center[2]),
  };
}

function worldToViewer(transform, x, y, z, target, offset) {
  const cameraX = transform.r00 * x + transform.r01 * y + transform.r02 * z + transform.tx;
  const cameraY = transform.r10 * x + transform.r11 * y + transform.r12 * z + transform.ty;
  const cameraZ = transform.r20 * x + transform.r21 * y + transform.r22 * z + transform.tz;
  target[offset] = cameraX;
  target[offset + 1] = cameraZ;
  target[offset + 2] = -cameraY;
}

function viewerFromWorldMatrix(resources, frame) {
  const transform = cameraFrameTransform(resources, frame);
  const cameraFromWorld = new THREE.Matrix4().set(
    transform.r00, transform.r01, transform.r02, transform.tx,
    transform.r10, transform.r11, transform.r12, transform.ty,
    transform.r20, transform.r21, transform.r22, transform.tz,
    0, 0, 0, 1
  );
  return new THREE.Matrix4().copy(VIEWER_FROM_CAMERA).multiply(cameraFromWorld);
}

async function makeMesh(caseId, objectMeta, group) {
  const [vertices, faces, rgb, poses, valid] = await Promise.all([
    fetchTyped(caseURL(caseId, objectMeta.vertices), Float32Array),
    fetchTyped(caseURL(caseId, objectMeta.faces), Uint32Array),
    fetchTyped(caseURL(caseId, objectMeta.rgb), Uint8Array),
    fetchTyped(caseURL(caseId, objectMeta.poses), Float32Array),
    fetchTyped(caseURL(caseId, objectMeta.valid), Uint8Array),
  ]);
  const colors = new Float32Array(rgb.length);
  for (let index = 0; index < rgb.length; index += 1) colors[index] = rgb[index] / 255;
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(vertices, 3));
  geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  geometry.setIndex(new THREE.BufferAttribute(faces, 1));
  const mesh = new THREE.Mesh(
    geometry,
    new THREE.MeshStandardMaterial({
      vertexColors: true,
      side: THREE.DoubleSide,
      roughness: 0.82,
      metalness: 0.0,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -1,
    })
  );
  geometry.computeVertexNormals();
  mesh.matrixAutoUpdate = false;
  mesh.renderOrder = 1;
  group.add(mesh);
  const trajectories = new Map();
  for (const [title, file] of Object.entries(objectMeta.trajectories || {})) {
    trajectories.set(title, file === objectMeta.poses ? poses : await fetchTyped(caseURL(caseId, file), Float32Array));
  }
  return {
    mesh,
    poses,
    valid,
    trajectories,
    name: objectMeta.name,
    label: OBJECT_LABELS[objectMeta.name] || objectMeta.name,
  };
}

function updatePoints() {
  const resources = state.resources;
  if (!resources) return;
  const frame = state.frame;
  const chunkIndex = sceneChunkIndexForFrame(resources.meta, frame);
  const chunk = resources.sceneChunks.get(chunkIndex);
  if (!chunk) return;
  const available = Number(resources.meta.scene_counts[frame]);
  const target = Math.min(state.pointLimit, available);
  const capacity = resources.meta.point_capacity;
  const sourceOffset = (frame - Number(chunk.start_frame)) * capacity * 3;
  const { positions, colors, position, color, points } = resources.points;
  const boundsMin = resources.meta.scene_bounds_min;
  const boundsMax = resources.meta.scene_bounds_max;
  const scale = [
    (boundsMax[0] - boundsMin[0]) / 65535,
    (boundsMax[1] - boundsMin[1]) / 65535,
    (boundsMax[2] - boundsMin[2]) / 65535,
  ];
  const denominator = Math.max(target - 1, 1);
  const sourceDenominator = Math.max(available - 1, 1);
  const transform = cameraFrameTransform(resources, frame);
  const displayPlane = resources.meta.scene_display_adjustments?.[String(frame)];
  const currentMin = [Infinity, Infinity, Infinity];
  const currentMax = [-Infinity, -Infinity, -Infinity];
  for (let outputIndex = 0; outputIndex < target; outputIndex += 1) {
    const sourceIndex = target === available
      ? outputIndex
      : Math.round((outputIndex * sourceDenominator) / denominator);
    const source = sourceOffset + sourceIndex * 3;
    const output = outputIndex * 3;
    const worldX = boundsMin[0] + chunk.sceneXYZ[source] * scale[0];
    const worldY = boundsMin[1] + chunk.sceneXYZ[source + 1] * scale[1];
    const worldZ = boundsMin[2] + chunk.sceneXYZ[source + 2] * scale[2];
    worldToViewer(transform, worldX, worldY, worldZ, positions, output);
    if (displayPlane) {
      const signedDistance = displayPlane.normal_viewer[0] * positions[output]
        + displayPlane.normal_viewer[1] * positions[output + 1]
        + displayPlane.normal_viewer[2] * positions[output + 2]
        - displayPlane.offset_m;
      if (Math.abs(signedDistance) <= displayPlane.inlier_threshold_m) {
        positions[output] *= displayPlane.depth_scale;
        positions[output + 1] *= displayPlane.depth_scale;
        positions[output + 2] *= displayPlane.depth_scale;
      }
    }
    currentMin[0] = Math.min(currentMin[0], positions[output]);
    currentMin[1] = Math.min(currentMin[1], positions[output + 1]);
    currentMin[2] = Math.min(currentMin[2], positions[output + 2]);
    currentMax[0] = Math.max(currentMax[0], positions[output]);
    currentMax[1] = Math.max(currentMax[1], positions[output + 1]);
    currentMax[2] = Math.max(currentMax[2], positions[output + 2]);
    colors[output] = chunk.sceneRGB[source] / 255;
    colors[output + 1] = chunk.sceneRGB[source + 1] / 255;
    colors[output + 2] = chunk.sceneRGB[source + 2] / 255;
  }
  position.needsUpdate = true;
  color.needsUpdate = true;
  points.geometry.setDrawRange(0, target);
  points.visible = layerState.points;
  points.material.size = state.pointSize;
  resources.currentBounds = { min: currentMin, max: currentMax };
}

function updateCameraGuide() {
  const resources = state.resources;
  if (!resources) return;
  const frame = state.frame;
  const { frustum, frustumPositions } = resources.cameraGuide;
  frustum.visible = layerState.frustum && Boolean(resources.meshes[0].trajectories.size);
  const intrinsicOffset = frame * 9;
  const intrinsic = resources.cameraIntrinsics.subarray(intrinsicOffset, intrinsicOffset + 9);
  const bounds = resources.currentBounds;
  const extent = bounds
    ? Math.hypot(bounds.max[0] - bounds.min[0], bounds.max[1] - bounds.min[1], bounds.max[2] - bounds.min[2])
    : 1.0;
  const depth = Math.min(0.12, Math.max(0.045, extent * 0.025));
  const halfWidth = depth * intrinsic[2] / Math.max(intrinsic[0], 1.0e-6);
  const halfHeight = depth * intrinsic[5] / Math.max(intrinsic[4], 1.0e-6);
  const localCorners = [
    [-halfWidth, depth, halfHeight], [halfWidth, depth, halfHeight],
    [halfWidth, depth, -halfHeight], [-halfWidth, depth, -halfHeight],
  ];
  const center = [0, 0, 0];
  const corners = localCorners;
  let cursor = 0;
  const writeSegment = (start, end) => {
    frustumPositions.set(start, cursor);
    frustumPositions.set(end, cursor + 3);
    cursor += 6;
  };
  corners.forEach((corner) => writeSegment(center, corner));
  corners.forEach((corner, index) => writeSegment(corner, corners[(index + 1) % corners.length]));
  frustum.geometry.attributes.position.needsUpdate = true;
}

function updateMeshes() {
  if (!state.resources) return;
  const offset = state.frame * 16;
  const viewerFromWorld = viewerFromWorldMatrix(state.resources, state.frame);
  state.resources.meshes.forEach((resource) => {
    resource.mesh.visible = Boolean(resource.valid[state.frame]);
    resource.mesh.visible = resource.mesh.visible && layerState.meshes;
    if (resource.mesh.visible) {
      resource.mesh.matrix.copy(viewerFromWorld).multiply(matrixFromRowMajor(resource.poses, offset));
      resource.mesh.matrixWorldNeedsUpdate = true;
    }
  });
}

function drawRGBInset() {
  const resources = state.resources;
  if (!resources?.atlas) return;
  const atlas = resources.atlas;
  const { columns, width, height } = resources.meta.rgb_atlas;
  const context = ui.rgbInset.getContext("2d");
  context.clearRect(0, 0, ui.rgbInset.width, ui.rgbInset.height);
  const sourceX = (state.frame % columns) * width;
  const sourceY = Math.floor(state.frame / columns) * height;
  context.drawImage(atlas, sourceX, sourceY, width, height, 0, 0, ui.rgbInset.width, ui.rgbInset.height);
}

function updateDetails() {
  if (!state.resources) return;
  const frameCount = state.resources.meta.frame_count;
  const rawFrame = state.resources.meta.frame_indices[state.frame];
  ui.frameRange.value = String(state.frame);
  ui.frameValue.value = `${state.frame + 1}/${frameCount}`;
  setStatus(`Keyframe ${state.frame + 1}/${frameCount} (recorded frame ${rawFrame}).`);
}

function setFrame(value) {
  const resources = state.resources;
  if (!resources) return;
  clearHover();
  const target = Math.max(0, Math.min(Math.round(Number(value)), resources.meta.frame_count - 1));
  const chunkIndex = sceneChunkIndexForFrame(resources.meta, target);
  if (!resources.sceneChunks.has(chunkIndex)) {
    state.pendingFrame = target;
    ui.frameValue.value = "…";
    setStatus("Loading keyframe...");
    loadSceneChunk(resources, chunkIndex).then(() => {
      if (state.resources === resources && state.pendingFrame === target) setFrame(target);
    }).catch((error) => {
      if (state.resources !== resources || state.pendingFrame !== target) return;
      state.pendingFrame = null;
      updateDetails();
      setStatus("Could not load frame. Move the slider to retry.", true);
      console.error(error);
    });
    return;
  }
  state.pendingFrame = null;
  state.frame = target;
  updatePoints();
  updateCameraGuide();
  updateMeshes();
  if (!resources.meshes[0].trajectories.size) frameObjects();
  drawRGBInset();
  updateDetails();
  preloadSceneChunk(resources, chunkIndex + 1);
}

// Keep the tracked objects in view while preserving the user's orbit and zoom.
function frameObjects() {
  const resources = state.resources;
  const bounds = new THREE.Box3();
  for (const { mesh } of resources.meshes) {
    if (mesh.visible) bounds.expandByObject(mesh, true);
  }
  if (bounds.isEmpty()) return;
  const center = bounds.getCenter(new THREE.Vector3());
  const { width, height } = renderer.domElement.getBoundingClientRect();
  const top = Math.min(height * 0.36, 148);
  camera.setViewOffset(width, height, 0, -top / 2, width, height);

  // Fit the visible meshes below the controls in the current viewing direction.
  const back = resources.focus
    ? camera.position.clone().sub(orbit.target).normalize()
    : center.clone().normalize().negate();
  const right = new THREE.Vector3().crossVectors(camera.up, back).normalize();
  const up = new THREE.Vector3().crossVectors(back, right);
  const halfFov = Math.tan(THREE.MathUtils.degToRad(camera.fov * 0.5));
  const horizontal = halfFov * camera.aspect * 0.76;
  const vertical = halfFov * (1 - top / height) * 0.77;
  let distance = 0.08;
  const vertex = new THREE.Vector3();
  for (const { mesh } of resources.meshes) {
    if (!mesh.visible) continue;
    const positions = mesh.geometry.attributes.position;
    for (let i = 0; i < positions.count; ++i) {
      vertex.fromBufferAttribute(positions, i).applyMatrix4(mesh.matrixWorld).sub(center);
      const x = Math.abs(vertex.dot(right)) / horizontal;
      const y = Math.abs(vertex.dot(up)) / vertical;
      distance = Math.max(distance, vertex.dot(back) + Math.max(x, y));
    }
  }

  // Frame the reconstructed workspace with the tracked object. Scene points
  // cover the full RGB view, while fitting only the mesh crops the room down
  // to a small patch around the object. A robust sample keeps a few depth
  // outliers from making the object unnecessarily small.
  const pointPositions = resources.points.positions;
  const pointCount = resources.points.points.geometry.drawRange.count;
  const pointStride = Math.max(1, Math.floor(pointCount / 12000));
  const sceneDistances = [];
  for (let index = 0; index < pointCount; index += pointStride) {
    const point = index * 3;
    vertex.set(
      pointPositions[point] - center.x,
      pointPositions[point + 1] - center.y,
      pointPositions[point + 2] - center.z
    );
    const x = Math.abs(vertex.dot(right)) / horizontal;
    const y = Math.abs(vertex.dot(up)) / vertical;
    sceneDistances.push(vertex.dot(back) + Math.max(x, y));
  }
  if (sceneDistances.length) {
    sceneDistances.sort((left, right) => left - right);
    const contextDistance = sceneDistances[Math.floor((sceneDistances.length - 1) * 0.78)];
    distance = Math.max(distance, contextDistance);
  }
  const previous = resources.focus;
  const offset = previous
    ? camera.position.clone().sub(orbit.target).multiplyScalar(distance / previous.distance)
    : back.multiplyScalar(distance);
  const pan = previous ? orbit.target.clone().sub(previous.center) : new THREE.Vector3();
  orbit.target.copy(center).add(pan);
  camera.position.copy(orbit.target).add(offset);
  resources.focus = { center, distance };
  orbit.update();
}

function resetView() {
  const resources = state.resources;
  if (!resources?.meshes[0].trajectories.size) return;
  const target = new THREE.Box3().setFromObject(resources.meshes[0].mesh).getCenter(new THREE.Vector3());
  camera.position.set(0, 0, 0);
  orbit.target.copy(target);
  orbit.update();
}

async function loadCase(meta) {
  state.frame = 0;
  state.pendingFrame = null;
  setControlsDisabled(true);
  setStatus("Loading example...");
  ui.frameValue.value = "…";
  ui.frameRange.value = "0";
  clearResources();
  const group = new THREE.Group();
  root.add(group);
  try {
    const [cameraCenters, cameraRotations, cameraIntrinsics, atlas, meshes] = await Promise.all([
      fetchTyped(caseURL(meta.id, meta.camera_centers), Float32Array),
      fetchTyped(caseURL(meta.id, meta.camera_rotations), Float32Array),
      fetchTyped(caseURL(meta.id, meta.camera_intrinsics), Float32Array),
      loadImage(caseURL(meta.id, meta.rgb_atlas.path)),
      Promise.all(meta.objects_data.map((objectMeta) => makeMesh(meta.id, objectMeta, group))),
    ]);
    state.resources = {
      meta,
      group,
      cameraCenters,
      cameraRotations,
      cameraIntrinsics,
      atlas,
      meshes,
      sceneChunks: new Map(),
      chunkLoads: new Map(),
    };
    ui.rgbInset.width = meta.rgb_atlas.width;
    ui.rgbInset.height = meta.rgb_atlas.height;
    ui.rgbInset.style.aspectRatio = `${meta.rgb_atlas.width} / ${meta.rgb_atlas.height}`;
    const trajectories = meshes[0].trajectories;
    if (trajectories.size) {
      ui.select.previousElementSibling.textContent = "Trajectory";
      ui.select.replaceChildren(...Array.from(trajectories.keys(), title => new Option(title, title)));
    }
    makePoints(state.resources);
    makeCameraGuide(state.resources);
    await loadSceneChunk(state.resources, 0);
    const capacity = meta.point_capacity;
    state.pointLimit = Math.min(75000, capacity);
    state.pointSize = trajectories.size ? 1.65 : 2.0;
    ui.frameRange.max = String(meta.frame_count - 1);
    setFrame(0);
    resetView();
    setControlsDisabled(false);
  } catch (error) {
    ui.select.disabled = false;
    root.remove(group);
    setStatus("Could not load example. Select another example or reload the page.", true);
    throw error;
  }
}

function loadImage(url) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error(`Could not load ${url}`));
    image.src = url;
  });
}

function bindControls() {
  ui.frameRange.addEventListener("input", () => setFrame(ui.frameRange.value));
  ui.select.addEventListener("change", () => {
    const track = state.resources?.meshes[0];
    if (track?.trajectories.has(ui.select.value)) {
      clearHover();
      track.poses = track.trajectories.get(ui.select.value);
      updateMeshes();
      return;
    }
    const meta = state.current.cases.find((caseMeta) => caseMeta.id === ui.select.value);
    if (meta) loadCase(meta).catch(console.error);
  });
}

// Release the GPU when the user scrolls from the viewer to the comparison clips.
let inView = false;
function animate() {
  requestAnimationFrame(animate);
  if (!inView) return;
  orbit.update();
  if (pickPending) updateHover();
  renderer.render(scene, camera);
}

async function main() {
  initRenderer();
  bindControls();
  animate();
  const response = await fetch(assetURL("manifest.json"), {cache: "no-cache"});
  if (!response.ok) throw new Error("Could not load viewer manifest");
  state.current = await response.json();
  state.current.cases.forEach((meta) => {
    const option = document.createElement("option");
    option.value = meta.id;
    option.textContent = caseLabel(meta);
    ui.select.appendChild(option);
  });
  await loadCase(state.current.cases[0]);
}

let started = false;
let initTimer;
new IntersectionObserver(([entry]) => {
  inView = entry.isIntersecting;
  clearTimeout(initTimer);
  if (!inView && renderer) clearHover();
  if (!inView || started) return;
  // Avoid starting WebGL while scrolling past the viewer.
  initTimer = setTimeout(() => {
    started = true;
    main().catch((error) => {
      console.error(error);
      setStatus("Could not start the 3D viewer. Check WebGL support and reload the page.", true);
    });
  }, 250);
}).observe(document.documentElement);
