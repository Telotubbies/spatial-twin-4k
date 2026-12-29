import './style.css';
import * as THREE from 'three';
import { StreetViewEngine } from './streetview.js';
import { FidelityFxCasPass } from './optics_and_walk.js';

const BUILDINGS = {
  mp3d_residence: {
    label: 'Modern 3F Residence',
    meta: '/assets/buildings/mp3d_residence/twin_metadata.json',
    graph: '/assets/buildings/mp3d_residence/streetview/streetview_graph.json',
    pitchRange: [-0.55, 0.62],
  },
  mp3d_suite: {
    label: 'Luxury Modern Suite',
    meta: '/assets/buildings/mp3d_suite/twin_metadata.json',
    graph: '/assets/buildings/mp3d_suite/streetview/streetview_graph.json',
    pitchRange: [-0.55, 0.62],
  },
  eth_cab: {
    label: 'ETH CAB 3-Floor',
    meta: '/assets/twin_metadata.json',
    graph: '/assets/streetview/streetview_graph.json',
    pitchRange: [-0.36, 0.44],
  },
};

const viewport = document.getElementById('viewport');
const loadingOverlay = document.getElementById('loading-overlay');
const loadingStatus = document.getElementById('loading-status');
const loadingBar = document.getElementById('loading-bar');
const buildingSelect = document.getElementById('building-select');
const minimapCanvas = document.getElementById('minimap-canvas');
const minimapCtx = minimapCanvas.getContext('2d');

THREE.ColorManagement.enabled = true;
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x101113);

const camera = new THREE.PerspectiveCamera(54, window.innerWidth / window.innerHeight, 0.1, 200);
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.NoToneMapping;
viewport.appendChild(renderer.domElement);

const casPass = new FidelityFxCasPass(renderer, 0.55);
const streetView = new StreetViewEngine(scene, camera, renderer);
streetView.group.visible = true;

const raycaster = new THREE.Raycaster();
const pointerNDC = new THREE.Vector2();
let minimapImages = {};

let activeBuildingId = 'mp3d_residence';
let metadata = null;
let activeFloorId = 'floor_1';
let dragging = false;
let downPos = { x: 0, y: 0 };
let lastPtr = { x: 0, y: 0 };

function updateHud() {
  const st = streetView.stationMap.get(streetView.currentId);
  if (!st) return;
  activeFloorId = `floor_${st.floor + 1}`;
  const bCfg = BUILDINGS[activeBuildingId];
  document.getElementById('hud-floor').textContent = `${bCfg.label} · ${st.floor_label}`;
  document.getElementById('hud-station').textContent = `4K Real-Photo · Point ${st.id + 1} / ${streetView.stations.length}`;
  document.getElementById('minimap-label').textContent = `${st.floor_label} plan`;
  document.querySelectorAll('#floor-buttons .floor-btn').forEach((b) => {
    b.classList.toggle('active', b.dataset.floor === activeFloorId);
  });
}

function selectFloor(floorIdx) {
  if (!metadata) return;
  const fl = metadata.floors[floorIdx];
  if (!fl) return;
  const pos = fl.default_view?.position || [0, fl.camera_y, 0];
  const st = streetView.nearestStation(pos, floorIdx);
  if (st) streetView.jumpToStation(st.id, false);
}

function toggleFloorPlan() {
  const pop = document.getElementById('map-popover');
  const btn = document.getElementById('btn-map-toggle');
  const willOpen = pop.hidden;
  pop.hidden = !willOpen;
  btn.setAttribute('aria-expanded', String(willOpen));
}

function drawMinimap() {
  if (document.getElementById('map-popover').hidden || !metadata?.minimap) return;
  const w = minimapCanvas.width;
  const h = minimapCanvas.height;
  minimapCtx.clearRect(0, 0, w, h);
  minimapCtx.fillStyle = '#0d0e11';
  minimapCtx.fillRect(0, 0, w, h);

  const img = minimapImages[activeFloorId] || minimapImages.all;
  if (img && img.complete && img.naturalWidth > 0) minimapCtx.drawImage(img, 0, 0, w, h);

  const mm = metadata.minimap;
  const toX = (x) => THREE.MathUtils.clamp((x - mm.x_min) / (mm.x_max - mm.x_min), 0.04, 0.96) * w;
  const toY = (z) => THREE.MathUtils.clamp((z - mm.z_min) / (mm.z_max - mm.z_min), 0.04, 0.96) * h;

  const flIdx = Math.max(0, metadata.floors.findIndex((f) => f.id === activeFloorId));
  for (const s of streetView.stations) {
    if (s.floor !== flIdx) continue;
    minimapCtx.beginPath();
    minimapCtx.arc(toX(s.pos[0]), toY(s.pos[2]), 2.8, 0, Math.PI * 2);
    minimapCtx.fillStyle = s.id === streetView.currentId ? '#d93829' : 'rgba(245,245,243,0.48)';
    minimapCtx.fill();
  }

  const px = toX(camera.position.x);
  const py = toY(camera.position.z);
  const dir = new THREE.Vector3();
  camera.getWorldDirection(dir);
  minimapCtx.save();
  minimapCtx.translate(px, py);
  minimapCtx.rotate(Math.atan2(dir.z, dir.x));
  minimapCtx.beginPath();
  minimapCtx.moveTo(0, 0);
  minimapCtx.arc(0, 0, 20, -0.45, 0.45);
  minimapCtx.closePath();
  minimapCtx.fillStyle = 'rgba(217, 56, 41, 0.34)';
  minimapCtx.fill();
  minimapCtx.beginPath();
  minimapCtx.arc(0, 0, 4.5, 0, Math.PI * 2);
  minimapCtx.fillStyle = '#d93829';
  minimapCtx.fill();
  minimapCtx.lineWidth = 1.6;
  minimapCtx.strokeStyle = '#f5f5f3';
  minimapCtx.stroke();
  minimapCtx.restore();
}

renderer.domElement.addEventListener('pointerdown', (e) => {
  dragging = true;
  downPos = { x: e.clientX, y: e.clientY };
  lastPtr = { x: e.clientX, y: e.clientY };
  renderer.domElement.style.cursor = 'grabbing';
});

renderer.domElement.addEventListener('pointermove', (e) => {
  if (dragging) {
    const dx = e.clientX - lastPtr.x;
    const dy = e.clientY - lastPtr.y;
    lastPtr = { x: e.clientX, y: e.clientY };
    const [pMin, pMax] = BUILDINGS[activeBuildingId].pitchRange;
    streetView.yaw += dx * 0.0042;
    streetView.pitch = THREE.MathUtils.clamp(streetView.pitch + dy * 0.0036, pMin, pMax);
    return;
  }
  const rect = renderer.domElement.getBoundingClientRect();
  pointerNDC.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
  pointerNDC.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
  raycaster.setFromCamera(pointerNDC, camera);
  const hitNb = streetView.pickHotspot(raycaster);
  streetView.setHover(hitNb);
  renderer.domElement.style.cursor = hitNb !== null ? 'pointer' : 'grab';
});

renderer.domElement.addEventListener('pointerup', (e) => {
  dragging = false;
  renderer.domElement.style.cursor = 'grab';
  if (Math.hypot(e.clientX - downPos.x, e.clientY - downPos.y) > 6) return;
  const rect = renderer.domElement.getBoundingClientRect();
  pointerNDC.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
  pointerNDC.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
  raycaster.setFromCamera(pointerNDC, camera);
  const hitNb = streetView.pickHotspot(raycaster);
  if (hitNb !== null) streetView.jumpToStation(hitNb, true);
});

renderer.domElement.addEventListener('wheel', (e) => {
  e.preventDefault();
  streetView.fov = THREE.MathUtils.clamp(streetView.fov + e.deltaY * 0.03, 42, 68);
}, { passive: false });

window.addEventListener('keydown', (e) => {
  const k = e.key.toLowerCase();
  if (k === 'w' || k === 'arrowup') {
    const fwd = streetView.getBestForwardNeighbor();
    if (fwd !== null) streetView.jumpToStation(fwd, true);
  }
  if (k === 'm') toggleFloorPlan();
  if (k === 'escape') {
    document.getElementById('map-popover').hidden = true;
    document.getElementById('btn-map-toggle').setAttribute('aria-expanded', 'false');
  }
  if (k >= '1' && k <= '3') selectFloor(Number(k) - 1);
});

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
  casPass.resize(window.innerWidth, window.innerHeight);
});

document.getElementById('btn-map-toggle').addEventListener('click', toggleFloorPlan);
buildingSelect.addEventListener('change', () => loadBuilding(buildingSelect.value));

minimapCanvas.addEventListener('click', (ev) => {
  if (!metadata?.minimap) return;
  const rect = minimapCanvas.getBoundingClientRect();
  const mm = metadata.minimap;
  const tx = mm.x_min + ((ev.clientX - rect.left) / rect.width) * (mm.x_max - mm.x_min);
  const tz = mm.z_min + ((ev.clientY - rect.top) / rect.height) * (mm.z_max - mm.z_min);
  const flIdx = Math.max(0, metadata.floors.findIndex((f) => f.id === activeFloorId));
  const fl = metadata.floors[flIdx];
  const st = streetView.nearestStation([tx, fl.camera_y, tz], flIdx);
  if (st) streetView.jumpToStation(st.id, true);
});

async function loadBuilding(id) {
  const cfg = BUILDINGS[id] || BUILDINGS.mp3d_residence;
  activeBuildingId = id;
  buildingSelect.value = id;
  loadingOverlay.classList.remove('fade-out');
  loadingStatus.textContent = `Loading ${cfg.label}…`;
  loadingBar.style.width = '30%';

  try {
    const bust = `?t=${Date.now()}`;
    const [metaResp, count] = await Promise.all([
      fetch(`${cfg.meta}${bust}`, { cache: 'no-store' }),
      streetView.loadGraph(`${cfg.graph}${bust}`),
    ]);
    const ct = metaResp.headers.get('content-type') || '';
    if (!metaResp.ok || !ct.includes('json') || count === 0) {
      throw new Error(`Could not load ${cfg.label} (HTTP ${metaResp.status})`);
    }
    metadata = await metaResp.json();

    const flWrap = document.getElementById('floor-buttons');
    flWrap.innerHTML = '';
    const elev = document.querySelector('.floor-elevator');
    elev.style.display = metadata.floors.length > 1 ? '' : 'none';
    metadata.floors.forEach((f, i) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'floor-btn';
      b.dataset.floor = f.id;
      b.textContent = `${i + 1}F`;
      b.addEventListener('click', () => selectFloor(i));
      flWrap.appendChild(b);
    });

    minimapImages = {};
    Object.entries(metadata.minimap?.images || {}).forEach(([k, u]) => {
      const im = new Image();
      im.src = u;
      minimapImages[k] = im;
    });

    streetView.onStationChange = updateHud;
    loadingBar.style.width = '75%';
    const startFlIdx = id === 'eth_cab' ? 1 : 0;
    const fl = metadata.floors[startFlIdx] || metadata.floors[0];
    const startSt = streetView.nearestStation(fl.default_view.position, startFlIdx) || streetView.stations[0];
    await streetView.jumpToStation(startSt.id, false);

    loadingBar.style.width = '100%';
    setTimeout(() => loadingOverlay.classList.add('fade-out'), 120);
  } catch (err) {
    console.error(err);
    loadingStatus.textContent = `Load error: ${err.message}`;
  }
}

const clock = new THREE.Clock();
let elapsed = 0;

function animate() {
  requestAnimationFrame(animate);
  const dt = Math.min(clock.getDelta(), 0.08);
  elapsed += dt;
  streetView.update(dt, elapsed);
  drawMinimap();
  casPass.render(scene, camera);
}

loadBuilding('mp3d_residence');
animate();
