import './style.css';
import * as THREE from 'three';
import { StreetViewEngine } from './streetview.js';
import { DollhouseEngine } from './dollhouse.js';
import { MetricRuler } from './measure_and_route.js';
import { FidelityFxCasPass } from './optics_and_walk.js';

const BUILDINGS = {
  cad_2d_house: {
    label: '2D-to-CAD House (Hybrid)',
    meta: '/assets/buildings/cad_2d_house/twin_metadata.json',
    graph: null,
    glbField: 'cad_glb_url',
    dxfField: 'dxf_url',
    pitchRange: [-0.58, 0.65],
    defaultMode: 'xray',
  },
  cad_2d_spatiallm: {
    label: '2D-to-CAD House (SpatialLM AI)',
    meta: '/assets/buildings/cad_2d_house/twin_metadata.json',
    graph: null,
    glbField: 'cad_ai_glb_url',
    dxfField: 'ai_dxf_url',
    pitchRange: [-0.58, 0.65],
    defaultMode: 'xray',
  },
  kmitl_kllc_hall: {
    label: 'KMITL KLLC Library Hall',
    meta: '/assets/buildings/kmitl_kllc_hall/twin_metadata.json',
    graph: null,
    glbField: 'cad_glb_url',
    dxfField: 'dxf_url',
    pitchRange: [-0.58, 0.65],
    defaultMode: 'xray',
  },
  kmitl_eng_facade: {
    label: 'KMITL Engineering Building',
    meta: '/assets/buildings/kmitl_eng_facade/twin_metadata.json',
    graph: null,
    glbField: 'cad_glb_url',
    dxfField: 'dxf_url',
    pitchRange: [-0.58, 0.65],
    defaultMode: 'dollhouse',
  },
  mp3d_residence_full: {
    label: 'Full 3F Residence',
    meta: '/assets/buildings/mp3d_residence_full/twin_metadata.json',
    graph: '/assets/buildings/mp3d_residence_full/streetview/streetview_graph.json',
    pitchRange: [-0.58, 0.65],
    defaultMode: 'walk',
  },
  mp3d_suite: {
    label: 'Luxury Modern Suite',
    meta: '/assets/buildings/mp3d_suite/twin_metadata.json',
    graph: '/assets/buildings/mp3d_suite/streetview/streetview_graph.json',
    pitchRange: [-0.55, 0.62],
    defaultMode: 'walk',
  },
  eth_cab: {
    label: 'ETH CAB 3-Floor',
    meta: '/assets/twin_metadata.json',
    graph: '/assets/streetview/streetview_graph.json',
    pitchRange: [-0.36, 0.44],
    defaultMode: 'walk',
  },
};

const viewport = document.getElementById('viewport');
const loadingOverlay = document.getElementById('loading-overlay');
const loadingStatus = document.getElementById('loading-status');
const loadingBar = document.getElementById('loading-bar');
const buildingSelect = document.getElementById('building-select');
const statusBanner = document.getElementById('status-banner');
const statusText = document.getElementById('status-text');
const minimapCanvas = document.getElementById('minimap-canvas');
const minimapCtx = minimapCanvas.getContext('2d');

THREE.ColorManagement.enabled = true;
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0b0d11);

const camera = new THREE.PerspectiveCamera(54, window.innerWidth / window.innerHeight, 0.1, 220);
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.NoToneMapping;
viewport.appendChild(renderer.domElement);

const casPass = new FidelityFxCasPass(renderer, 0.52);
const streetView = new StreetViewEngine(scene, camera, renderer);
const dollhouse = new DollhouseEngine(scene, camera);
const ruler = new MetricRuler(scene);

const raycaster = new THREE.Raycaster();
const pointerNDC = new THREE.Vector2();
let minimapImages = {};

let activeBuildingId = 'cad_2d_spatiallm';
let activeMode = 'xray'; // 'dollhouse' | 'xray' | 'walk'
let metadata = null;
let activeFloorId = 'floor_1';
let dragging = false;
let downPos = { x: 0, y: 0 };
let lastPtr = { x: 0, y: 0 };

function showStatus(msg) {
  if (!msg) {
    statusBanner.hidden = true;
    return;
  }
  statusText.textContent = msg;
  statusBanner.hidden = false;
}

function updateHud() {
  const bCfg = BUILDINGS[activeBuildingId];
  const st = streetView.stationMap.get(streetView.currentId);
  if (activeMode !== 'walk') {
    if (metadata?.cad_mode) {
      const stInfo = metadata.cad_stats || {};
      const isAi = activeBuildingId === 'cad_2d_spatiallm';
      document.getElementById('hud-floor').textContent = `${bCfg.label} · ${activeMode === 'xray' ? 'X-Ray CAD' : 'Solid CAD'}`;
      document.getElementById('hud-station').textContent = isAi
        ? `SpatialLM1.1-Qwen-0.5B · ${stInfo.ai_walls || 0} walls · ${stInfo.ai_openings || 0} openings · 0.0 cm flatness`
        : `VGGT-1B + Manhattan CAD · ${stInfo.hybrid_triangles || 0} tris · 0.0 cm flatness · Drag to orbit`;
      return;
    }
    const flTxt = dollhouse.sliceFloor === null ? 'All Floors (3D Scan)' : `Floor ${dollhouse.sliceFloor + 1} Cutaway`;
    document.getElementById('hud-floor').textContent = `${bCfg.label} · ${flTxt}`;
    document.getElementById('hud-station').textContent =
      `${activeMode === 'xray' ? 'X-Ray Blueprint' : '3D Dollhouse'} · ${streetView.stations.length} viewpoints · Click any node to enter`;
    return;
  }
  if (!st) return;
  activeFloorId = `floor_${st.floor + 1}`;
  const zone = st.zone ? ` · ${st.zone}` : '';
  document.getElementById('hud-floor').textContent = `${bCfg.label} · ${st.floor_label}${zone}`;
  document.getElementById('hud-station').textContent = `4K Real-Photo · Point ${st.id + 1} / ${streetView.stations.length}`;
  document.getElementById('minimap-label').textContent = `${st.floor_label} plan`;
  syncFloorButtons();
}

function syncFloorButtons() {
  document.querySelectorAll('#floor-buttons .floor-btn').forEach((b) => {
    if (activeMode !== 'walk') {
      const target = dollhouse.sliceFloor === null ? 'all' : `floor_${dollhouse.sliceFloor + 1}`;
      b.classList.toggle('active', b.dataset.floor === target);
    } else {
      b.classList.toggle('active', b.dataset.floor === activeFloorId);
    }
  });
}

function setMode(mode) {
  activeMode = mode;
  const isWalk = mode === 'walk';
  streetView.group.visible = isWalk;
  dollhouse.group.visible = !isWalk;
  if (!isWalk) {
    dollhouse.setStyle(mode === 'xray' ? 'xray' : 'scan');
    ruler.setActive(false);
    document.getElementById('btn-measure').classList.remove('measure-on');
  }
  document.querySelectorAll('.mode-btn[data-mode]').forEach((b) => {
    b.classList.toggle('active', b.dataset.mode === mode);
  });
  const allBtn = document.querySelector('#floor-buttons .floor-btn[data-floor="all"]');
  if (allBtn) allBtn.style.display = isWalk ? 'none' : '';
  updateHud();
  syncFloorButtons();
}

function enterStationFromDollhouse(stationId) {
  const st = streetView.stationMap.get(stationId);
  if (!st) return;
  dollhouse.startDiveTo(st.pos, async () => {
    setMode('walk');
    await streetView.jumpToStation(st.id, false);
  });
}

function selectFloor(floorIdx) {
  if (!metadata) return;
  if (activeMode !== 'walk') {
    dollhouse.setFloorSlice(floorIdx);
    updateHud();
    syncFloorButtons();
    return;
  }
  if (floorIdx === null) return;
  const fl = metadata.floors[floorIdx];
  if (!fl) return;
  const st =
    fl.default_view?.station_id !== undefined
      ? streetView.stationMap.get(fl.default_view.station_id)
      : streetView.nearestStation(fl.default_view?.position || [0, fl.camera_y, 0], floorIdx);
  if (st) streetView.jumpToStation(st.id, false);
}

function closePopovers(exceptId = null) {
  for (const [popId, btnId] of [
    ['map-popover', 'btn-map-toggle'],
    ['rooms-popover', 'btn-rooms-toggle'],
  ]) {
    if (popId === exceptId) continue;
    document.getElementById(popId).hidden = true;
    document.getElementById(btnId).setAttribute('aria-expanded', 'false');
  }
}

function togglePopover(popId, btnId) {
  const pop = document.getElementById(popId);
  const willOpen = pop.hidden;
  closePopovers(willOpen ? popId : null);
  pop.hidden = !willOpen;
  document.getElementById(btnId).setAttribute('aria-expanded', String(willOpen));
}

function startRouteTo(goalStationId, label) {
  const startId = streetView.currentId ?? 0;
  const path = streetView.computeRoute(startId, goalStationId);
  if (path.length < 2) {
    showStatus(`Already at ${label}`);
    return;
  }
  let distM = 0;
  for (let i = 0; i < path.length - 1; i++) {
    const a = streetView.stationMap.get(path[i]).pos;
    const b = streetView.stationMap.get(path[i + 1]).pos;
    distM += Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
  }
  const etaS = Math.max(3, Math.round(distM / 1.15));
  dollhouse.setRoutePath(path, streetView.stationMap);
  showStatus(`Route → ${label} · ${distM.toFixed(1)} m (~${etaS}s · ${path.length - 1} steps)`);
  closePopovers();
}

function clearRouteAndRuler() {
  streetView.routeIds = [];
  streetView.routeStep = 0;
  streetView.rebuildHotspots();
  dollhouse.setRoutePath([], streetView.stationMap);
  ruler.clear();
  showStatus(null);
}

function renderRoomsList() {
  const wrap = document.getElementById('rooms-list');
  wrap.innerHTML = '';
  const rooms = metadata?.rooms || [];
  if (!rooms.length) {
    wrap.innerHTML = '<div class="room-sub">Use Floor Plan or 3F/2F/1F elevator to jump floors.</div>';
    return;
  }
  for (const r of rooms) {
    const row = document.createElement('div');
    row.className = 'room-row';
    row.innerHTML = `
      <div class="room-meta">
        <span class="room-name">${r.name}</span>
        <span class="room-sub">${r.floor_label} · ${r.count} pts</span>
      </div>
      <div class="room-btns">
        <button type="button" class="mini-btn go">Go</button>
        <button type="button" class="mini-btn route">Route</button>
      </div>
    `;
    row.querySelector('.go').addEventListener('click', () => {
      closePopovers();
      if (activeMode !== 'walk') {
        enterStationFromDollhouse(r.station_id);
      } else {
        streetView.jumpToStation(r.station_id, false);
      }
    });
    row.querySelector('.route').addEventListener('click', () => startRouteTo(r.station_id, r.name));
    wrap.appendChild(row);
  }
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

  // Draw active A* route path on current floor
  if (streetView.routeIds.length >= 2) {
    minimapCtx.beginPath();
    let started = false;
    for (const id of streetView.routeIds) {
      const s = streetView.stationMap.get(id);
      if (!s || s.floor !== flIdx) {
        started = false;
        continue;
      }
      const rx = toX(s.pos[0]), ry = toY(s.pos[2]);
      if (!started) { minimapCtx.moveTo(rx, ry); started = true; } else { minimapCtx.lineTo(rx, ry); }
    }
    minimapCtx.strokeStyle = '#d93829';
    minimapCtx.lineWidth = 2.6;
    minimapCtx.stroke();
  }

  for (const s of streetView.stations) {
    if (s.floor !== flIdx) continue;
    minimapCtx.beginPath();
    minimapCtx.arc(toX(s.pos[0]), toY(s.pos[2]), 2.6, 0, Math.PI * 2);
    minimapCtx.fillStyle = s.id === streetView.currentId ? '#d93829' : 'rgba(245,245,243,0.48)';
    minimapCtx.fill();
  }

  if (activeMode === 'walk') {
    const px = toX(camera.position.x);
    const py = toY(camera.position.z);
    const dir = new THREE.Vector3();
    camera.getWorldDirection(dir);
    minimapCtx.save();
    minimapCtx.translate(px, py);
    minimapCtx.rotate(Math.atan2(dir.z, dir.x));
    minimapCtx.beginPath();
    minimapCtx.moveTo(0, 0);
    minimapCtx.arc(0, 0, 18, -0.45, 0.45);
    minimapCtx.closePath();
    minimapCtx.fillStyle = 'rgba(217, 56, 41, 0.36)';
    minimapCtx.fill();
    minimapCtx.beginPath();
    minimapCtx.arc(0, 0, 4.2, 0, Math.PI * 2);
    minimapCtx.fillStyle = '#d93829';
    minimapCtx.fill();
    minimapCtx.lineWidth = 1.5;
    minimapCtx.strokeStyle = '#f5f5f3';
    minimapCtx.stroke();
    minimapCtx.restore();
  }
}

ruler.onChange = (res) => {
  if (!res) return;
  if (res.pending) showStatus('Measure: click second point to measure distance');
  else showStatus(`Measured distance: ${res.meters.toFixed(2)} m (${res.cm} cm)`);
};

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
    if (activeMode !== 'walk') {
      dollhouse.orbit(dx, dy);
    } else {
      const [pMin, pMax] = BUILDINGS[activeBuildingId].pitchRange;
      streetView.yaw += dx * 0.0042;
      streetView.pitch = THREE.MathUtils.clamp(streetView.pitch + dy * 0.0036, pMin, pMax);
    }
    return;
  }

  const rect = renderer.domElement.getBoundingClientRect();
  pointerNDC.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
  pointerNDC.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
  raycaster.setFromCamera(pointerNDC, camera);

  if (activeMode !== 'walk') {
    const hit = dollhouse.pickStation(raycaster);
    renderer.domElement.style.cursor = hit !== null ? 'pointer' : 'grab';
    return;
  }
  if (ruler.active) {
    renderer.domElement.style.cursor = 'crosshair';
    return;
  }
  const hitNb = streetView.pickHotspot(raycaster);
  streetView.setHover(hitNb);
  renderer.domElement.style.cursor = hitNb !== null ? 'pointer' : 'grab';
});

renderer.domElement.addEventListener('pointerup', (e) => {
  dragging = false;
  renderer.domElement.style.cursor = ruler.active ? 'crosshair' : 'grab';
  if (Math.hypot(e.clientX - downPos.x, e.clientY - downPos.y) > 6) return;

  const rect = renderer.domElement.getBoundingClientRect();
  pointerNDC.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
  pointerNDC.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
  raycaster.setFromCamera(pointerNDC, camera);

  if (activeMode !== 'walk') {
    const hitSt = dollhouse.pickStation(raycaster);
    if (hitSt !== null) enterStationFromDollhouse(hitSt);
    return;
  }
  if (ruler.active) {
    ruler.addClick(raycaster, streetView.stationMap.get(streetView.currentId));
    return;
  }
  const hitNb = streetView.pickHotspot(raycaster);
  if (hitNb !== null) streetView.jumpToStation(hitNb, true);
});

renderer.domElement.addEventListener('wheel', (e) => {
  e.preventDefault();
  if (activeMode !== 'walk') {
    dollhouse.zoom(e.deltaY);
  } else {
    streetView.fov = THREE.MathUtils.clamp(streetView.fov + e.deltaY * 0.03, 42, 68);
  }
}, { passive: false });

window.addEventListener('keydown', (e) => {
  const k = e.key.toLowerCase();
  if ((k === 'w' || k === 'arrowup') && activeMode === 'walk') {
    const fwd = streetView.getBestForwardNeighbor();
    if (fwd !== null) streetView.jumpToStation(fwd, true);
  }
  if (k === 'm') togglePopover('map-popover', 'btn-map-toggle');
  if (k === 'n') togglePopover('rooms-popover', 'btn-rooms-toggle');
  if (k === 'r' && activeMode === 'walk') document.getElementById('btn-measure').click();
  if (k === 'escape') closePopovers();
  if (k >= '1' && k <= '3') selectFloor(Number(k) - 1);
});

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
  casPass.resize(window.innerWidth, window.innerHeight);
});

document.getElementById('btn-map-toggle').addEventListener('click', () => togglePopover('map-popover', 'btn-map-toggle'));
document.getElementById('btn-rooms-toggle').addEventListener('click', () => togglePopover('rooms-popover', 'btn-rooms-toggle'));
document.getElementById('btn-clear-status').addEventListener('click', clearRouteAndRuler);
buildingSelect.addEventListener('change', () => loadBuilding(buildingSelect.value));

document.querySelectorAll('.mode-btn[data-mode]').forEach((b) => {
  b.addEventListener('click', () => setMode(b.dataset.mode));
});

document.getElementById('btn-measure').addEventListener('click', (ev) => {
  if (activeMode !== 'walk') setMode('walk');
  const next = !ruler.active;
  ruler.setActive(next);
  ev.currentTarget.classList.toggle('measure-on', next);
  showStatus(next ? 'Measure: click two points in the 4K view' : null);
});

minimapCanvas.addEventListener('click', (ev) => {
  if (!metadata?.minimap) return;
  const rect = minimapCanvas.getBoundingClientRect();
  const mm = metadata.minimap;
  const tx = mm.x_min + ((ev.clientX - rect.left) / rect.width) * (mm.x_max - mm.x_min);
  const tz = mm.z_min + ((ev.clientY - rect.top) / rect.height) * (mm.z_max - mm.z_min);
  const flIdx = Math.max(0, metadata.floors.findIndex((f) => f.id === activeFloorId));
  const fl = metadata.floors[flIdx];
  const st = streetView.nearestStation([tx, fl.camera_y, tz], flIdx);
  if (st) {
    if (activeMode !== 'walk') enterStationFromDollhouse(st.id);
    else streetView.jumpToStation(st.id, true);
  }
});

async function loadBuilding(id) {
  const cfg = BUILDINGS[id] || BUILDINGS.cad_2d_house;
  activeBuildingId = id;
  buildingSelect.value = id;
  clearRouteAndRuler();
  closePopovers();
  loadingOverlay.classList.remove('fade-out');
  loadingStatus.textContent = `Loading ${cfg.label}…`;
  loadingBar.style.width = '25%';

  try {
    const bust = `?t=${Date.now()}`;
    const metaResp = await fetch(`${cfg.meta}${bust}`, { cache: 'no-store' });
    const ct = metaResp.headers.get('content-type') || '';
    if (!metaResp.ok || !ct.includes('json')) {
      throw new Error(`Could not load ${cfg.label} (HTTP ${metaResp.status})`);
    }
    metadata = await metaResp.json();
    let count = 0;
    if (cfg.graph) {
      count = await streetView.loadGraph(`${cfg.graph}${bust}`);
      if (count === 0) throw new Error(`Empty station graph for ${cfg.label}`);
    } else {
      streetView.stations = [];
      streetView.stationMap.clear();
    }
    loadingBar.style.width = '55%';

    // Toggle contextual CAD-only vs Walkthrough controls
    const isCadOnly = Boolean(metadata.cad_mode);
    const dxfBtn = document.getElementById('btn-dxf-download');
    const dxfUrl = cfg.dxfField ? metadata[cfg.dxfField] : metadata.dxf_url;
    if (dxfUrl) {
      dxfBtn.href = dxfUrl;
      dxfBtn.hidden = false;
    } else {
      dxfBtn.hidden = true;
    }
    document.getElementById('btn-rooms-toggle').style.display = isCadOnly ? 'none' : '';
    document.querySelector('.mode-btn[data-mode="walk"]').style.display = isCadOnly ? 'none' : '';
    document.getElementById('btn-measure').style.display = isCadOnly ? 'none' : '';
    document.querySelector('.dock-sep').style.display = isCadOnly ? 'none' : '';

    // Build vertical floor elevator (All + 1F..3F)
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
    if (metadata.floors.length > 1) {
      const allBtn = document.createElement('button');
      allBtn.type = 'button';
      allBtn.className = 'floor-btn';
      allBtn.dataset.floor = 'all';
      allBtn.textContent = 'All';
      allBtn.addEventListener('click', () => selectFloor(null));
      flWrap.appendChild(allBtn);
    }

    minimapImages = {};
    Object.entries(metadata.minimap?.images || {}).forEach(([k, u]) => {
      const im = new Image();
      im.src = u;
      minimapImages[k] = im;
    });

    renderRoomsList();
    const glbUrl = cfg.glbField ? `${metadata[cfg.glbField]}${bust}` : null;
    await dollhouse.load(metadata, streetView.stations, glbUrl);
    loadingBar.style.width = '82%';

    streetView.onStationChange = updateHud;
    if (!isCadOnly && streetView.stations.length > 0) {
      const startFlIdx = (id === 'eth_cab' || id === 'mp3d_residence_full') ? 1 : 0;
      const fl = metadata.floors[startFlIdx] || metadata.floors[0];
      const startSt =
        fl.default_view?.station_id !== undefined
          ? streetView.stationMap.get(fl.default_view.station_id)
          : streetView.nearestStation(fl.default_view.position, startFlIdx) || streetView.stations[0];
      await streetView.jumpToStation(startSt.id, false);
    }
    setMode(cfg.defaultMode || 'walk');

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
  if (activeMode !== 'walk') {
    dollhouse.update(dt);
    renderer.render(scene, camera);
  } else {
    streetView.update(dt, elapsed);
    casPass.render(scene, camera);
  }
  drawMinimap();
}

loadBuilding('cad_2d_spatiallm');
animate();
