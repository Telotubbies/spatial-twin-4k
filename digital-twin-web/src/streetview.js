import * as THREE from 'three';

/**
 * Google Street View / Matterport 360° Real-Photo Engine
 * - Renders crisp 2048x1024 real photographic panoramas at exact metric (x, y, z) stations
 * - Places interactive Street View floor rings + vertical staircase markers in real 3D coordinates
 * - Smooth zoom-in + opacity crossfade glide between stations (click floor ring, minimap, or press W/Up)
 * - Runs A* routing directly on the 3-floor Street View station graph & highlights the next blue step!
 */
export class StreetViewEngine {
  constructor(scene, camera, renderer) {
    this.scene = scene;
    this.camera = camera;
    this.renderer = renderer;
    this.group = new THREE.Group();
    this.group.visible = false;
    scene.add(this.group);

    this.stations = [];
    this.stationMap = new Map();
    this.currentId = 0;
    this.routeIds = [];
    this.routeStep = 0;

    // Smooth dual-sphere crossfade for Google Street View zoom-glide transitions (96x48 smooth mesh)
    const geoA = new THREE.SphereGeometry(48, 96, 48);
    const geoB = new THREE.SphereGeometry(46, 96, 48);
    this.matA = new THREE.MeshBasicMaterial({ side: THREE.BackSide, transparent: true, opacity: 1.0, depthWrite: false });
    this.matB = new THREE.MeshBasicMaterial({ side: THREE.BackSide, transparent: true, opacity: 0.0, depthWrite: false });
    this.sphereA = new THREE.Mesh(geoA, this.matA);
    this.sphereB = new THREE.Mesh(geoB, this.matB);
    this.sphereA.renderOrder = -2;
    this.sphereB.renderOrder = -1;
    this.group.add(this.sphereA, this.sphereB);

    this.hotspotGroup = new THREE.Group();
    this.group.add(this.hotspotGroup);
    this.hotspots = []; // { mesh, ringMat, neighborId, stair, isRouteNext, worldPos }

    this.texLoader = new THREE.TextureLoader();
    this.texCache = new Map();

    // Camera look state (Google Street View drag-to-look)
    this.yaw = 0;
    this.pitch = 0;
    this.fov = 54; // Rectilinear architectural FOV (minimizes wide-angle wall bend!)
    this.transition = null; // { t, dur, fromPos, toPos, targetId, nextTex }
    this.onStationChange = null;
    this.hoveredHotspot = null;
  }

  async loadGraph(url = '/assets/streetview/streetview_graph.json') {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`Street View graph HTTP ${r.status}`);
    const data = await r.json();
    this.stations = data.stations || [];
    this.stationMap.clear();
    for (const s of this.stations) this.stationMap.set(s.id, s);
    return this.stations.length;
  }

  loadTexture(url) {
    if (this.texCache.has(url)) return Promise.resolve(this.texCache.get(url));
    return new Promise((resolve, reject) => {
      this.texLoader.load(
        url,
        (tex) => {
          tex.colorSpace = THREE.SRGBColorSpace;
          tex.wrapS = THREE.RepeatWrapping;
          tex.wrapT = THREE.ClampToEdgeWrapping;
          tex.generateMipmaps = false;
          tex.minFilter = THREE.LinearFilter;
          tex.magFilter = THREE.LinearFilter;
          tex.anisotropy = Math.min(16, this.renderer.capabilities.getMaxAnisotropy());
          if (this.texCache.size > 16) {
            const firstKey = this.texCache.keys().next().value;
            this.texCache.get(firstKey)?.dispose();
            this.texCache.delete(firstKey);
          }
          this.texCache.set(url, tex);
          resolve(tex);
        },
        undefined,
        reject
      );
    });
  }

  preloadNeighbors(station) {
    if (!station) return;
    for (const nb of station.neighbors.slice(0, 4)) {
      const s = this.stationMap.get(nb.id);
      if (s) {
        if (s.preview_url) this.loadTexture(s.preview_url).catch(() => {});
        this.loadTexture(s.pano_url).catch(() => {});
      }
    }
  }

  nearestStation(pos3, preferFloor = null) {
    let best = this.stations[0];
    let bestD = Infinity;
    for (const s of this.stations) {
      if (preferFloor !== null && s.floor !== preferFloor) continue;
      const d = Math.hypot(s.pos[0] - pos3[0], s.pos[1] - pos3[1], s.pos[2] - pos3[2]);
      if (d < bestD) { bestD = d; best = s; }
    }
    return best;
  }

  computeRoute(startId, goalId) {
    if (!this.stationMap.has(startId) || !this.stationMap.has(goalId)) return [];
    const dist = new Map([[startId, 0]]);
    const prev = new Map();
    const open = new Set([startId]);
    const stPos = (id) => this.stationMap.get(id).pos;
    const h = (a, b) => {
      const pa = stPos(a), pb = stPos(b);
      return Math.hypot(pa[0] - pb[0], pa[1] - pb[1], pa[2] - pb[2]);
    };

    while (open.size > 0) {
      let cur = -1, bestF = Infinity;
      for (const id of open) {
        const f = (dist.get(id) ?? Infinity) + h(id, goalId);
        if (f < bestF) { bestF = f; cur = id; }
      }
      if (cur === goalId) break;
      open.delete(cur);
      const curSt = this.stationMap.get(cur);
      for (const nb of curSt.neighbors) {
        const alt = (dist.get(cur) ?? Infinity) + nb.dist + (nb.stair ? 1.5 : 0);
        if (alt < (dist.get(nb.id) ?? Infinity)) {
          dist.set(nb.id, alt);
          prev.set(nb.id, cur);
          open.add(nb.id);
        }
      }
    }

    const path = [];
    let c = goalId;
    while (c !== undefined) {
      path.unshift(c);
      if (c === startId) break;
      c = prev.get(c);
    }
    this.routeIds = path[0] === startId ? path : [startId];
    this.routeStep = 0;
    this.rebuildHotspots();
    return this.routeIds;
  }

  async jumpToStation(stationId, animate = true, lookYawDeg = null) {
    const st = this.stationMap.get(stationId);
    if (!st) return;

    // Progressive 2-stage loader: show instant 1K preview if available, then seamlessly swap in 4K!
    const fastUrl = st.preview_url && !this.texCache.has(st.pano_url) ? st.preview_url : st.pano_url;
    const tex = await this.loadTexture(fastUrl);

    const upgradeTo4K = () => {
      if (fastUrl === st.pano_url) return;
      const targetId = st.id;
      this.loadTexture(st.pano_url)
        .then((hiTex) => {
          if (this.currentId === targetId && !this.transition) {
            this.matA.map = hiTex;
            this.matA.needsUpdate = true;
          }
        })
        .catch(() => {});
    };

    if (!animate || !this.matA.map) {
      this.currentId = st.id;
      this.matA.map = tex;
      this.matA.opacity = 1.0;
      this.matA.needsUpdate = true;
      this.matB.opacity = 0.0;
      this.sphereA.position.set(...st.pos);
      this.sphereB.position.set(...st.pos);
      this.camera.position.set(...st.pos);
      if (lookYawDeg !== null) {
        this.yaw = THREE.MathUtils.degToRad(lookYawDeg);
      } else if (st.init_yaw_deg !== undefined) {
        this.yaw = THREE.MathUtils.degToRad(st.init_yaw_deg);
      }
      this.pitch = -0.04;
      this.transition = null;
      this.syncRouteStep();
      this.rebuildHotspots();
      this.preloadNeighbors(st);
      this.onStationChange?.(st);
      upgradeTo4K();
      return;
    }

    // Smooth Google Street View zoom-glide crossfade!
    const prevSt = this.stationMap.get(this.currentId) || st;
    upgradeTo4K();
    this.matB.map = tex;
    this.matB.opacity = 0.0;
    this.matB.needsUpdate = true;
    this.sphereB.position.set(...st.pos);

    const dx = st.pos[0] - prevSt.pos[0];
    const dz = st.pos[2] - prevSt.pos[2];
    const targetYaw = lookYawDeg !== null ? THREE.MathUtils.degToRad(lookYawDeg) : (Math.hypot(dx, dz) > 0.25 ? Math.atan2(dx, dz) : this.yaw);

    this.transition = {
      t: 0,
      dur: 0.42,
      fromPos: new THREE.Vector3(...prevSt.pos),
      toPos: new THREE.Vector3(...st.pos),
      fromFov: this.fov,
      fromYaw: this.yaw,
      toYaw: targetYaw,
      targetId: st.id,
      nextTex: tex,
    };
  }

  syncRouteStep() {
    const idx = this.routeIds.indexOf(this.currentId);
    if (idx >= 0) this.routeStep = idx;
  }

  getNextRouteNeighborId() {
    if (this.routeIds.length < 2) return null;
    const idx = this.routeIds.indexOf(this.currentId);
    if (idx >= 0 && idx + 1 < this.routeIds.length) return this.routeIds[idx + 1];
    return null;
  }

  rebuildHotspots() {
    this.hotspotGroup.clear();
    this.hotspots = [];
    const cur = this.stationMap.get(this.currentId);
    if (!cur) return;

    const nextRouteId = this.getNextRouteNeighborId();
    const floorY = cur.pos[1] - 1.52;

    // Keep only the cleanest walkable floor neighbors (max 3 floor + stair) so rings never clutter or float over voids
    const sortedNbs = [...cur.neighbors].sort((a, b) => {
      if (a.id === nextRouteId) return -1;
      if (b.id === nextRouteId) return 1;
      return a.dist - b.dist;
    });
    let floorRingsAdded = 0;

    for (const nb of sortedNbs) {
      const target = this.stationMap.get(nb.id);
      if (!target) continue;
      const isNext = nb.id === nextRouteId;
      const isStair = nb.stair;
      if (!isStair && !isNext && (nb.dist > 3.55 || floorRingsAdded >= 3)) continue;
      if (!isStair) floorRingsAdded++;

      // Place sleek Matterport/Google-style floor marker cleanly on the walkable corridor ground
      const dir = new THREE.Vector3(target.pos[0] - cur.pos[0], 0, target.pos[2] - cur.pos[2]);
      const distXZ = Math.max(dir.length(), 0.01);
      dir.divideScalar(distXZ);
      const placeDist = Math.min(Math.max(distXZ * 0.82, 1.95), 3.25);
      const hx = cur.pos[0] + dir.x * placeDist;
      const hz = cur.pos[2] + dir.z * placeDist;
      const hy = isStair ? cur.pos[1] + (target.floor > cur.floor ? -0.15 : -1.05) : floorY;

      const holder = new THREE.Group();
      holder.position.set(hx, hy, hz);

      const color = isNext ? 0x38bdf8 : isStair ? 0x22d38a : 0xe2e8f0;
      const outerGeo = new THREE.RingGeometry(0.15, 0.20, 36);
      outerGeo.rotateX(-Math.PI / 2);
      const ringMat = new THREE.MeshBasicMaterial({ color, transparent: true, opacity: isNext ? 0.85 : 0.48, side: THREE.DoubleSide, depthTest: false });
      const outer = new THREE.Mesh(outerGeo, ringMat);
      outer.renderOrder = 10;

      const fillGeo = new THREE.CircleGeometry(0.145, 36);
      fillGeo.rotateX(-Math.PI / 2);
      const fillMat = new THREE.MeshBasicMaterial({ color, transparent: true, opacity: isNext ? 0.20 : 0.08, side: THREE.DoubleSide, depthTest: false });
      const fill = new THREE.Mesh(fillGeo, fillMat);
      fill.renderOrder = 9;

      // Invisible larger click disc for effortless clicking
      const hitGeo = new THREE.CircleGeometry(0.38, 20);
      hitGeo.rotateX(-Math.PI / 2);
      const hit = new THREE.Mesh(hitGeo, new THREE.MeshBasicMaterial({ visible: false }));
      hit.userData = { neighborId: nb.id, isStair, targetFloor: target.floor };

      holder.add(fill, outer, hit);

      // Subtle directional chevron pointing toward next route node or staircase
      if (isNext || isStair) {
        const s = new THREE.Shape();
        s.moveTo(0, 0.16); s.lineTo(0.14, -0.04); s.lineTo(0.07, -0.09);
        s.lineTo(0, 0.03); s.lineTo(-0.07, -0.09); s.lineTo(-0.14, -0.04); s.closePath();
        const chevGeo = new THREE.ShapeGeometry(s);
        chevGeo.rotateX(-Math.PI / 2);
        const chev = new THREE.Mesh(chevGeo, new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.88, side: THREE.DoubleSide, depthTest: false }));
        chev.position.y = 0.03;
        chev.rotation.y = Math.atan2(dir.x, dir.z);
        chev.renderOrder = 11;
        holder.add(chev);
      }

      this.hotspotGroup.add(holder);
      this.hotspots.push({ hit, holder, ringMat, fillMat, neighborId: nb.id, isStair, isNext });
    }
  }

  getBestForwardNeighbor() {
    const cur = this.stationMap.get(this.currentId);
    if (!cur) return null;
    const lookX = Math.sin(this.yaw);
    const lookZ = Math.cos(this.yaw);
    let bestId = null, bestDot = 0.35;
    for (const nb of cur.neighbors) {
      const t = this.stationMap.get(nb.id);
      if (!t) continue;
      const vx = t.pos[0] - cur.pos[0], vz = t.pos[2] - cur.pos[2];
      const len = Math.hypot(vx, vz) || 1;
      const dot = (vx * lookX + vz * lookZ) / len;
      if (dot > bestDot) { bestDot = dot; bestId = nb.id; }
    }
    return bestId;
  }

  pickHotspot(raycaster) {
    if (!this.group.visible || !this.hotspots.length) return null;
    const hits = raycaster.intersectObjects(this.hotspots.map((h) => h.hit), false);
    if (!hits.length) return null;
    return hits[0].object.userData.neighborId;
  }

  setHover(neighborId) {
    this.hoveredHotspot = neighborId;
    for (const h of this.hotspots) {
      const hov = h.neighborId === neighborId;
      h.holder.scale.setScalar(hov ? 1.22 : 1.0);
      h.ringMat.opacity = hov ? 0.96 : (h.isNext ? 0.85 : 0.48);
      h.fillMat.opacity = hov ? 0.30 : (h.isNext ? 0.20 : 0.08);
    }
  }

  update(dt, elapsed) {
    if (!this.group.visible) return;
    const cur = this.stationMap.get(this.currentId);
    if (!cur) return;

    // Gentle pulse on recommended blue route hotspot
    for (const h of this.hotspots) {
      if (h.isNext && h.neighborId !== this.hoveredHotspot) {
        h.holder.scale.setScalar(1.0 + 0.1 * Math.sin(elapsed * 4.5));
      }
    }

    if (this.transition) {
      const tr = this.transition;
      tr.t += dt / tr.dur;
      const u = Math.min(1, tr.t);
      const ease = u < 0.5 ? 2 * u * u : 1 - Math.pow(-2 * u + 2, 2) / 2;

      // Subtle Street View forward zoom-in pulse + crossfade
      this.camera.position.lerpVectors(tr.fromPos, tr.toPos, ease);
      this.camera.fov = tr.fromFov - Math.sin(u * Math.PI) * 9.0;
      this.camera.updateProjectionMatrix();
      this.matB.opacity = ease;
      this.matA.opacity = 1.0 - ease * 0.55;

      // Smooth yaw blend toward walking direction
      let dYaw = tr.toYaw - tr.fromYaw;
      while (dYaw > Math.PI) dYaw -= Math.PI * 2;
      while (dYaw < -Math.PI) dYaw += Math.PI * 2;
      this.yaw = tr.fromYaw + dYaw * ease * 0.65;

      if (u >= 1) {
        const dest = this.stationMap.get(tr.targetId);
        this.currentId = dest.id;
        this.matA.map = tr.nextTex;
        this.matA.opacity = 1.0;
        this.matA.needsUpdate = true;
        this.matB.opacity = 0.0;
        this.sphereA.position.set(...dest.pos);
        this.sphereB.position.set(...dest.pos);
        this.camera.position.set(...dest.pos);
        this.camera.fov = this.fov;
        this.camera.updateProjectionMatrix();
        this.transition = null;
        this.syncRouteStep();
        this.rebuildHotspots();
        this.preloadNeighbors(dest);
        this.onStationChange?.(dest);
      }
    } else {
      this.camera.position.set(...cur.pos);
      if (Math.abs(this.camera.fov - this.fov) > 0.05) {
        this.camera.fov = THREE.MathUtils.lerp(this.camera.fov, this.fov, Math.min(1, dt * 10));
        this.camera.updateProjectionMatrix();
      }
    }

    // Two-Point Architectural Shift-Lens Projection inside 4K Street View (vertical red doors stay 100% straight!)
    this.camera.updateProjectionMatrix();
    const maxShift = THREE.MathUtils.degToRad(16);
    const shiftAngle = THREE.MathUtils.clamp(this.pitch, -maxShift, maxShift);
    const remPitch = this.pitch - shiftAngle;
    const lx = this.camera.position.x + Math.sin(this.yaw) * Math.cos(remPitch) * 10;
    const ly = this.camera.position.y + Math.sin(remPitch) * 10;
    const lz = this.camera.position.z + Math.cos(this.yaw) * Math.cos(remPitch) * 10;
    this.camera.up.set(0, 1, 0);
    this.camera.lookAt(lx, ly, lz);
    const halfFov = THREE.MathUtils.degToRad(this.camera.fov * 0.5);
    this.camera.projectionMatrix.elements[9] = Math.tan(shiftAngle) / Math.tan(halfFov);
    this.camera.projectionMatrixInverse.copy(this.camera.projectionMatrix).invert();
  }
}
