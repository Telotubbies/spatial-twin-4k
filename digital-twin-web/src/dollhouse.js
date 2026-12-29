import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';

/**
 * Whole-Building 3D CAD / Dollhouse & X-Ray Glass Architectural Blueprint Engine
 * - Supports BOTH clean watertight 3D CAD .glb models (VGGT-1B + SpatialLM / Manhattan Hybrid CAD)
 *   AND multi-floor 3D scan point clouds + extruded walls.
 * - Renders Studio Solid CAD and X-Ray Cyan-Glass Blueprint + Crimson Interior Furniture!
 */
export class DollhouseEngine {
  constructor(scene, camera) {
    this.scene = scene;
    this.camera = camera;
    this.group = new THREE.Group();
    this.group.visible = false;
    scene.add(this.group);

    this.gltfLoader = new GLTFLoader();
    this.pointsMesh = null;
    this.pointsMat = null;
    this.cadGroup = new THREE.Group();
    this.cadMeshes = [];
    this.xrayGroup = new THREE.Group();
    this.graphGroup = new THREE.Group();
    this.routeGroup = new THREE.Group();
    this.nodeHits = [];
    this.group.add(this.cadGroup, this.xrayGroup, this.graphGroup, this.routeGroup);

    // Architectural studio lights & metric grid for clean CAD .glb shading
    this.cadLights = new THREE.Group();
    this.cadLights.add(new THREE.HemisphereLight(0xf8fafc, 0x1e293b, 1.05));
    const d1 = new THREE.DirectionalLight(0xffffff, 1.35);
    d1.position.set(10, 18, 12);
    const d2 = new THREE.DirectionalLight(0x93c5fd, 0.45);
    d2.position.set(-12, 8, -10);
    this.cadLights.add(d1, d2);
    const grid = new THREE.GridHelper(18, 18, 0x223047, 0x141b27);
    grid.position.y = -0.14;
    this.cadLights.add(grid);
    this.cadLights.visible = false;
    this.group.add(this.cadLights);

    this.style = 'scan'; // 'scan' (3D colored scan) | 'xray' (cyan-glass blueprint cutaway)
    this.sliceFloor = null; // null = All floors, or 0/1/2
    this.floors = [];
    this.stations = [];
    this.rawPointData = null;

    // Orbit camera state
    this.center = new THREE.Vector3(0, 1.5, 0);
    this.targetCenter = new THREE.Vector3(0, 1.5, 0);
    this.azimuth = 0.72;
    this.elevation = 0.54;
    this.radius = 22.0;
    this.targetRadius = 22.0;
    this.flyAnim = null;
  }

  clear() {
    if (this.pointsMesh) {
      this.pointsMesh.geometry.dispose();
      this.pointsMat.dispose();
      this.group.remove(this.pointsMesh);
      this.pointsMesh = null;
      this.pointsMat = null;
    }
    this._clearGroup(this.cadGroup);
    this._clearGroup(this.xrayGroup);
    this._clearGroup(this.graphGroup);
    this._clearGroup(this.routeGroup);
    this.cadMeshes = [];
    this.cadLights.visible = false;
    this.nodeHits = [];
    this.rawPointData = null;
  }

  _clearGroup(g) {
    while (g.children.length) {
      const c = g.children[0];
      c.traverse?.((n) => {
        n.geometry?.dispose();
        if (Array.isArray(n.material)) n.material.forEach((m) => m.dispose());
        else n.material?.dispose();
      });
      g.remove(c);
    }
  }

  async load(metadata, stations, glbOverrideUrl = null) {
    this.clear();
    this.floors = metadata.floors || [];
    this.stations = stations || [];
    this.sliceFloor = null;

    const cadUrl = glbOverrideUrl || metadata.cad_glb_url;
    if (cadUrl) {
      await this._loadCadGlb(cadUrl);
      this.setStyle(this.style);
      this.setFloorSlice(null);
      return;
    }

    // Compute exact building center & orbit radius from walkthrough stations
    const xs = stations.map((s) => s.pos[0]);
    const ys = stations.map((s) => s.pos[1]);
    const zs = stations.map((s) => s.pos[2]);
    const cx = (Math.min(...xs) + Math.max(...xs)) * 0.5;
    const cy = (Math.min(...ys) + Math.max(...ys)) * 0.5;
    const cz = (Math.min(...zs) + Math.max(...zs)) * 0.5;
    const span = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...zs) - Math.min(...zs), 10);
    this.center.set(cx, cy, cz);
    this.targetCenter.copy(this.center);
    this.radius = span * 1.38;
    this.targetRadius = this.radius;
    this.elevation = 0.58;
    this.azimuth = 0.68;

    this._buildCorridorGraph(stations);

    // Load 3D scanned point cloud if available
    if (metadata.dollhouse_url) {
      try {
        const r = await fetch(metadata.dollhouse_url);
        if (r.ok) {
          const buf = await r.arrayBuffer();
          this._buildPointsFromBinary(buf);
        }
      } catch (e) {
        console.warn('Dollhouse points optional load failed:', e);
      }
    }

    // Load extruded architectural X-Ray wall segments if available
    if (metadata.walls_url) {
      try {
        const r = await fetch(metadata.walls_url);
        if (r.ok) {
          const data = await r.json();
          this._buildXRayWalls(data.floors || {});
        }
      } catch (e) {
        console.warn('Dollhouse walls optional load failed:', e);
      }
    }

    this.setStyle(this.style);
    this.setFloorSlice(null);
  }

  _buildPointsFromBinary(buf) {
    const dv = new DataView(buf);
    const n = dv.getUint32(0, true);
    const pos = new Float32Array(n * 3);
    const colScan = new Float32Array(n * 3);
    const colXray = new Float32Array(n * 3);
    const floorAttr = new Float32Array(n);

    let off = 4;
    for (let i = 0; i < n; i++) {
      const x = dv.getFloat32(off, true);
      const y = dv.getFloat32(off + 4, true);
      const z = dv.getFloat32(off + 8, true);
      const r = dv.getUint8(off + 12) / 255;
      const g = dv.getUint8(off + 13) / 255;
      const b = dv.getUint8(off + 14) / 255;
      const fl = dv.getUint8(off + 15);
      off += 16;

      pos[i * 3] = x;
      pos[i * 3 + 1] = y;
      pos[i * 3 + 2] = z;
      colScan[i * 3] = r;
      colScan[i * 3 + 1] = g;
      colScan[i * 3 + 2] = b;

      // X-Ray palette: cool cyan walls + warm crimson interior furniture accents (inspired by blueprint X-ray)
      const lum = 0.299 * r + 0.587 * g + 0.114 * b;
      const sat = Math.max(r, g, b) - Math.min(r, g, b);
      if (sat > 0.14 || lum < 0.42) {
        colXray[i * 3] = 0.92;
        colXray[i * 3 + 1] = 0.22 + lum * 0.18;
        colXray[i * 3 + 2] = 0.26;
      } else {
        colXray[i * 3] = 0.18 + lum * 0.24;
        colXray[i * 3 + 1] = 0.62 + lum * 0.28;
        colXray[i * 3 + 2] = 0.85 + lum * 0.15;
      }
      floorAttr[i] = fl;
    }

    this.rawPointData = { colScan, colXray, floorAttr };
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(colScan), 3));
    geo.setAttribute('aFloor', new THREE.BufferAttribute(floorAttr, 1));

    this.pointsMat = new THREE.ShaderMaterial({
      uniforms: {
        uSliceFloor: { value: -1.0 },
        uPointSize: { value: 4.2 },
        uAlpha: { value: 0.95 },
      },
      vertexShader: `
        attribute vec3 color;
        attribute float aFloor;
        varying vec3 vColor;
        varying float vKeep;
        uniform float uSliceFloor;
        uniform float uPointSize;
        void main() {
          vKeep = (uSliceFloor < -0.5 || abs(aFloor - uSliceFloor) < 0.25) ? 1.0 : 0.0;
          vColor = color;
          vec4 mv = modelViewMatrix * vec4(position, 1.0);
          gl_Position = projectionMatrix * mv;
          gl_PointSize = clamp(uPointSize * (18.0 / max(-mv.z, 1.5)), 1.6, 8.0) * vKeep;
        }
      `,
      fragmentShader: `
        varying vec3 vColor;
        varying float vKeep;
        uniform float uAlpha;
        void main() {
          if (vKeep < 0.5) discard;
          vec2 d = gl_PointCoord - 0.5;
          if (dot(d, d) > 0.25) discard;
          gl_FragColor = vec4(vColor, uAlpha);
        }
      `,
      transparent: true,
      depthWrite: true,
    });

    this.pointsMesh = new THREE.Points(geo, this.pointsMat);
    this.group.add(this.pointsMesh);
  }

  _buildXRayWalls(floorsObj) {
    Object.entries(floorsObj).forEach(([flKey, flData]) => {
      const flIdx = Number(flKey);
      const yBase = flData.y_base ?? 0;
      const h = flData.height ?? 2.4;
      const segs = flData.segments || [];
      if (!segs.length) return;

      const positions = [];
      const edgePositions = [];
      for (const [x1, z1, x2, z2] of segs) {
        const y0 = yBase;
        const y1 = yBase + h;
        // Two triangles per vertical architectural wall quad
        positions.push(x1, y0, z1, x2, y0, z2, x2, y1, z2, x1, y0, z1, x2, y1, z2, x1, y1, z1);
        // Clean glowing architectural frame: top, bottom, and vertical edges
        edgePositions.push(
          x1, y1, z1, x2, y1, z2,
          x1, y0, z1, x2, y0, z2,
          x1, y0, z1, x1, y1, z1,
          x2, y0, z2, x2, y1, z2
        );
      }

      const wallGeo = new THREE.BufferGeometry();
      wallGeo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
      const wallMat = new THREE.MeshBasicMaterial({
        color: 0x38bdf8,
        transparent: true,
        opacity: 0.14,
        side: THREE.DoubleSide,
        depthWrite: false,
      });
      const wallMesh = new THREE.Mesh(wallGeo, wallMat);
      wallMesh.userData.floor = flIdx;
      this.xrayGroup.add(wallMesh);

      const edgeGeo = new THREE.BufferGeometry();
      edgeGeo.setAttribute('position', new THREE.Float32BufferAttribute(edgePositions, 3));
      const edgeMat = new THREE.LineBasicMaterial({ color: 0x7dd3fc, transparent: true, opacity: 0.62 });
      const edgeLines = new THREE.LineSegments(edgeGeo, edgeMat);
      edgeLines.userData.floor = flIdx;
      this.xrayGroup.add(edgeLines);

      // Subtle translucent cyan architectural floorplate slab
      const slab = flData.slab || [];
      if (slab.length >= 3) {
        const shape = new THREE.Shape();
        slab.forEach(([sx, sz], i) => {
          if (i === 0) shape.moveTo(sx, -sz);
          else shape.lineTo(sx, -sz);
        });
        shape.closePath();
        const slabGeo = new THREE.ShapeGeometry(shape);
        slabGeo.rotateX(-Math.PI / 2);
        const slabMat = new THREE.MeshBasicMaterial({
          color: 0x0ea5e9,
          transparent: true,
          opacity: 0.08,
          side: THREE.DoubleSide,
          depthWrite: false,
        });
        const slabMesh = new THREE.Mesh(slabGeo, slabMat);
        slabMesh.position.y = yBase;
        slabMesh.userData.floor = flIdx;
        this.xrayGroup.add(slabMesh);
      }
    });
  }

  _buildCorridorGraph(stations) {
    const byId = new Map(stations.map((s) => [s.id, s]));
    const floorEdgeMap = new Map();
    const stairPos = [];

    for (const s of stations) {
      for (const nb of s.neighbors) {
        if (nb.id <= s.id) continue;
        const t = byId.get(nb.id);
        if (!t) continue;
        if (nb.stair || t.floor !== s.floor) {
          stairPos.push(s.pos[0], s.pos[1] - 0.9, s.pos[2], t.pos[0], t.pos[1] - 0.9, t.pos[2]);
        } else {
          if (!floorEdgeMap.has(s.floor)) floorEdgeMap.set(s.floor, []);
          floorEdgeMap.get(s.floor).push(s.pos[0], s.pos[1] - 0.95, s.pos[2], t.pos[0], t.pos[1] - 0.95, t.pos[2]);
        }
      }
    }

    for (const [fl, arr] of floorEdgeMap.entries()) {
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.Float32BufferAttribute(arr, 3));
      const line = new THREE.LineSegments(
        geo,
        new THREE.LineBasicMaterial({ color: 0xe2e8f0, transparent: true, opacity: 0.52 })
      );
      line.userData.floor = fl;
      this.graphGroup.add(line);
    }

    if (stairPos.length) {
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.Float32BufferAttribute(stairPos, 3));
      const line = new THREE.LineSegments(
        geo,
        new THREE.LineBasicMaterial({ color: 0xf59e0b, transparent: true, opacity: 0.9 })
      );
      line.userData.floor = -1;
      this.graphGroup.add(line);
    }

    // Sleek clickable 3D architectural pins inside Dollhouse (small so building stays hero!)
    const sphereGeo = new THREE.SphereGeometry(0.11, 12, 10);
    for (const s of stations) {
      const mat = new THREE.MeshBasicMaterial({
        color: s.floor === 0 ? 0x38bdf8 : s.floor === 1 ? 0xf5f5f3 : 0xf43f5e,
        transparent: true,
        opacity: 0.65,
      });
      const m = new THREE.Mesh(sphereGeo, mat);
      m.position.set(s.pos[0], s.pos[1] - 0.9, s.pos[2]);
      m.userData = { stationId: s.id, floor: s.floor };
      this.graphGroup.add(m);
      this.nodeHits.push(m);
    }
  }

  async _loadCadGlb(url) {
    const gltf = await new Promise((resolve, reject) => {
      this.gltfLoader.load(url, resolve, undefined, reject);
    });
    const root = gltf.scene;
    root.traverse((obj) => {
      if (!obj.isMesh) return;
      obj.geometry.computeVertexNormals();
      const colAttr = obj.geometry.getAttribute('color');
      let isFurniture = (obj.name || '').toLowerCase().includes('furniture');
      if (!isFurniture && colAttr && colAttr.count > 0) {
        let rSum = 0;
        let bSum = 0;
        const step = Math.max(1, Math.floor(colAttr.count / 100));
        for (let i = 0; i < colAttr.count; i += step) {
          rSum += colAttr.getX(i);
          bSum += colAttr.getZ(i);
        }
        isFurniture = rSum > bSum * 1.6;
      }
      const hasVC = Boolean(colAttr);
      const solidMat = new THREE.MeshStandardMaterial({
        color: hasVC ? 0xffffff : 0xdbe4ee,
        vertexColors: hasVC,
        roughness: 0.72,
        metalness: 0.06,
        side: THREE.DoubleSide,
      });
      const xrayMat = new THREE.MeshBasicMaterial({
        color: isFurniture ? 0xef4444 : 0x38bdf8,
        transparent: true,
        opacity: isFurniture ? 0.34 : 0.20,
        side: THREE.DoubleSide,
        depthWrite: false,
      });
      const edges = new THREE.EdgesGeometry(obj.geometry, 18);
      const edgeLines = new THREE.LineSegments(
        edges,
        new THREE.LineBasicMaterial({
          color: isFurniture ? 0xf87171 : 0x7dd3fc,
          transparent: true,
          opacity: isFurniture ? 0.85 : 0.78,
        })
      );
      edgeLines.visible = false;
      obj.add(edgeLines);
      obj.material = solidMat;
      this.cadMeshes.push({ mesh: obj, solidMat, xrayMat, edgeLines });
    });

    const box = new THREE.Box3().setFromObject(root);
    const ctr = box.getCenter(new THREE.Vector3());
    const sz = box.getSize(new THREE.Vector3());
    const span = Math.max(sz.x, sz.y, sz.z, 3.0);
    this.cadGroup.add(root);
    this.cadLights.visible = true;
    this.center.copy(ctr);
    this.targetCenter.copy(ctr);
    this.radius = span * 1.48;
    this.targetRadius = this.radius;
    this.elevation = 0.56;
    this.azimuth = 0.72;
  }

  setStyle(style) {
    this.style = style;
    const isXray = style === 'xray';
    this.xrayGroup.visible = isXray;
    for (const item of this.cadMeshes) {
      item.mesh.material = isXray ? item.xrayMat : item.solidMat;
      item.edgeLines.visible = isXray;
    }
    if (this.pointsMesh && this.rawPointData) {
      const colAttr = this.pointsMesh.geometry.getAttribute('color');
      colAttr.array.set(isXray ? this.rawPointData.colXray : this.rawPointData.colScan);
      colAttr.needsUpdate = true;
      this.pointsMat.uniforms.uPointSize.value = isXray ? 2.6 : 5.8;
      this.pointsMat.uniforms.uAlpha.value = isXray ? 0.42 : 0.98;
    }
  }

  setFloorSlice(floorIdx) {
    this.sliceFloor = floorIdx;
    if (this.pointsMat) {
      this.pointsMat.uniforms.uSliceFloor.value = floorIdx === null ? -1.0 : Number(floorIdx);
    }
    const visMatch = (fl) => floorIdx === null || fl === -1 || fl === floorIdx;
    this.xrayGroup.children.forEach((c) => { c.visible = visMatch(c.userData.floor); });
    this.graphGroup.children.forEach((c) => { c.visible = visMatch(c.userData.floor); });

    if (floorIdx !== null && this.floors[floorIdx]) {
      this.targetCenter.y = this.floors[floorIdx].camera_y - 0.3;
    } else if (this.floors.length) {
      const ys = this.floors.map((f) => f.camera_y);
      this.targetCenter.y = (Math.min(...ys) + Math.max(...ys)) * 0.5;
    }
  }

  setRoutePath(stationIds, stationMap) {
    this._clearGroup(this.routeGroup);
    if (!stationIds || stationIds.length < 2) return;
    const pts = stationIds
      .map((id) => stationMap.get(id))
      .filter(Boolean)
      .map((s) => new THREE.Vector3(s.pos[0], s.pos[1] - 0.72, s.pos[2]));
    if (pts.length < 2) return;
    const curve = new THREE.CatmullRomCurve3(pts);
    const tubeGeo = new THREE.TubeGeometry(curve, Math.max(24, pts.length * 8), 0.11, 8, false);
    const tubeMat = new THREE.MeshBasicMaterial({ color: 0xd93829 });
    this.routeGroup.add(new THREE.Mesh(tubeGeo, tubeMat));
  }

  pickStation(raycaster) {
    if (!this.group.visible) return null;
    const visNodes = this.nodeHits.filter((n) => n.visible);
    const hits = raycaster.intersectObjects(visNodes, false);
    return hits.length ? hits[0].object.userData.stationId : null;
  }

  startDiveTo(pos3, onComplete) {
    const startPos = this.camera.position.clone();
    const endPos = new THREE.Vector3(...pos3);
    this.flyAnim = { t: 0, dur: 0.52, startPos, endPos, onComplete };
  }

  orbit(dx, dy) {
    this.azimuth -= dx * 0.0055;
    this.elevation = THREE.MathUtils.clamp(this.elevation + dy * 0.0045, 0.12, 1.42);
  }

  zoom(deltaY) {
    this.targetRadius = THREE.MathUtils.clamp(this.targetRadius * (1 + deltaY * 0.0009), 5.0, 48.0);
  }

  update(dt) {
    if (!this.group.visible) return;
    if (this.flyAnim) {
      const a = this.flyAnim;
      a.t += dt / a.dur;
      const u = Math.min(1, a.t);
      const ease = 1 - Math.pow(1 - u, 3);
      this.camera.position.lerpVectors(a.startPos, a.endPos, ease);
      this.camera.lookAt(a.endPos);
      if (u >= 1) {
        const cb = a.onComplete;
        this.flyAnim = null;
        cb?.();
      }
      return;
    }

    const k = Math.min(1, dt * 8);
    this.center.lerp(this.targetCenter, k);
    this.radius = THREE.MathUtils.lerp(this.radius, this.targetRadius, k);

    const cosE = Math.cos(this.elevation);
    this.camera.position.set(
      this.center.x + this.radius * cosE * Math.sin(this.azimuth),
      this.center.y + this.radius * Math.sin(this.elevation),
      this.center.z + this.radius * cosE * Math.cos(this.azimuth)
    );
    this.camera.fov = 48;
    this.camera.updateProjectionMatrix();
    this.camera.lookAt(this.center);
  }
}
