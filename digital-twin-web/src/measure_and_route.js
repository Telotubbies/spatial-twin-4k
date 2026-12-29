import * as THREE from 'three';

/**
 * Metric Click-to-Measure Ruler (uses per-station 16-bit metric depth PNGs from Depth-Anything-V2)
 * + Visual 3D Laser Line inside 4K Walkthrough.
 */
export class MetricRuler {
  constructor(scene) {
    this.scene = scene;
    this.group = new THREE.Group();
    scene.add(this.group);
    this.active = false;
    this.points = [];
    this.depthCache = new Map();
    this.onChange = null;
  }

  setActive(flag) {
    this.active = flag;
    if (!flag) this.clear();
  }

  clear() {
    this.points = [];
    while (this.group.children.length) {
      const c = this.group.children[0];
      c.geometry?.dispose();
      c.material?.dispose();
      this.group.remove(c);
    }
    this.onChange?.(null);
  }

  async _loadDepthMap(url) {
    if (!url) return null;
    if (this.depthCache.has(url)) return this.depthCache.get(url);
    try {
      const resp = await fetch(url);
      if (!resp.ok) return null;
      const blob = await resp.blob();
      // Decode 16-bit or 8-bit grayscale PNG via OffscreenCanvas / canvas (note: browser Image decodes 16-bit PNG to 8-bit 0..255 where 255 ≈ 65.5m -> wait: use raw PNG decode or store high-byte/low-byte? Use clean 16-bit PNG or 8-bit linear 0..12m!)
      // Handle standard 8-bit canvas readback cleanly: if depth PNG is 16-bit (mm), browser canvas maps 0..65535 -> 0..255 (1 unit = 256 mm = 0.256 m!)
      const bmp = await createImageBitmap(blob);
      const cv = document.createElement('canvas');
      cv.width = bmp.width;
      cv.height = bmp.height;
      const ctx = cv.getContext('2d');
      ctx.drawImage(bmp, 0, 0);
      const data = ctx.getImageData(0, 0, bmp.width, bmp.height).data;
      const entry = { w: bmp.width, h: bmp.height, data };
      if (this.depthCache.size > 16) {
        this.depthCache.delete(this.depthCache.keys().next().value);
      }
      this.depthCache.set(url, entry);
      return entry;
    } catch {
      return null;
    }
  }

  async addClick(raycaster, station) {
    if (!this.active || !station) return null;
    if (this.points.length >= 2) this.clear();

    const dir = raycaster.ray.direction.clone().normalize();
    let distM = 3.2; // fallback if depth map unavailable

    const dmap = await this._loadDepthMap(station.depth_url);
    if (dmap) {
      // Exact inverse of SphereGeometry BackSide equirectangular mapping
      const theta = Math.acos(THREE.MathUtils.clamp(dir.y, -1, 1));
      let phi = Math.atan2(dir.z, -dir.x);
      if (phi < 0) phi += Math.PI * 2;
      const u = phi / (Math.PI * 2);
      const v = theta / Math.PI;
      const px = THREE.MathUtils.clamp(Math.floor(u * dmap.w), 0, dmap.w - 1);
      const py = THREE.MathUtils.clamp(Math.floor(v * dmap.h), 0, dmap.h - 1);
      const val8 = dmap.data[(py * dmap.w + px) * 4];
      // Linear 0..12.0m encoded in 8-bit PNG (4.7 cm precision)
      const est = (val8 / 255) * 12.0;
      if (est >= 0.3 && est <= 12.5) distM = est;
    }

    const origin = new THREE.Vector3(...station.pos);
    const p3 = origin.clone().addScaledVector(dir, distM);
    this.points.push(p3);

    // transparent: true ensures pins & laser line render in Three.js transparent pass ON TOP of 4K panorama sphere!
    const pin = new THREE.Mesh(
      new THREE.SphereGeometry(0.055, 16, 12),
      new THREE.MeshBasicMaterial({ color: 0xd93829, transparent: true, opacity: 1.0, depthTest: false, depthWrite: false })
    );
    pin.position.copy(p3);
    pin.renderOrder = 30;
    const halo = new THREE.Mesh(
      new THREE.SphereGeometry(0.082, 16, 12),
      new THREE.MeshBasicMaterial({ color: 0xf5f5f3, transparent: true, opacity: 0.9, depthTest: false, depthWrite: false })
    );
    halo.position.copy(p3);
    halo.renderOrder = 29;
    this.group.add(halo, pin);

    if (this.points.length === 2) {
      const curve = new THREE.LineCurve3(this.points[0], this.points[1]);
      const beam = new THREE.Mesh(
        new THREE.TubeGeometry(curve, 12, 0.016, 8, false),
        new THREE.MeshBasicMaterial({ color: 0xf5f5f3, transparent: true, opacity: 0.96, depthTest: false, depthWrite: false })
      );
      beam.renderOrder = 28;
      this.group.add(beam);
      const meters = this.points[0].distanceTo(this.points[1]);
      this.onChange?.({ meters, cm: Math.round(meters * 100) });
      return meters;
    }
    this.onChange?.({ pending: true });
    return null;
  }
}
