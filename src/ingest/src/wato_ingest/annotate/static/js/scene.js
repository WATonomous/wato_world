// The main 3D view: the frame's points (and neighbouring frames' when
// accumulating), every box, the possible misses. Left-drag orbits, right-drag
// pans, wheel zooms; click selects, dragging the selected box moves it on the
// ground plane, right-click opens the context menu.
//
// Everything sits in `this.world`, whose matrix takes the origin-shifted
// world frame into the display frame: the reference ego at the origin, its
// heading along +x (the current frame's ego, or a fixed one in world mode).

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { STRIDE, GROUND_BIT, DYNAMIC_BIT, ramp, hexToRgb } from './geometry.js';

const CLICK_PX = 4;

export class MainView {
  constructor(app, el) {
    this.app = app;
    this.el = el;
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(window.devicePixelRatio || 1);
    el.prepend(this.renderer.domElement);
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0b0d10);
    this.camera = new THREE.PerspectiveCamera(55, 1, 0.1, 3000);
    this.camera.up.set(0, 0, 1);
    this.camera.position.set(-22, -6, 26);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.target.set(8, 0, 0);
    this.controls.mouseButtons = { LEFT: THREE.MOUSE.ROTATE, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.PAN };
    this.controls.screenSpacePanning = false;
    this.controls.zoomSpeed = 1.4;
    this.controls.addEventListener('change', () => this.requestRender());
    this.mode = '3d';

    this.world = new THREE.Group();
    this.world.matrixAutoUpdate = false;
    this.scene.add(this.world);
    this.refEgo = null;

    this.unitBox = new THREE.BoxGeometry(1, 1, 1);
    this.unitEdges = new THREE.EdgesGeometry(this.unitBox);
    this.dashEdges = new THREE.LineSegments(this.unitEdges.clone());
    this.dashEdges.computeLineDistances();
    this.dashEdgesGeom = this.dashEdges.geometry;
    // An X on the front face (+x) and an arrow on the roof toward it.
    this.frontGeom = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0.5, -0.5, -0.5), new THREE.Vector3(0.5, 0.5, 0.5),
      new THREE.Vector3(0.5, 0.5, -0.5), new THREE.Vector3(0.5, -0.5, 0.5),
      new THREE.Vector3(0, 0, 0.5), new THREE.Vector3(0.5, 0, 0.5),
    ]);
    this.materials = new Map();
    this.boxEntries = new Map();
    this.boxGroup = new THREE.Group();
    this.world.add(this.boxGroup);

    this.helpers = new THREE.Group();
    this.world.add(this.helpers);
    this._buildHelpers();

    this.pointsObj = null;
    this.accumObjs = [];
    this.raycaster = new THREE.Raycaster();
    this.raycaster.params.Points.threshold = 0.25;
    this.labelsLayer = el.querySelector('#labels-layer');
    this.labelDivs = new Map();

    this._bindPointer();
    new ResizeObserver(() => this.resize()).observe(el);
    this.resize();
    this._dirty = true;
    const loop = () => {
      if (this._dirty) { this._dirty = false; this.renderer.render(this.scene, this.camera); this._placeLabels(); }
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
  }

  requestRender() { this._dirty = true; }

  resize() {
    const w = this.el.clientWidth, h = this.el.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.requestRender();
  }

  _buildHelpers() {
    const rings = [];
    for (const r of [10, 20, 30, 50, 75]) {
      for (let k = 0; k < 128; k++) {
        const a0 = (k / 128) * Math.PI * 2, a1 = ((k + 1) / 128) * Math.PI * 2;
        rings.push(new THREE.Vector3(r * Math.cos(a0), r * Math.sin(a0), 0));
        rings.push(new THREE.Vector3(r * Math.cos(a1), r * Math.sin(a1), 0));
      }
    }
    this.rings = new THREE.LineSegments(
      new THREE.BufferGeometry().setFromPoints(rings),
      new THREE.LineBasicMaterial({ color: 0x24303d }));
    this.rings.matrixAutoUpdate = false;
    this.helpers.add(this.rings);
    const ego = new THREE.LineSegments(this.unitEdges, new THREE.LineBasicMaterial({ color: 0x5a6b80 }));
    ego.scale.set(4.6, 1.9, 1.6);
    ego.position.set(0, 0, 0.8);
    const arrow = new THREE.LineSegments(this.frontGeom, new THREE.LineBasicMaterial({ color: 0x5a6b80 }));
    arrow.scale.copy(ego.scale);
    arrow.position.copy(ego.position);
    this.egoMarker = new THREE.Group();
    this.egoMarker.add(ego, arrow);
    this.egoMarker.matrixAutoUpdate = false;
    this.helpers.add(this.egoMarker);
  }

  _material(color, dashed, opacity = 1) {
    const key = `${color}|${dashed}|${opacity}`;
    if (!this.materials.has(key)) {
      const m = dashed
        ? new THREE.LineDashedMaterial({ color, dashSize: 0.06, gapSize: 0.05, transparent: opacity < 1, opacity })
        : new THREE.LineBasicMaterial({ color, transparent: opacity < 1, opacity });
      this.materials.set(key, m);
    }
    return this.materials.get(key);
  }

  // -------------------------------------------------------------- frames
  static poseMatrix(ego) {
    const m = new THREE.Matrix4().makeRotationZ(ego.yaw);
    m.setPosition(ego.x, ego.y, ego.z);
    return m;
  }

  setReference(ego) {
    this.refEgo = ego;
    const m = MainView.poseMatrix(ego).invert();
    this.world.matrix.copy(m);
    this.world.matrixWorldNeedsUpdate = true;
    this.requestRender();
  }

  // Called when the frame (points, ego) changes.
  setFrame(points, ego, neighbours) {
    if (this.app.settings.frameMode === 'ego' || !this.refEgo) this.setReference(ego);
    const pm = MainView.poseMatrix(ego);
    this.egoMarker.matrix.copy(pm);
    this.rings.matrix.copy(pm);
    this.ego = ego;
    if (this.pointsObj) {
      this.world.remove(this.pointsObj);
      this.pointsObj.geometry.dispose();
    }
    this.points = points;
    this.pointsObj = this._makePoints(points, false);
    this.world.add(this.pointsObj);
    for (const o of this.accumObjs) { this.world.remove(o); o.geometry.dispose(); }
    this.accumObjs = (neighbours || []).map(p => {
      const o = this._makePoints(p, true);
      this.world.add(o);
      return o;
    });
    this.recolor();
  }

  _makePoints(pts, dim) {
    const n = pts.length / STRIDE;
    const g = new THREE.BufferGeometry();
    const ib = new THREE.InterleavedBuffer(pts, STRIDE);
    g.setAttribute('position', new THREE.InterleavedBufferAttribute(ib, 3, 0));
    g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(n * 3), 3));
    const m = new THREE.PointsMaterial({
      size: this.app.settings.pointSize, sizeAttenuation: false, vertexColors: true,
      transparent: dim, opacity: dim ? 0.45 : 1,
    });
    const o = new THREE.Points(g, m);
    o.userData.dim = dim;
    return o;
  }

  // Colour every point by the chosen mode, then points inside a box by its
  // class (when on).
  recolor() {
    const s = this.app.settings;
    const egoZ = this.ego ? this.ego.z : 0;
    const boxes = s.inBoxColor ? this.app.visibleBoxes().filter(b => b.status !== 'rejected' && b.cls !== 'ignore_region') : [];
    for (const o of [this.pointsObj, ...this.accumObjs]) {
      if (!o) continue;
      const pts = o.geometry.getAttribute('position').data.array;
      const col = o.geometry.getAttribute('color').array;
      const n = pts.length / STRIDE;
      for (let i = 0; i < n; i++) {
        const z = pts[i * STRIDE + 2], inten = pts[i * STRIDE + 3], f = pts[i * STRIDE + 4];
        let r, g, b;
        if ((f & GROUND_BIT) && s.dimGround) { r = g = b = 0.28; }
        else if (s.colorMode === 'intensity') [r, g, b] = ramp(inten / 100);
        else if (s.colorMode === 'mono') { r = g = b = 0.8; }
        else if (s.colorMode === 'dynamic') {
          if (f & DYNAMIC_BIT) { r = 1; g = 0.35; b = 0.3; } else { r = g = b = 0.65; }
        } else [r, g, b] = ramp((z - egoZ + 0.3) / 4.5);
        if (o.userData.dim) { r *= 0.6; g *= 0.6; b *= 0.6; }
        col[i * 3] = r; col[i * 3 + 1] = g; col[i * 3 + 2] = b;
      }
      if (!o.userData.dim) {
        for (const bx of boxes) {
          const [cr, cg, cb] = hexToRgb(bx.color);
          const c = Math.cos(bx.box.yaw), sn = Math.sin(bx.box.yaw);
          const hl = bx.size[0] / 2, hw = bx.size[1] / 2, hh = bx.size[2] / 2;
          const rr = Math.hypot(hl, hw);
          for (let i = 0; i < n; i++) {
            const k = i * STRIDE;
            if (pts[k + 4] & GROUND_BIT) continue;
            const dx = pts[k] - bx.box.x, dy = pts[k + 1] - bx.box.y;
            if (Math.abs(dx) > rr || Math.abs(dy) > rr) continue;
            const qx = c * dx + sn * dy, qy = -sn * dx + c * dy, qz = pts[k + 2] - bx.box.z;
            if (Math.abs(qx) <= hl && Math.abs(qy) <= hw && Math.abs(qz) <= hh) {
              col[i * 3] = cr; col[i * 3 + 1] = cg; col[i * 3 + 2] = cb;
            }
          }
        }
      }
      o.geometry.getAttribute('color').needsUpdate = true;
      o.material.size = s.pointSize;
    }
    this.requestRender();
  }

  // --------------------------------------------------------------- boxes
  // items: [{key, oid?, box, size, color, status, label, selected, kind}]
  setBoxes(items) {
    const keep = new Set();
    for (const it of items) {
      keep.add(it.key);
      let e = this.boxEntries.get(it.key);
      if (!e) {
        const group = new THREE.Group();
        const edges = new THREE.LineSegments(this.unitEdges);
        const front = new THREE.LineSegments(this.frontGeom);
        const pick = new THREE.Mesh(this.unitBox, new THREE.MeshBasicMaterial({
          color: 0xffffff, transparent: true, opacity: 0.0, depthWrite: false,
        }));
        group.add(edges, front, pick);
        this.boxGroup.add(group);
        e = { group, edges, front, pick };
        this.boxEntries.set(it.key, e);
      }
      const dashed = it.kind === 'sugg' || it.status === 'draft' || it.status === 'rejected';
      const color = it.selected ? '#ffffff' : (it.status === 'rejected' ? '#e53935' : it.color);
      e.edges.geometry = dashed ? this.dashEdgesGeom : this.unitEdges;
      e.edges.material = this._material(color, dashed, it.kind === 'sugg' ? 0.8 : 1);
      e.front.material = this._material(color, false, it.status === 'interp' ? 0.6 : 1);
      e.front.visible = it.kind !== 'sugg' && it.cls !== 'ignore_region';
      const fillOpacity = it.cls === 'ignore_region' ? 0.12 : (it.selected ? 0.10 : 0.0);
      e.pick.material.opacity = fillOpacity;
      e.pick.material.color.set(it.cls === 'ignore_region' ? '#9e9e9e' : '#4f8cff');
      e.group.position.set(it.box.x, it.box.y, it.box.z);
      e.group.rotation.set(0, 0, it.box.yaw);
      e.group.scale.set(Math.max(it.size[0], 0.05), Math.max(it.size[1], 0.05), Math.max(it.size[2], 0.05));
      e.group.userData = it;
    }
    for (const [k, e] of this.boxEntries) {
      if (keep.has(k)) continue;
      this.boxGroup.remove(e.group);
      e.pick.material.dispose();
      this.boxEntries.delete(k);
    }
    this.items = items;
    this.requestRender();
  }

  _placeLabels() {
    const show = this.app.settings.showLabels;
    const w = this.el.clientWidth, h = this.el.clientHeight;
    const used = new Set();
    if (show && this.items) {
      const v = new THREE.Vector3();
      this.world.updateMatrixWorld();
      for (const it of this.items) {
        if (it.kind === 'sugg' && !it.selected) continue;
        v.set(it.box.x, it.box.y, it.box.z + it.size[2] / 2).applyMatrix4(this.world.matrixWorld);
        const d = v.distanceTo(this.camera.position);
        if (!it.selected && d > 70) continue;
        v.project(this.camera);
        if (v.z > 1 || v.z < -1) continue;
        const x = (v.x + 1) / 2 * w, y = (1 - v.y) / 2 * h;
        if (x < 0 || x > w || y < 0 || y > h) continue;
        let div = this.labelDivs.get(it.key);
        if (!div) {
          div = document.createElement('div');
          div.className = 'box-label';
          this.labelsLayer.appendChild(div);
          this.labelDivs.set(it.key, div);
        }
        div.textContent = it.label;
        div.classList.toggle('selected', !!it.selected);
        div.style.left = `${x}px`;
        div.style.top = `${y - 4}px`;
        div.style.color = it.selected ? '' : it.color;
        used.add(it.key);
      }
    }
    for (const [k, div] of this.labelDivs) {
      if (!used.has(k)) { div.remove(); this.labelDivs.delete(k); }
    }
  }

  // --------------------------------------------------------------- camera
  setMode(mode) {
    this.mode = mode;
    const t = this.controls.target.clone();
    if (mode === 'bev') {
      const dist = Math.max(30, this.camera.position.distanceTo(t));
      this.camera.position.set(t.x - 0.001, t.y, t.z + dist);
      this.controls.enableRotate = false;
    } else {
      this.camera.position.set(t.x - 25, t.y - 6, t.z + 22);
      this.controls.enableRotate = true;
    }
    this.controls.update();
    this.requestRender();
  }

  // Centre the view on a box (origin-shifted world coordinates).
  focus(box, size) {
    this.world.updateMatrixWorld();
    const p = new THREE.Vector3(box.x, box.y, box.z).applyMatrix4(this.world.matrixWorld);
    const off = this.camera.position.clone().sub(this.controls.target);
    const want = Math.max(8, Math.max(...size) * 2.5);
    off.setLength(Math.min(off.length(), want * 2.2));
    this.controls.target.copy(p);
    this.camera.position.copy(p.clone().add(off));
    this.controls.update();
    this.requestRender();
  }

  // -------------------------------------------------------------- picking
  _ray(ev) {
    const r = this.renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
    this.raycaster.setFromCamera(ndc, this.camera);
    return this.raycaster;
  }

  // The box under the pointer: nearest pick mesh, selected one preferred.
  pickBox(ev) {
    const rc = this._ray(ev);
    const meshes = [...this.boxEntries.values()].map(e => e.pick);
    const hits = rc.intersectObjects(meshes, false);
    if (!hits.length) return null;
    const items = hits.map(h => h.object.parent.userData);
    // Prefer real boxes over suggestions and smaller over larger (regions).
    items.sort((a, b) => (a.kind === 'sugg') - (b.kind === 'sugg') || a.size[0] * a.size[1] - b.size[0] * b.size[1]);
    return items[0];
  }

  // The point under the pointer (non-ground first), else where the ray meets
  // the ego's ground plane; origin-shifted world coordinates.
  pickPoint(ev) {
    const rc = this._ray(ev);
    if (this.pointsObj) {
      const hits = rc.intersectObject(this.pointsObj, false);
      const pts = this.points;
      const ng = hits.find(h => !(pts[h.index * STRIDE + 4] & GROUND_BIT));
      const h = ng || hits[0];
      if (h) {
        const i = h.index * STRIDE;
        return [pts[i], pts[i + 1], pts[i + 2]];
      }
    }
    return this.groundPoint(ev, this.ego ? this.ego.z : 0);
  }

  groundPoint(ev, z) {
    const rc = this._ray(ev);
    this.world.updateMatrixWorld();
    const inv = this.world.matrixWorld.clone().invert();
    const ray = rc.ray.clone().applyMatrix4(inv);
    const p = new THREE.Vector3();
    if (!ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0, 0, 1), -z), p)) return null;
    return [p.x, p.y, p.z];
  }

  _bindPointer() {
    const dom = this.renderer.domElement;
    dom.addEventListener('contextmenu', e => e.preventDefault());
    dom.addEventListener('pointerdown', ev => {
      this.down = { x: ev.clientX, y: ev.clientY, button: ev.button };
      if (ev.button !== 0 || this.app.createMode) return;
      const hit = this.pickBox(ev);
      if (hit && hit.selected && hit.kind === 'box' && hit.status !== 'rejected') {
        const start = this.groundPoint(ev, hit.box.z);
        if (!start) return;
        this.drag = { item: hit, start, box0: { ...hit.box }, moved: false };
        this.controls.enabled = false;
        dom.setPointerCapture(ev.pointerId);
      }
    });
    dom.addEventListener('pointermove', ev => {
      if (!this.drag) return;
      const p = this.groundPoint(ev, this.drag.box0.z);
      if (!p) return;
      if (!this.drag.moved) {
        if (Math.hypot(ev.clientX - this.down.x, ev.clientY - this.down.y) < CLICK_PX) return;
        this.drag.moved = true;
        this.app.beginLive('move box');
      }
      const b = this.drag.box0;
      this.app.liveBox(this.drag.item.oid, { ...b, x: b.x + p[0] - this.drag.start[0], y: b.y + p[1] - this.drag.start[1] });
    });
    dom.addEventListener('pointerup', ev => {
      const wasDrag = this.drag && this.drag.moved;
      if (this.drag) {
        this.controls.enabled = true;
        if (wasDrag) this.app.endLive();
        this.drag = null;
      }
      if (!this.down || wasDrag) return;
      const moved = Math.hypot(ev.clientX - this.down.x, ev.clientY - this.down.y);
      const button = this.down.button;
      this.down = null;
      if (moved > CLICK_PX) return;
      if (button === 0) {
        if (this.app.createMode) {
          const p = this.pickPoint(ev);
          if (p) this.app.createAt(p);
          return;
        }
        const hit = this.pickBox(ev);
        if (hit) this.app.select(hit.kind === 'sugg' ? { sugg: hit.sugId } : { oid: hit.oid });
        else this.app.select(null);
      } else if (button === 2) {
        const hit = this.pickBox(ev);
        const p = this.pickPoint(ev);
        this.app.contextMenu(ev.clientX, ev.clientY, hit, p);
      }
    });
    dom.addEventListener('dblclick', ev => {
      const hit = this.pickBox(ev);
      if (hit) this.focus(hit.box, hit.size);
    });
  }
}
