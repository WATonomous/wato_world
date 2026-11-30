// Top / side / rear views of the selected box, as in SUSTechPOINTS: the
// points around it in the box's own frame, the box as a rectangle to edit.
// Drag an edge to move that face (the opposite face stays), a corner to move
// two, the inside to move the box, the knob in front (top view) to turn it.
// Wheel zooms, double-click resets. Sizes are the object's, for every frame.
//
// Each view maps the box frame q (x forward, y left, z up) to screen axes
// (u right, v up): top u = -qy, v = qx; side u = qx, v = qz; rear u = -qy,
// v = qz.

import { STRIDE, GROUND_BIT, toBox, boxDelta } from './geometry.js';

const KINDS = {
  // [box-frame axis, sign, size index] for u and v.
  top: { u: ['y', -1, 1], v: ['x', 1, 0] },
  side: { u: ['x', 1, 0], v: ['z', 1, 2] },
  rear: { u: ['y', -1, 1], v: ['z', 1, 2] },
};
const AXIS = { x: 0, y: 1, z: 2 };
const EDGE_PX = 7;

export class SubView {
  constructor(app, canvas, kind) {
    this.app = app;
    this.canvas = canvas;
    this.kind = kind;
    this.map = KINDS[kind];
    this.zoom = 1;
    this.pan = [0, 0];
    this.ctx = canvas.getContext('2d');
    new ResizeObserver(() => this.draw()).observe(canvas);
    this._bind();
  }

  // Box-frame point → (u, v).
  uv(q) {
    const { u, v } = this.map;
    return [u[1] * q[AXIS[u[0]]], v[1] * q[AXIS[v[0]]]];
  }

  _layout(size) {
    const W = this.canvas.clientWidth, H = this.canvas.clientHeight;
    const du = size[this.map.u[2]], dv = size[this.map.v[2]];
    const margin = Math.max(1.2, 0.35 * Math.max(du, dv));
    const s = Math.min(W / (du + 2 * margin), H / (dv + 2 * margin)) * this.zoom;
    return { W, H, s, margin, du, dv };
  }

  toScreen(L, u, v) {
    return [L.W / 2 + (u - this.pan[0]) * L.s, L.H / 2 - (v - this.pan[1]) * L.s];
  }

  toUV(L, x, y) {
    return [(x - L.W / 2) / L.s + this.pan[0], -(y - L.H / 2) / L.s + this.pan[1]];
  }

  draw() {
    const c = this.canvas, ctx = this.ctx;
    const dpr = window.devicePixelRatio || 1;
    const W = c.clientWidth, H = c.clientHeight;
    if (!W || !H) return;
    if (c.width !== Math.round(W * dpr) || c.height !== Math.round(H * dpr)) {
      c.width = Math.round(W * dpr); c.height = Math.round(H * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = '#0b0d10';
    ctx.fillRect(0, 0, W, H);
    const sel = this.app.selectedBox();
    const pts = this.app.points;
    if (!sel || !pts) {
      ctx.fillStyle = '#5d6573';
      ctx.font = '12px system-ui';
      ctx.fillText(this.app.selectedOid() ? 'not boxed in this frame (H adds it)' : 'select a box', 10, 20);
      this.L = null;
      return;
    }
    const { box, size, color } = sel;
    // While dragging, the view stays where it was when the drag began (the
    // dragged edge stays under the pointer); the box is drawn moved in it.
    const ref = this.drag ? this.drag.box0 : box;
    const L = this.drag ? this.drag.L : this._layout(size);
    this.L = L;
    const hu = L.du / 2 + L.margin, hv = L.dv / 2 + L.margin;
    const half = [size[0] / 2, size[1] / 2, size[2] / 2];
    const n = pts.length / STRIDE;
    const r = Math.hypot(half[0], half[1]) + L.margin + 1;
    const cr = Math.cos(ref.yaw), sr = Math.sin(ref.yaw);
    const depthAxis = 3 - AXIS[this.map.u[0]] - AXIS[this.map.v[0]];
    let inside = 0;
    for (let i = 0; i < n; i++) {
      const k = i * STRIDE;
      const dx = pts[k] - ref.x, dy = pts[k + 1] - ref.y;
      if (Math.abs(dx) > r || Math.abs(dy) > r) continue;
      const q = [cr * dx + sr * dy, -sr * dx + cr * dy, pts[k + 2] - ref.z];
      // Only points within the box's extent along the viewing axis (plus margin).
      if (Math.abs(q[depthAxis]) > half[depthAxis] + L.margin * 0.6) continue;
      const [u, v] = this.uv(q);
      if (Math.abs(u - this.pan[0]) > hu / this.zoom + L.margin || Math.abs(v - this.pan[1]) > hv / this.zoom + L.margin) continue;
      const ground = pts[k + 4] & GROUND_BIT;
      const qb = ref === box ? q : toBox(box, pts[k], pts[k + 1], pts[k + 2]);
      const isIn = Math.abs(qb[0]) <= half[0] && Math.abs(qb[1]) <= half[1] && Math.abs(qb[2]) <= half[2];
      if (isIn && !ground) inside++;
      ctx.fillStyle = ground ? '#3c424c' : (isIn ? color : '#c9ced6');
      const [x, y] = this.toScreen(L, u, v);
      ctx.fillRect(x - 1, y - 1, 2.2, 2.2);
    }
    // The box: its face in this view's plane, in the reference frame.
    const face = this.kind === 'top' ? [[1, 1], [1, -1], [-1, -1], [-1, 1]] // (qx, qy)
      : [[-1, -1], [1, -1], [1, 1], [-1, 1]]; // side (qx, qz) / rear (qy, qz)
    const poly = face.map(([a, b]) => {
      let q;
      if (this.kind === 'top') q = [a * half[0], b * half[1], 0];
      else if (this.kind === 'side') q = [a * half[0], 0, b * half[2]];
      else q = [0, a * half[1], b * half[2]];
      const c = Math.cos(box.yaw), s = Math.sin(box.yaw);
      const wx = box.x + c * q[0] - s * q[1], wy = box.y + s * q[0] + c * q[1], wz = box.z + q[2];
      const qr = toBox(ref, wx, wy, wz);
      return this.toScreen(L, ...this.uv(qr));
    });
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    poly.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    ctx.closePath();
    ctx.stroke();
    // Front marker: top view the front edge (corners 0-1), side view the +qx edge (1-2).
    ctx.lineWidth = 3;
    ctx.beginPath();
    if (this.kind === 'top') { ctx.moveTo(...poly[0]); ctx.lineTo(...poly[1]); }
    if (this.kind === 'side') { ctx.moveTo(...poly[1]); ctx.lineTo(...poly[2]); }
    ctx.stroke();
    // Handles.
    ctx.fillStyle = color;
    for (const [hx, hy] of poly) ctx.fillRect(hx - 3, hy - 3, 6, 6);
    if (this.kind === 'top' && !this.drag) {
      const [x0, y0] = this.toScreen(L, -L.du / 2, L.dv / 2);
      const [x1] = this.toScreen(L, L.du / 2, -L.dv / 2);
      const [kx, ky] = this.knob(L);
      ctx.beginPath();
      ctx.arc(kx, ky, 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(kx, ky + 5); ctx.lineTo((x0 + x1) / 2, y0); ctx.stroke();
    }
    // Readout.
    ctx.fillStyle = '#c9ced6';
    ctx.font = '11px system-ui';
    const yawDeg = (box.yaw * 180 / Math.PI).toFixed(1);
    const dims = this.kind === 'top' ? `l ${size[0].toFixed(2)}  w ${size[1].toFixed(2)}  yaw ${yawDeg}°`
      : this.kind === 'side' ? `l ${size[0].toFixed(2)}  h ${size[2].toFixed(2)}  z ${(box.z - size[2] / 2).toFixed(2)}`
        : `w ${size[1].toFixed(2)}  h ${size[2].toFixed(2)}`;
    ctx.fillText(dims, 6, H - 6);
    if (this.kind === 'top') ctx.fillText(`${inside} pts in box`, W - 70, H - 6);
  }

  knob(L) {
    const [, y0] = this.toScreen(L, 0, L.dv / 2);
    const [x] = this.toScreen(L, 0, 0);
    return [x, y0 - 18];
  }

  // What the pointer is over: {type: 'knob' | 'edge' | 'move', su, sv}.
  hit(x, y) {
    const L = this.L;
    if (!L) return null;
    if (this.kind === 'top') {
      const [kx, ky] = this.knob(L);
      if (Math.hypot(x - kx, y - ky) <= 8) return { type: 'knob' };
    }
    const [x0, y0] = this.toScreen(L, -L.du / 2, L.dv / 2);
    const [x1, y1] = this.toScreen(L, L.du / 2, -L.dv / 2);
    const nearU = Math.abs(x - x0) <= EDGE_PX ? -1 : Math.abs(x - x1) <= EDGE_PX ? 1 : 0;
    const nearV = Math.abs(y - y0) <= EDGE_PX ? 1 : Math.abs(y - y1) <= EDGE_PX ? -1 : 0;
    const inU = x >= x0 - EDGE_PX && x <= x1 + EDGE_PX, inV = y >= y0 - EDGE_PX && y <= y1 + EDGE_PX;
    if ((nearU && inV) || (nearV && inU)) return { type: 'edge', su: inV ? nearU : 0, sv: inU ? nearV : 0 };
    if (x > x0 && x < x1 && y > y0 && y < y1) return { type: 'move' };
    return null;
  }

  _bind() {
    const c = this.canvas;
    c.addEventListener('wheel', e => {
      e.preventDefault();
      this.zoom = Math.min(20, Math.max(0.2, this.zoom * (e.deltaY < 0 ? 1.15 : 1 / 1.15)));
      this.draw();
    }, { passive: false });
    c.addEventListener('dblclick', () => { this.zoom = 1; this.pan = [0, 0]; this.draw(); });
    c.addEventListener('pointermove', e => {
      if (this.drag) return this._dragTo(e);
      const h = this.hit(e.offsetX, e.offsetY);
      c.style.cursor = !h ? 'default' : h.type === 'knob' ? 'grab' : h.type === 'move' ? 'move'
        : (h.su && h.sv) ? 'nwse-resize' : h.su ? 'ew-resize' : 'ns-resize';
    });
    c.addEventListener('pointerdown', e => {
      const sel = this.app.selectedBox();
      if (!sel || sel.locked || e.button !== 0) return;
      const h = this.hit(e.offsetX, e.offsetY);
      if (!h) return;
      c.setPointerCapture(e.pointerId);
      this.drag = { h, box0: { ...sel.box }, size0: [...sel.size], uv0: this.toUV(this.L, e.offsetX, e.offsetY), L: this.L, started: false };
    });
    const end = () => {
      if (!this.drag) return;
      const started = this.drag.started;
      this.drag = null;
      if (started) this.app.endLive();
      this.draw();
    };
    c.addEventListener('pointerup', end);
    c.addEventListener('pointercancel', end);
  }

  _dragTo(e) {
    const d = this.drag;
    const [mu, mv] = this.toUV(d.L, e.offsetX, e.offsetY);
    if (!d.started) {
      d.started = true;
      this.app.beginLive(d.h.type === 'knob' ? 'rotate box' : d.h.type === 'move' ? 'move box' : 'resize box');
    }
    const box = { ...d.box0 }, size = [...d.size0];
    const shift = [0, 0, 0]; // box-frame
    const { u, v } = this.map;
    if (d.h.type === 'knob') {
      // Knob is ahead of the front (+qx = +v): angle of the pointer in q.
      const qx = mv, qy = -mu;
      box.yaw = d.box0.yaw + Math.atan2(qy, qx);
    } else if (d.h.type === 'move') {
      shift[AXIS[u[0]]] += u[1] * (mu - d.uv0[0]);
      shift[AXIS[v[0]]] += v[1] * (mv - d.uv0[1]);
    } else {
      for (const [axisDef, sgn, m] of [[u, d.h.su, mu], [v, d.h.sv, mv]]) {
        if (!sgn) continue;
        const D = d.size0[axisDef[2]];
        const Dn = Math.max(0.1, sgn * m + D / 2);
        size[axisDef[2]] = Dn;
        shift[AXIS[axisDef[0]]] += axisDef[1] * sgn * (Dn - D) / 2;
      }
    }
    const [dx, dy] = boxDelta(d.box0.yaw, shift[0], shift[1]);
    box.x += dx; box.y += dy; box.z += shift[2];
    this.app.liveBox(this.app.selectedOid(), box, size);
  }
}
