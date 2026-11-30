// The frame's camera images with every box projected: a thumbnail per camera
// and one large view (wheel zoom, drag pan, double-click fit; click a box to
// select it). Each image is projected with the ego pose at its own time, as
// the pipeline does; images were taken up to ~50 ms from the LiDAR frame, so
// a fast mover's box can sit slightly off it. Optionally the frame's LiDAR
// points are drawn on the large view, coloured by depth, to check alignment.

import { EDGES, FRONT_X, Projector, STRIDE, GROUND_BIT, corners, ramp } from './geometry.js';

// Thumbnails come scaled down by the server (THUMB_W wide). Nothing is
// requested until a frame has been on screen IMAGE_DWELL_MS (holding a key
// through frames loads no images); the large view shows the thumbnail and
// swaps in the full image after FULL_DELAY_MS.
const THUMB_W = 320;
const IMAGE_DWELL_MS = 60;
const FULL_DELAY_MS = 150;
const thumbUrl = im => `${im.url}?w=${THUMB_W}`;

// Images fetched with fetch() so a load for a frame left behind can be
// cancelled (an <img> can't, and those piled up ahead of the frame on show),
// decoded off the main thread, kept per kind (a full image is ~5 MB decoded).
const LIMITS = { thumb: 200, full: 12 };

class ImageStore {
  constructor() { this.kinds = { thumb: new Map(), full: new Map() }; this.inflight = new Map(); }

  peek(url, kind) {
    const m = this.kinds[kind];
    const b = m.get(url);
    if (b) { m.delete(url); m.set(url, b); }
    return b || null;
  }

  // Fetch url for frame tag unless it is here or on its way.
  load(url, kind, tag, onload) {
    if (this.kinds[kind].has(url)) return;
    const f = this.inflight.get(url);
    if (f) { f.tags.add(tag); if (onload) f.waiters.push(onload); return; }
    const entry = { ctl: new AbortController(), tags: new Set([tag]), waiters: onload ? [onload] : [] };
    this.inflight.set(url, entry);
    fetch(url, { signal: entry.ctl.signal })
      .then(r => { if (!r.ok) throw new Error(`${r.status}`); return r.blob(); })
      .then(b => createImageBitmap(b))
      .then(bmp => {
        if (this.inflight.get(url) !== entry) { bmp.close(); return; }
        this.inflight.delete(url);
        const m = this.kinds[kind];
        m.set(url, bmp);
        while (m.size > LIMITS[kind]) {
          const [k, old] = m.entries().next().value;
          old.close();
          m.delete(k);
        }
        entry.waiters.forEach(fn => fn());
      })
      .catch(() => { if (this.inflight.get(url) === entry) this.inflight.delete(url); });
  }

  // Cancel loads none of whose frames are in keep.
  cancelExcept(keep) {
    for (const [url, e] of this.inflight) {
      if (![...e.tags].some(t => keep.has(t))) { e.ctl.abort(); this.inflight.delete(url); }
    }
  }
}

export class CameraPanel {
  constructor(app, mainCanvas, strip) {
    this.app = app;
    this.canvas = mainCanvas;
    this.ctx = mainCanvas.getContext('2d');
    this.strip = strip;
    this.camId = null;
    this.auto = true;
    this.view = { s: 1, ox: 0, oy: 0, fit: true };
    this.thumbs = new Map();
    this.cams = new Map(app.meta.cameras.map(c => [c.cam_id, c]));
    for (const cam of app.meta.cameras) {
      const d = document.createElement('div');
      d.className = 'thumb';
      const c = document.createElement('canvas');
      const label = document.createElement('span');
      label.textContent = cam.cam_id;
      d.append(c, label);
      d.addEventListener('click', () => { this.auto = false; this.setCamera(cam.cam_id); this.app.updateCameraButtons(); });
      strip.appendChild(d);
      this.thumbs.set(cam.cam_id, { div: d, canvas: c });
    }
    this.camId = app.meta.cameras[0]?.cam_id || null;
    this.store = new ImageStore();
    this.frame = -1;
    new ResizeObserver(() => this.draw()).observe(mainCanvas);
    new ResizeObserver(() => this.drawThumbs()).observe(strip);
    this._bind();
  }

  setCamera(id) {
    if (this.camId !== id) this.view = { s: 1, ox: 0, oy: 0, fit: true };
    this.camId = id;
    for (const [k, t] of this.thumbs) t.div.classList.toggle('active', k === id);
    this._loadFull(0);
    this.draw();
  }

  // Frame `frame`'s images: [{cam_id, url, world_T_ego, dt_ms}].
  setImages(images, frame) {
    this.images = new Map((images || []).map(im => [im.cam_id, im]));
    this.frame = frame;
    this.projectors = new Map();
    for (const im of images || []) {
      const cam = this.cams.get(im.cam_id);
      if (cam && im.world_T_ego) this.projectors.set(im.cam_id, new Projector(cam, im.world_T_ego));
    }
    this.store.cancelExcept(new Set([frame, frame + 1, frame + 2]));
    clearTimeout(this.thumbTimer);
    const missing = [...this.images.values()].filter(im => !this.store.peek(thumbUrl(im), 'thumb'));
    if (missing.length) {
      this.thumbTimer = setTimeout(() => {
        if (this.frame !== frame) return;
        for (const im of missing) this.store.load(thumbUrl(im), 'thumb', frame, () => this.requestDraw());
      }, IMAGE_DWELL_MS);
    }
    this._loadFull(FULL_DELAY_MS);
    this.redraw();
  }

  // Fetch the large view's full image once the frame stays put for delay ms.
  _loadFull(delay) {
    clearTimeout(this.fullTimer);
    const im = this.images?.get(this.camId);
    if (!im) return;
    const frame = this.frame;
    const go = () => {
      if (this.frame === frame) this.store.load(im.url, 'full', frame, () => this.requestDraw());
    };
    if (delay) this.fullTimer = setTimeout(go, delay); else go();
  }

  // Warm the cache with a coming frame's thumbnails (and its full image for
  // the camera on show).
  prefetch(images, frame, withFull) {
    for (const im of images || []) {
      this.store.load(thumbUrl(im), 'thumb', frame);
      if (withFull && im.cam_id === this.camId) this.store.load(im.url, 'full', frame);
    }
  }

  requestDraw() {
    if (this._drawQueued) return;
    this._drawQueued = true;
    requestAnimationFrame(() => { this._drawQueued = false; this.redraw(); });
  }

  redraw() { this.draw(); this.drawThumbs(); }

  // The camera that sees the box largest.
  bestCamera(box, size) {
    let best = null, area = 0;
    for (const [id, p] of this.projectors || []) {
      const r = p.rect(box, size);
      if (!r) continue;
      const a = (r[2] - r[0]) * (r[3] - r[1]);
      if (a > area) { area = a; best = id; }
    }
    return best;
  }

  followSelection() {
    if (!this.auto) return;
    const sel = this.app.selectedBox() || this.app.selectedSuggestion();
    if (!sel) return;
    const id = this.bestCamera(sel.box, sel.size);
    if (id && id !== this.camId) this.setCamera(id);
  }

  _fit(W, H, iw, ih) {
    const s = Math.min(W / iw, H / ih);
    return { s, ox: (W - iw * s) / 2, oy: (H - ih * s) / 2, fit: true };
  }

  _drawBoxes(ctx, proj, T, thin) {
    const items = this.app.overlayItems();
    for (const it of items) {
      const sel = it.selected;
      if (thin && it.kind === 'sugg') continue;
      ctx.strokeStyle = sel ? '#ffffff' : (it.status === 'rejected' ? '#e53935' : it.color);
      ctx.lineWidth = thin ? (sel ? 2 : 1) : (sel ? 2.5 : 1.4);
      ctx.setLineDash(it.kind === 'sugg' || it.status === 'draft' || it.status === 'rejected' ? [5, 4] : []);
      const cs = corners(it.box, it.size);
      const edges = it.cls === 'ignore_region' ? EDGES : EDGES.concat(FRONT_X);
      ctx.beginPath();
      for (const [a, b] of edges) {
        const line = proj.segment(cs[a], cs[b], thin ? 4 : 10);
        if (!line) continue;
        line.forEach(([u, v], i) => {
          const x = T.ox + u * T.s, y = T.oy + v * T.s;
          if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y);
        });
      }
      ctx.stroke();
      if (!thin && (sel || this.app.settings.showLabels) && it.kind !== 'sugg') {
        const r = proj.rect(it.box, it.size);
        if (r) {
          ctx.setLineDash([]);
          ctx.font = '12px system-ui';
          ctx.fillStyle = sel ? '#ffffff' : it.color;
          ctx.fillText(it.label, T.ox + r[0] * T.s + 2, T.oy + r[1] * T.s - 3);
        }
      }
    }
    ctx.setLineDash([]);
  }

  _drawLidar(ctx, proj, T) {
    const pts = this.app.points;
    if (!pts) return;
    const n = pts.length / STRIDE;
    const W = proj.width, H = proj.height;
    for (let i = 0; i < n; i++) {
      const k = i * STRIDE;
      if (pts[k + 4] & GROUND_BIT && !this.app.settings.lidarGround) continue;
      const uv = proj.project(pts[k], pts[k + 1], pts[k + 2]);
      if (!uv || uv[0] < 0 || uv[1] < 0 || uv[0] >= W || uv[1] >= H) continue;
      const [r, g, b] = ramp(Math.min(1, uv[2] / 50));
      ctx.fillStyle = `rgb(${(r * 255) | 0},${(g * 255) | 0},${(b * 255) | 0})`;
      ctx.fillRect(T.ox + uv[0] * T.s - 1, T.oy + uv[1] * T.s - 1, 2, 2);
    }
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
    ctx.fillStyle = '#000';
    ctx.fillRect(0, 0, W, H);
    const title = document.getElementById('camera-main-title');
    const im = this.images?.get(this.camId);
    if (!im) { title.textContent = this.camId ? `${this.camId}: no image in this frame` : 'no cameras'; return; }
    // The full image when it is here, else the thumbnail (never another frame's).
    const bmp = this.store.peek(im.url, 'full') || this.store.peek(thumbUrl(im), 'thumb');
    const cam = this.cams.get(this.camId);
    const iw = cam.width || 1, ih = cam.height || 1;
    if (this.view.fit) this.view = this._fit(W, H, iw, ih);
    const T = this.view;
    if (bmp) ctx.drawImage(bmp, T.ox, T.oy, iw * T.s, ih * T.s);
    const proj = this.projectors.get(this.camId);
    title.textContent = `${this.camId}  ·  ${im.dt_ms >= 0 ? '+' : ''}${im.dt_ms.toFixed(0)} ms from the LiDAR`
      + (proj ? '' : '  ·  no pose at this image: boxes not drawn');
    if (!proj) return;
    ctx.save();
    ctx.beginPath();
    ctx.rect(T.ox, T.oy, iw * T.s, ih * T.s);
    ctx.clip(); // nothing past the image's edges
    if (this.app.settings.lidarOnImage) this._drawLidar(ctx, proj, T);
    this._drawBoxes(ctx, proj, T, false);
    ctx.restore();
  }

  drawThumbs() {
    for (const [id, t] of this.thumbs) {
      const c = t.canvas, ctx = c.getContext('2d');
      const W = c.clientWidth, H = c.clientHeight;
      if (!W || !H) continue;
      if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
      ctx.fillStyle = '#000';
      ctx.fillRect(0, 0, W, H);
      const im = this.images?.get(id);
      if (!im) continue;
      const bmp = this.store.peek(thumbUrl(im), 'thumb');
      const cam = this.cams.get(id);
      const iw = cam.width || 1, ih = cam.height || 1;
      const T = this._fit(W, H, iw, ih);
      if (bmp) ctx.drawImage(bmp, T.ox, T.oy, iw * T.s, ih * T.s);
      const proj = this.projectors.get(id);
      if (!proj) continue;
      ctx.save();
      ctx.beginPath();
      ctx.rect(T.ox, T.oy, iw * T.s, ih * T.s);
      ctx.clip();
      this._drawBoxes(ctx, proj, T, true);
      ctx.restore();
    }
  }

  _bind() {
    const c = this.canvas;
    c.addEventListener('wheel', e => {
      e.preventDefault();
      const f = e.deltaY < 0 ? 1.2 : 1 / 1.2;
      const v = this.view;
      const s = Math.min(40, Math.max(0.05, v.s * f));
      const k = s / v.s;
      this.view = { s, ox: e.offsetX - (e.offsetX - v.ox) * k, oy: e.offsetY - (e.offsetY - v.oy) * k, fit: false };
      this.draw();
    }, { passive: false });
    c.addEventListener('dblclick', () => { this.view.fit = true; this.draw(); });
    c.addEventListener('pointerdown', e => {
      this.down = { x: e.offsetX, y: e.offsetY, ox: this.view.ox, oy: this.view.oy };
      c.setPointerCapture(e.pointerId);
    });
    c.addEventListener('pointermove', e => {
      if (!this.down) return;
      const dx = e.offsetX - this.down.x, dy = e.offsetY - this.down.y;
      if (Math.hypot(dx, dy) < 3 && !this.down.panning) return;
      this.down.panning = true;
      this.view = { ...this.view, ox: this.down.ox + dx, oy: this.down.oy + dy, fit: false };
      this.draw();
    });
    c.addEventListener('pointerup', e => {
      const d = this.down;
      this.down = null;
      if (!d || d.panning) return;
      this.clickAt(e.offsetX, e.offsetY);
    });
  }

  // Select the smallest box whose projection holds the click.
  clickAt(x, y) {
    const proj = this.projectors?.get(this.camId);
    if (!proj) return;
    const T = this.view;
    const u = (x - T.ox) / T.s, v = (y - T.oy) / T.s;
    let best = null, area = Infinity;
    for (const it of this.app.overlayItems()) {
      const r = proj.rect(it.box, it.size);
      if (!r || u < r[0] || u > r[2] || v < r[1] || v > r[3]) continue;
      const a = (r[2] - r[0]) * (r[3] - r[1]) * (it.kind === 'sugg' ? 4 : 1);
      if (a < area) { area = a; best = it; }
    }
    if (best) this.app.select(best.kind === 'sugg' ? { sugg: best.sugId } : { oid: best.oid });
  }
}
