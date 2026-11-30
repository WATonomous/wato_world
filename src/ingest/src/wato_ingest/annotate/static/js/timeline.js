// The chunk's frames as a strip: each frame's review state, the selected
// object's box in each frame, the current frame and a selected range.
// Click or drag to move through frames; shift-click to select a range (for
// "mark range done", "copy to range").

const FRAME_COLORS = {
  foreign: '#1b1e23', // owned by the neighbouring chunk: not labelled here
  nopose: '#000000',
  done: '#2e7d32',
  drafts: '#b58105',
  open: '#3b4757', // reviewed so far, not marked done
  empty: '#2a313b',
};
const BOX_COLORS = {
  draft: '#f9a825', accepted: '#43a047', edited: '#7ee081', interp: '#a5d6a7', rejected: '#e53935',
};

export class Timeline {
  constructor(app, canvas) {
    this.app = app;
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.range = null;
    this.cache = null;
    new ResizeObserver(() => this.draw()).observe(canvas);
    this._bind();
  }

  invalidate() { this.cache = null; }

  _frameColors() {
    if (this.cache) return this.cache;
    const L = this.app.labels;
    this.cache = this.app.meta.frames.map(f => {
      const sid = String(f.sweep_id);
      if (!f.pose_valid) return FRAME_COLORS.nopose;
      if (!f.owned) return FRAME_COLORS.foreign;
      const fr = L.frame(sid);
      if (fr.done) return FRAME_COLORS.done;
      const c = L.frameCounts(sid);
      if (c.draft) return FRAME_COLORS.drafts;
      return c.accepted + c.edited + c.interp ? FRAME_COLORS.open : FRAME_COLORS.empty;
    });
    return this.cache;
  }

  xOf(i, W) { return (i / this.app.meta.frames.length) * W; }
  iOf(x, W) { return Math.max(0, Math.min(this.app.meta.frames.length - 1, Math.floor((x / W) * this.app.meta.frames.length))); }

  draw() {
    const c = this.canvas, ctx = this.ctx;
    const dpr = window.devicePixelRatio || 1;
    const W = c.clientWidth, H = c.clientHeight;
    if (!W || !H) return;
    if (c.width !== Math.round(W * dpr) || c.height !== Math.round(H * dpr)) {
      c.width = Math.round(W * dpr); c.height = Math.round(H * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = '#15181d';
    ctx.fillRect(0, 0, W, H);
    const frames = this.app.meta.frames;
    const n = frames.length;
    const cw = W / n;
    const colors = this._frameColors();
    for (let i = 0; i < n; i++) {
      ctx.fillStyle = colors[i];
      ctx.fillRect(this.xOf(i, W), 4, Math.max(cw, 1), 16);
    }
    // The selected object's boxes.
    const oid = this.app.selectedOid();
    ctx.fillStyle = '#0f1216';
    ctx.fillRect(0, 23, W, 12);
    if (oid) {
      for (const [k, , b] of this.app.labels.objectBoxes(oid)) {
        ctx.fillStyle = BOX_COLORS[b.status];
        ctx.fillRect(this.xOf(k, W), 24, Math.max(cw, 1.5), 10);
      }
    }
    // Range.
    if (this.range) {
      const [a, b] = [Math.min(...this.range), Math.max(...this.range)];
      ctx.fillStyle = 'rgba(79,140,255,0.25)';
      ctx.fillRect(this.xOf(a, W), 0, this.xOf(b + 1, W) - this.xOf(a, W), 36);
      ctx.strokeStyle = '#4f8cff';
      ctx.strokeRect(this.xOf(a, W) + 0.5, 0.5, this.xOf(b + 1, W) - this.xOf(a, W) - 1, 35);
    }
    // Seconds ticks.
    ctx.fillStyle = '#6b7380';
    ctx.font = '10px system-ui';
    const tEnd = frames[n - 1].t_rel;
    const step = tEnd > 120 ? 10 : 5;
    for (let t = 0; t <= tEnd; t += step) {
      const i = frames.findIndex(f => f.t_rel >= t);
      if (i < 0) break;
      const x = this.xOf(i, W);
      ctx.fillRect(x, 36, 1, 4);
      ctx.fillText(`${t}s`, x + 2, 48);
    }
    // Cursor.
    const x = this.xOf(this.app.frameIdx, W) + cw / 2;
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(x - 1, 0, 2, 38);
  }

  _bind() {
    const c = this.canvas;
    c.addEventListener('pointerdown', e => {
      const i = this.iOf(e.offsetX, c.clientWidth);
      if (e.shiftKey) {
        this.range = [this.range ? this.range[0] : this.app.frameIdx, i];
        this.app.onRangeChanged();
        this.draw();
        return;
      }
      this.scrub = true;
      c.setPointerCapture(e.pointerId);
      this.app.setFrame(i);
    });
    c.addEventListener('pointermove', e => {
      if (!this.scrub) return;
      const i = this.iOf(e.offsetX, c.clientWidth);
      if (i !== this.app.frameIdx) this.app.setFrame(i);
    });
    c.addEventListener('pointerup', () => { this.scrub = false; });
  }

  clearRange() { this.range = null; this.app.onRangeChanged(); this.draw(); }
}
