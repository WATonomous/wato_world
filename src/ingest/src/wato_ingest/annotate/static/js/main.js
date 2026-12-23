// The annotator app: loads the chunk, wires the views to the label model,
// handles the keyboard, autosaves, and follows everyone else's changes.
// Every server path is relative: the page may be served under a prefix.

import { LabelModel, DRAFT, REJECTED, REVIEWED } from './labels.js';
import { MainView } from './scene.js';
import { SubView } from './subviews.js';
import { CameraPanel } from './cameras.js';
import { Timeline } from './timeline.js';
import * as geo from './geometry.js';
import * as ui from './panels.js';

const SETTINGS_KEY = 'wato-annotator-settings';
const DEFAULT_SETTINGS = {
  colorMode: 'height', pointSize: 2, inBoxColor: true, dimGround: true, accumulate: 0,
  frameMode: 'ego', showLabels: true, showRejected: false,
  showSuggestions: true, showDetector: true, detScore: 0.3, showProposals: true,
  lidarOnImage: false, lidarGround: false, playSpeed: 1,
};
const PREFETCH_AHEAD = 3;
const SYNC_EVERY_MS = 2000;
const IDS_LOW = 8;
const MIN_CARRY_POINTS = 3;
const MOVE_STEP = 0.05;
const TURN_STEP = 0.5 * geo.DEG;
const SAVE_EVERY_MS = 800;

function loadSettings() {
  try {
    return { ...DEFAULT_SETTINGS, ...JSON.parse(localStorage.getItem(SETTINGS_KEY) || '{}') };
  } catch { return { ...DEFAULT_SETTINGS }; }
}

async function api(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) {
    let msg = `${r.status}`;
    try { msg = (await r.json()).error || msg; } catch { /* not JSON */ }
    const e = new Error(msg);
    e.status = r.status;
    throw e;
  }
  return r;
}

// Whatever reads or changes labels names the clip this page was opened on
// (meta.clip): the server refuses it (409) once it serves another one.
let clip = '';
const ofClip = path => `${path}${path.includes('?') ? '&' : '?'}clip=${encodeURIComponent(clip)}`;

// The server's packed points (ChunkData.points: float32 offset, uint32 N,
// int16 centimetres, uint8 intensity, uint8 flags), starting at byte `at`,
// → Float32 rows of STRIDE.
function unpackPoints(buf, at) {
  const head = new Float32Array(buf, at, 3);
  const n = new Uint32Array(buf, at + 12, 1)[0];
  const q = new Int16Array(buf, at + 16, 3 * n);
  const inten = new Uint8Array(buf, at + 16 + 6 * n, n);
  const flags = new Uint8Array(buf, at + 16 + 7 * n, n);
  const out = new Float32Array(n * geo.STRIDE);
  for (let i = 0; i < n; i++) {
    const o = i * geo.STRIDE;
    out[o] = head[0] + q[3 * i] * 0.01;
    out[o + 1] = head[1] + q[3 * i + 1] * 0.01;
    out[o + 2] = head[2] + q[3 * i + 2] * 0.01;
    out[o + 3] = inten[i];
    out[o + 4] = flags[i];
  }
  return out;
}

// Frames' points, image lists and suggestions, fetched once and kept (LRU).
// Loads nobody needs any more (frames scrolled past) are cancelled, so over a
// slow tunnel the current frame isn't queued behind them.
class Frames {
  constructor(n, version) { this.n = n; this.version = version; this.cache = new Map(); this.pending = new Map(); }
  peek(i) {
    const v = this.cache.get(i);
    if (v) { this.cache.delete(i); this.cache.set(i, v); }
    return v;
  }
  get(i) {
    if (this.cache.has(i)) return Promise.resolve(this.peek(i));
    if (this.pending.has(i)) return this.pending.get(i).promise;
    const ctl = new AbortController();
    // One request a frame (ChunkData.frame_bundle): uint32 JSON length, the
    // JSON {images, suggestions}, the packed points.
    const promise = api(`api/frame/${this.version}/${i}`, { signal: ctl.signal }).then(r => r.arrayBuffer()).then(buf => {
      const len = new Uint32Array(buf, 0, 1)[0];
      const { images, suggestions } = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, len)));
      const v = { points: unpackPoints(buf, 4 + len), images, suggestions };
      this.cache.set(i, v);
      while (this.cache.size > 80) this.cache.delete(this.cache.keys().next().value);
      this.pending.delete(i);
      return v;
    }).catch(e => { if (this.pending.get(i)?.ctl === ctl) this.pending.delete(i); throw e; });
    this.pending.set(i, { promise, ctl });
    return promise;
  }
  // Cancel every load of a frame not in keep.
  cancelExcept(keep) {
    for (const [i, p] of this.pending) {
      if (!keep.has(i)) { p.ctl.abort(); this.pending.delete(i); }
    }
  }
}

class App {
  constructor(meta, store, me) {
    this.meta = meta;
    this.me = me;
    this.labels = new LabelModel(store, meta, me);
    this.labels.onIdsLow = n => { if (n < IDS_LOW) this._moreIds(); };
    this.classes = new Map(meta.classes.map(c => [c.name, c]));
    this.settings = loadSettings();
    this.frames = new Frames(meta.frames.length, meta.version);
    this.frameIdx = 0;
    this.sel = null;
    this.listTab = 'all';
    this.listOrder = [];
    this.visScope = 'frame';
    this.newClass = 'car';
    this.createMode = false;
    this.points = null;
    this.suggestions = [];
    this.lastEgo = null;
    this.frameToken = 0;
    this.adoptClass = null;

    this.view = new MainView(this, document.getElementById('main-view'));
    this.subviews = ['top', 'side', 'rear'].map(k => new SubView(this, document.getElementById(`sv-${k}`), k));
    this.cameras = new CameraPanel(this, document.getElementById('camera-main'), document.getElementById('camera-strip'));
    this.timeline = new Timeline(this, document.getElementById('timeline'));
    this.labels.onChange(info => {
      this.timeline.invalidate();
      // Someone else's change doesn't rebuild the inspector under a field
      // being typed in.
      if (info.remote && document.getElementById('inspector').contains(document.activeElement)) {
        this.refreshViews();
        ui.renderObjectList(this);
        this.timeline.draw();
        this.updateHeader();
      } else this.refreshAll();
    });
    this._bindUi();
    this._bindKeys();
    this._startSaver();
    this._startSync();
    if (me.login) {
      const chip = document.getElementById('user-chip');
      chip.hidden = false;
      chip.textContent = `${me.user} · ${me.role}`;
      document.getElementById('btn-export').hidden = true;
    }
    document.getElementById('scene-name').textContent = `${meta.bag_id} · chunk ${meta.chunk_id}`;
    document.getElementById('frame-count').textContent = `/ ${meta.frames.length - 1}`;
    this.updateCameraButtons();
  }

  // ----------------------------------------------------------- state
  get sid() { return this.labels.sids[this.frameIdx]; }
  get frameMeta() { return this.meta.frames[this.frameIdx]; }
  get ego() {
    const e = this.frameMeta.ego;
    return e ? { x: e[0], y: e[1], z: e[2], yaw: e[3] } : this.lastEgo;
  }
  color(name) { return this.classes.get(name)?.color || '#90a4ae'; }
  // Boxes in this frame can change: the chunk's own frame, and (for
  // annotators) not yet reviewed.
  editable() { return this.labels.writable(this.sid); }
  // Several people label this chunk (a login in front of the server).
  shared() { return this.me.login; }
  frameLockReason() {
    const f = this.frameMeta;
    return !f.pose_valid ? 'No trusted ego pose at this frame: it is not labelled.'
      : !this.labels.owned(this.sid) ? 'This frame belongs to the neighbouring chunk (each instant is labelled in the chunk that owns it). Label it there.'
        : 'This frame is done (reviewed): a reviewer has to reopen it before its boxes change.';
  }
  selectedOid() { return this.sel?.oid ?? null; }

  selectedBox() {
    const oid = this.selectedOid();
    if (!oid) return null;
    const b = this.labels.box(this.sid, oid), o = this.labels.object(oid);
    if (!b || !o) return null;
    return {
      box: b, size: o.size, color: this.color(o.cls_name),
      locked: b.status === REJECTED || !this.editable() || !!this.labels.lockReason(oid, this.sid),
    };
  }

  selectedSuggestion() {
    if (!this.sel?.sugg) return null;
    return this.suggestionItems().find(s => s.sugId === this.sel.sugg) || null;
  }

  pointsInSelected() {
    const s = this.selectedBox();
    return s && this.points ? geo.pointsIn(this.points, s.box, s.size).length : '';
  }

  // ------------------------------------------------------ view items
  boxItems() {
    const out = [];
    const selOid = this.selectedOid();
    for (const [oid, b] of this.labels.frameBoxes(this.sid)) {
      // Rejected boxes are gone as far as the labels go: drawn only when asked
      // for (View ▾, or the list's Rejected tab).
      if (b.status === REJECTED && !this.settings.showRejected && this.listTab !== 'rejected') continue;
      const o = this.labels.object(oid);
      if (!o) continue;
      out.push({
        key: `b${oid}`, kind: 'box', oid, box: b, size: o.size, color: this.color(o.cls_name),
        status: b.status, cls: o.cls_name, selected: oid === selOid,
        label: `${oid} ${o.cls_name}${b.unsure ? ' ?' : ''}${b.status === DRAFT ? ' ·draft' : ''}`,
      });
    }
    return out;
  }

  visibleBoxes() { return this.boxItems(); }

  // Detector boxes and fused proposals no box in this frame covers.
  suggestionItems() {
    const s = this.settings;
    if (!s.showSuggestions) return [];
    const dismissed = this.labels.dismissed.get(this.sid) || new Set();
    const boxes = [...this.labels.frameBoxes(this.sid)].map(([oid, b]) => [b, this.labels.object(oid)?.size]).filter(x => x[1]);
    const out = [];
    for (const sg of this.suggestions || []) {
      if (dismissed.has(sg.id)) continue;
      if (sg.kind === 'detector' && (!s.showDetector || sg.score < s.detScore)) continue;
      if (sg.kind === 'proposal' && !s.showProposals) continue;
      const c = sg.box;
      const covered = boxes.some(([b, size]) => geo.insideBev(b, size, c.x, c.y, 0.5)
        || geo.insideBev(c, [c.l, c.w], b.x, b.y, 0.3) || Math.hypot(b.x - c.x, b.y - c.y) < 1.0);
      if (covered) continue;
      if (out.some(o => Math.hypot(o.box.x - c.x, o.box.y - c.y) < 1.0)) continue; // one per place
      out.push({
        key: `s${sg.id}`, kind: 'sugg', sugId: sg.id, src: sg,
        box: { x: c.x, y: c.y, z: c.z, yaw: c.yaw }, size: [c.l, c.w, c.h], color: '#ce93d8',
        status: 'sugg', cls: sg.cls, selected: this.sel?.sugg === sg.id,
        label: `? ${sg.cls || ''} ${sg.kind === 'detector' ? sg.score.toFixed(2) : ''}`,
      });
    }
    return out;
  }

  overlayItems() { return [...this.boxItems(), ...this.suggestionItems()]; }

  adoptClassFor(src) {
    if (this.adoptClass) return this.adoptClass;
    return this.classes.has(src.cls) ? src.cls : (src.cls ? 'other' : 'car');
  }

  // ---------------------------------------------------------- frames
  async setFrame(i) {
    i = Math.max(0, Math.min(this.meta.frames.length - 1, i));
    if (this.labels.tx) this.endLive();
    this.frameIdx = i;
    if (this.sel?.sugg) this.sel = null;
    const token = ++this.frameToken;
    this.frames.cancelExcept(this._window(i));
    this.updateHeader();
    this.timeline.draw();
    let fd = this.frames.peek(i);
    const loading = document.getElementById('loading');
    loading.hidden = !!fd;
    if (!fd) {
      try { fd = await this.frames.get(i); } catch (e) {
        if (token === this.frameToken && e.name !== 'AbortError') ui.toast(`frame ${i}: ${e.message}`, true);
        return;
      }
      if (token !== this.frameToken) return;
      loading.hidden = true;
    }
    this.points = fd.points;
    this.suggestions = fd.suggestions;
    if (this.frameMeta.ego) this.lastEgo = this.ego;
    this.view.setFrame(fd.points, this.ego || { x: 0, y: 0, z: 0, yaw: 0 }, this._neighbours(i));
    this.cameras.setImages(fd.images, i);
    this.cameras.followSelection();
    this.refreshAll();
    this._prefetch(i, token);
  }

  // The frames worth having around frame i: the next few, the previous one,
  // and the accumulation window.
  _window(i) {
    const acc = this.settings.accumulate | 0;
    const keep = new Set();
    for (let d = -Math.max(1, acc); d <= Math.max(PREFETCH_AHEAD, acc); d++) keep.add(i + d);
    return keep;
  }

  // Load the window one frame at a time, nearest first, after the current
  // frame; stop as soon as the user moves on. The next two frames' camera
  // thumbnails (and the next one's main image) come along, so stepping
  // forward doesn't wait for images.
  async _prefetch(i, token) {
    const acc = this.settings.accumulate | 0;
    const order = [];
    for (let d = 1; d <= Math.max(PREFETCH_AHEAD, acc); d++) order.push(i + d);
    for (let d = 1; d <= Math.max(1, acc); d++) order.push(i - d);
    for (const k of order) {
      if (token !== this.frameToken) return;
      if (k < 0 || k >= this.meta.frames.length) continue;
      let fd;
      try { fd = await this.frames.get(k); } catch { return; }
      if (token !== this.frameToken) return;
      if (k === i + 1 || k === i + 2) this.cameras.prefetch(fd.images, k, k === i + 1);
    }
  }

  _neighbours(i) {
    const k = this.settings.accumulate | 0;
    const out = [];
    for (let d = -k; d <= k; d++) {
      if (!d) continue;
      const fd = this.frames.peek(i + d);
      if (fd) out.push(fd.points);
      else if (i + d >= 0 && i + d < this.meta.frames.length) {
        this.frames.get(i + d).then(() => { if (this.frameIdx === i) this._reaccumulate(); }).catch(() => {});
      }
    }
    return out;
  }

  _reaccumulate() {
    clearTimeout(this._reaccTimer);
    this._reaccTimer = setTimeout(() => this.view.setFrame(this.points, this.ego, this._neighbours(this.frameIdx)), 120);
  }

  step(d) { return this.setFrame(this.frameIdx + d); }

  nextToReview(dir = 1) {
    const n = this.meta.frames.length;
    for (let i = this.frameIdx + dir; i >= 0 && i < n; i += dir) {
      const sid = this.labels.sids[i];
      const f = this.labels.frame(sid);
      if (f.owned && (!f.done || this.labels.frameCounts(sid).draft)) return this.setFrame(i);
    }
    ui.toast('nothing left to review that way');
    return null;
  }

  firstOwned(last = false) {
    const idx = this.meta.frames.map((f, i) => (f.owned ? i : -1)).filter(i => i >= 0);
    if (idx.length) this.setFrame(last ? idx.at(-1) : idx[0]);
  }

  // --------------------------------------------------------- refresh
  refreshViews() {
    if (this._viewsQueued) return;
    this._viewsQueued = true;
    requestAnimationFrame(() => {
      this._viewsQueued = false;
      this.view.setBoxes(this.overlayItems());
      this.view.recolor();
      this.subviews.forEach(s => s.draw());
      this.cameras.redraw();
    });
  }

  refreshAll() {
    this.refreshViews();
    ui.renderObjectList(this);
    ui.renderInspector(this);
    this.timeline.draw();
    this.updateHeader();
  }

  updateHeader() {
    const f = this.frameMeta, L = this.labels;
    const input = document.getElementById('frame-input');
    if (document.activeElement !== input) input.value = this.frameIdx;
    document.getElementById('frame-time').textContent = `${f.t_rel.toFixed(2)} s`;
    const chip = document.getElementById('frame-state');
    const fr = L.frame(this.sid);
    const c = L.frameCounts(this.sid);
    if (!f.pose_valid) { chip.textContent = 'no pose'; chip.className = 'chip bad'; }
    else if (!f.owned) { chip.textContent = 'neighbour chunk'; chip.className = 'chip'; }
    else if (fr.done) { chip.textContent = 'done'; chip.className = 'chip ok'; }
    else { chip.textContent = c.draft ? `${c.draft} drafts` : 'open'; chip.className = c.draft ? 'chip warn' : 'chip'; }
    const p = L.progress();
    document.getElementById('progress').textContent = `${p.done}/${p.owned} done · ${p.drafts} drafts left`;
    document.getElementById('btn-undo').disabled = !L.undoStack.length;
    document.getElementById('btn-redo').disabled = !L.redoStack.length;
    document.getElementById('btn-view').textContent = this.view.mode === 'bev' ? '3D' : 'BEV';
    const banner = document.getElementById('mode-banner');
    banner.hidden = !this.createMode;
    banner.textContent = `New ${this.newClass}: click a point of the object (1–9, 0 = class · Esc cancels)`;
    document.getElementById('btn-new').classList.toggle('active', this.createMode);
  }

  updateCameraButtons() {
    document.getElementById('btn-cam-auto').classList.toggle('active', this.cameras.auto);
    document.getElementById('btn-cam-lidar').classList.toggle('active', !!this.settings.lidarOnImage);
  }

  onRangeChanged() { ui.renderInspector(this); }

  // -------------------------------------------------------- selection
  select(sel) {
    this.sel = sel;
    this.adoptClass = null;
    if (sel) this.cameras.followSelection();
    this.refreshAll();
  }

  cycleSelection(dir) {
    const order = this.listOrder;
    if (!order.length) return;
    const cur = order.findIndex(s => (s.oid && s.oid === this.sel?.oid) || (s.sugg && s.sugg === this.sel?.sugg));
    const next = order[(cur + dir + order.length) % order.length];
    this.select(next);
  }

  // ------------------------------------------------------- live edits
  beginLive(label) {
    const s = this.selectedBox();
    if (!this.editable() || !s || s.locked) return;
    this.labels.begin(label);
  }

  liveBox(oid, box, size) {
    if (!this.labels.tx) return;
    const b = this.labels.box(this.sid, oid);
    if (!b) return;
    this.labels.setBox(this.sid, oid, { ...b, x: box.x, y: box.y, z: box.z, yaw: geo.wrapAngle(box.yaw), status: 'edited' });
    if (size) {
      const o = this.labels.object(oid);
      this.labels.setObject(oid, { ...o, size: size.map(v => Math.max(0.05, v)) });
    }
    this.refreshViews();
  }

  endLive() { this.labels.commit(); }

  // One undoable change to the selected box (fn(box, size) → {box?, size?}).
  editSelected(label, fn) {
    const oid = this.selectedOid();
    const s = this.selectedBox();
    if (!oid) return;
    if (!s) { ui.toast('not boxed in this frame — H adds it'); return; }
    if (s.locked) {
      const why = !this.editable() ? this.frameLockReason()
        : this.labels.lockReason(oid, this.sid) || 'rejected box: restore it first';
      ui.toast(why, true);
      return;
    }
    const r = fn(s.box, s.size);
    if (!r) { ui.toast('too few points there', true); return; }
    this.labels.run(label, () => {
      if (r.box) this.labels.editBox(this.sid, oid, { x: r.box.x, y: r.box.y, z: r.box.z, yaw: geo.wrapAngle(r.box.yaw) });
      if (r.size) this.labels.setObjectFields(oid, { size: r.size.map(v => Math.max(0.05, v)) });
    });
  }

  nudge(dqx, dqy, dz = 0, dyaw = 0) {
    this.editSelected('nudge box', box => {
      const [dx, dy] = geo.boxDelta(box.yaw, dqx, dqy);
      return { box: { ...box, x: box.x + dx, y: box.y + dy, z: box.z + dz, yaw: box.yaw + dyaw } };
    });
  }

  // ------------------------------------------------------- creating
  setCreateMode(on, cls) {
    if (on && !this.editable()) { ui.toast(this.frameLockReason(), true); return; }
    this.createMode = on;
    if (cls) this.newClass = cls;
    this.updateHeader();
  }

  createAt(p, cls = this.newClass) {
    if (!this.editable()) { ui.toast(this.frameLockReason(), true); return; }
    const prior = this.classes.get(cls).size;
    const ego = this.ego;
    let res;
    if (cls === 'ignore_region') {
      const g = geo.groundZ(this.points, p[0], p[1], 6);
      res = { box: { x: p[0], y: p[1], z: (g ?? p[2]) + prior[2] / 2, yaw: ego.yaw }, size: [...prior] };
    } else res = geo.boxFromClick(this.points, p, prior, ego);
    let oid;
    this.labels.run(`new ${cls}`, () => { oid = this.labels.createObject(cls, res.size, this.sid, res.box); });
    this.createMode = false;
    this.select({ oid });
    ui.toast(`#${oid} ${cls}: fix it in the side views, then P / I to carry it through frames`);
  }

  adopt() {
    const s = this.selectedSuggestion();
    if (!s || !this.editable()) return;
    const cls = this.adoptClassFor(s.src);
    let oid;
    this.labels.run('adopt possible miss', () => {
      oid = this.labels.createObject(cls, s.size, this.sid, s.box, `suggestion:${s.sugId}`);
    });
    this.select({ oid });
  }

  // --------------------------------------------------------- actions
  _needObj() {
    const oid = this.selectedOid();
    if (!oid || !this.labels.object(oid)) { ui.toast('select a box first'); return null; }
    return oid;
  }

  _askTarget(what) {
    const t = window.prompt(`${what}: object id (#)`);
    if (!t) return null;
    const id = t.replace('#', '').trim();
    if (!this.labels.object(id)) { ui.toast(`no object #${id}`, true); return null; }
    return id;
  }

  _acceptDraftsPrompt(sids) {
    const n = sids.reduce((a, sid) => a + this.labels.frameCounts(sid).draft, 0);
    return !n || window.confirm(`${n} draft box${n > 1 ? 'es' : ''} not reviewed yet. Accept ${n > 1 ? 'them' : 'it'} as ${n > 1 ? 'they are' : 'it is'} and mark done?`);
  }

  action(act, data = {}) {
    const L = this.labels, sid = this.sid;
    const ed = this.editable();
    const guard = () => { if (!ed) ui.toast(this.frameLockReason(), true); return ed; };
    const oid = this.selectedOid();
    switch (act) {
      case 'accept': if (guard() && oid) L.run('accept', () => L.accept(sid, oid)); break;
      case 'reject': if (guard() && oid) L.run('reject', () => L.reject(sid, oid)); break;
      case 'restore': if (guard() && oid) L.run('restore', () => L.restore(sid, oid)); break;
      case 'acceptTrack': if (guard() && this._needObj()) { const n = L.run('accept track', () => L.acceptTrack(oid)); ui.toast(`accepted ${n} drafts of #${oid}`); } break;
      case 'rejectTrack':
        if (guard() && this._needObj() && window.confirm(`#${oid} is a false detection in every frame of this chunk?`)) {
          L.run('reject track', () => L.rejectTrack(oid));
          if (!L.object(oid)) this.sel = null;
        }
        break;
      case 'deleteObject':
        if (guard() && this._needObj() && window.confirm(`Delete #${oid} and all its boxes?`)) {
          L.run('delete object', () => L.deleteObject(oid));
          this.select(null);
        }
        break;
      case 'snap': this.editSelected('snap', (b, s) => { const r = geo.snap(this.points, b, s, this.ego); return r && { box: r }; }); break;
      case 'tight': this.editSelected('tight fit', (b, s) => geo.tight(this.points, b, s)); break;
      case 'heading': this.editSelected('fit heading', (b, s) => { const r = geo.autoHeading(this.points, b, s, this.ego); return r && { box: r }; }); break;
      case 'flip': this.editSelected('flip', b => ({ box: { ...b, yaw: b.yaw + Math.PI } })); break;
      case 'flipAll':
        if (guard() && oid) {
          L.run('flip track', () => {
            for (const [, s, b] of L.objectBoxes(oid)) L.setBox(s, oid, { ...b, yaw: geo.wrapAngle(b.yaw + Math.PI) });
            L.setObjectFields(oid, { front_unverified: false });
          });
        }
        break;
      case 'frontOk': if (guard() && oid) L.run('front checked', () => L.setObjectFields(oid, { front_unverified: false })); break;
      case 'classSize': if (guard() && oid) L.run('class size', () => L.setObjectFields(oid, { size: [...this.classes.get(L.object(oid).cls_name).size] })); break;
      case 'vis': if (guard() && oid) this.setVisibility(data.v === '' ? null : Number(data.v)); break;
      case 'propagate': this.propagate(1); break;
      case 'propagateBack': this.propagate(-1); break;
      case 'addHere': this.addHere(); break;
      case 'interpolate':
      case 'interpolateDrafts':
        if (guard() && this._needObj()) {
          const n = L.run('interpolate', () => L.interpolate(oid, act === 'interpolateDrafts'));
          ui.toast(n ? `interpolated ${n} frames of #${oid}` : 'nothing to fill: needs two reviewed boxes with a gap between them');
        }
        break;
      case 'jumpFirst': case 'jumpLast': case 'jumpPrev': case 'jumpNext': {
        if (!this._needObj()) break;
        const ks = L.objectBoxes(oid).map(o => o[0]);
        const k = act === 'jumpFirst' ? ks[0] : act === 'jumpLast' ? ks.at(-1)
          : act === 'jumpPrev' ? ks.filter(x => x < this.frameIdx).at(-1) : ks.find(x => x > this.frameIdx);
        if (k !== undefined) this.setFrame(k);
        break;
      }
      case 'focus': {
        const s = this.selectedBox() || this.selectedSuggestion();
        if (s) this.view.focus(s.box, s.size);
        break;
      }
      case 'reassignFrame': case 'reassignForward': {
        if (!guard() || !this._needObj() || !L.box(sid, oid)) break;
        const t = this._askTarget(act === 'reassignFrame' ? `Give this frame's box of #${oid} to` : `Give #${oid}'s boxes from here on to`);
        if (!t || t === oid) break;
        const [m, s] = L.run('reassign', () => L.reassign(oid, this.frameIdx, t, act === 'reassignForward'));
        ui.toast(`moved ${m} box(es) to #${t}${s ? `; ${s} skipped where #${t} is already reviewed` : ''}`);
        this.select({ oid: t });
        break;
      }
      case 'trimAfter': case 'trimBefore': {
        if (!guard() || !this._needObj()) break;
        const after = act === 'trimAfter';
        const n = L.objectBoxes(oid).filter(([kk, s]) => (after ? kk > this.frameIdx : kk < this.frameIdx) && L.owned(s)).length;
        if (!n) { ui.toast(`#${oid} has no boxes ${after ? 'after' : 'before'} frame ${this.frameIdx}`); break; }
        if (!window.confirm(`#${oid} doesn't exist ${after ? 'after' : 'before'} frame ${this.frameIdx}: remove its ${n} box${n > 1 ? 'es' : ''} there?`)) break;
        L.run(after ? 'delete later boxes' : 'delete earlier boxes', () => L.trim(oid, this.frameIdx, after));
        ui.toast(`removed ${n} box${n > 1 ? 'es' : ''} of #${oid} ${after ? 'after' : 'before'} frame ${this.frameIdx}`);
        if (!L.object(oid)) this.select(null);
        break;
      }
      case 'split': {
        if (!guard() || !this._needObj()) break;
        const nid = L.run('split', () => L.split(oid, this.frameIdx));
        ui.toast(`frames from here on are now #${nid}`);
        this.select({ oid: nid });
        break;
      }
      case 'merge': {
        if (!guard() || !this._needObj()) break;
        const t = this._askTarget(`Merge every box of #${oid} into`);
        if (!t || t === oid) break;
        const [m, s] = L.run('merge', () => L.reassign(oid, -1, t, true));
        ui.toast(`moved ${m} box(es) into #${t}${s ? `; ${s} kept on #${oid}: #${t} is reviewed there` : ''}`);
        this.select({ oid: t });
        break;
      }
      case 'copyRange': {
        const r = this.timeline.range;
        if (!guard() || !this._needObj() || !r) break;
        const n = L.run('copy to range', () => L.copyToRange(oid, this.frameIdx, r[0], r[1]));
        ui.toast(`copied to ${n} frames`);
        break;
      }
      case 'adopt': this.adopt(); break;
      case 'dismiss': if (guard() && this.sel?.sugg) { L.run('dismiss', () => L.dismiss(sid, this.sel.sugg)); this.sel = null; this.refreshAll(); } break;
      case 'acceptFrame': if (guard()) { const n = L.run('accept frame', () => L.acceptFrame(sid)); ui.toast(`accepted ${n} drafts`); } break;
      case 'toggleDone': this.toggleDone(); break;
      case 'rangeDone': case 'rangeOpen': {
        const r = this.timeline.range;
        if (!r || !this._reviewer()) break;
        const [a, b] = [Math.min(...r), Math.max(...r)];
        const sids = this.labels.sids.slice(a, b + 1).filter(s => L.owned(s));
        if (act === 'rangeDone' && !this._acceptDraftsPrompt(sids)) break;
        const n = L.run(act === 'rangeDone' ? 'mark range done' : 'reopen range',
          () => sids.reduce((c, s) => c + (L.setDone(s, act === 'rangeDone') ? 1 : 0), 0));
        ui.toast(`${n} frames ${act === 'rangeDone' ? 'marked done' : 'reopened'}`);
        break;
      }
      case 'clearRange': this.timeline.clearRange(); break;
      case 'claim': case 'release': case 'assign': if (this._needObj()) this.setOwner(act, oid); break;
      case 'nextReview': this.nextToReview(1); break;
      case 'newBox': this.setCreateMode(true); break;
      default: console.warn('unknown action', act);
    }
  }

  setField(field, value) {
    const L = this.labels, sid = this.sid, oid = this.selectedOid();
    if (field === 'visScope') { this.visScope = value; return; }
    if (field === 'adoptClass') { this.adoptClass = value; return; }
    if (!oid || !this.editable()) return;
    const o = L.object(oid), b = L.box(sid, oid);
    const num = Number(value);
    switch (field) {
      case 'x': case 'y': case 'z':
        if (b && Number.isFinite(num)) L.run(`set ${field}`, () => L.editBox(sid, oid, { [field]: num }));
        break;
      case 'yaw':
        if (b && Number.isFinite(num)) L.run('set yaw', () => L.editBox(sid, oid, { yaw: geo.wrapAngle(num * geo.DEG) }));
        break;
      case 'l': case 'w': case 'h': {
        if (!(num > 0)) break;
        const size = [...o.size];
        size['lwh'.indexOf(field)] = num;
        L.run('set size', () => L.setObjectFields(oid, { size }));
        break;
      }
      case 'cls_name': L.run('set class', () => L.setObjectFields(oid, { cls_name: value })); break;
      case 'motion_override': L.run('set motion', () => L.setObjectFields(oid, { motion_override: value || null })); break;
      case 'unsure': if (b) L.run('unsure', () => L.setBox(sid, oid, { ...b, unsure: !!value })); break;
      case 'note': if (b) L.run('note', () => L.setBox(sid, oid, { ...b, note: String(value).slice(0, 2000) })); break;
      default: break;
    }
  }

  setVisibility(v) {
    const oid = this.selectedOid();
    if (!oid || !this.editable()) return;
    const n = this.labels.run('visibility', () => this.labels.setBoxField(oid, this.frameIdx, 'visibility', v, this.visScope));
    if (this.visScope !== 'frame') ui.toast(`visibility ${v ?? 'unset'} on ${n} boxes`);
  }

  toggleUnsure() {
    const oid = this.selectedOid(), b = oid && this.labels.box(this.sid, oid);
    if (!b || !this.editable()) return;
    this.labels.run('unsure', () => this.labels.setBox(this.sid, oid, { ...b, unsure: !b.unsure }));
  }

  setClass(name) {
    if (this.createMode) { this.newClass = name; this.updateHeader(); return; }
    const oid = this.selectedOid();
    if (this.sel?.sugg) { this.adoptClass = name; ui.renderInspector(this); return; }
    if (!oid || !this.editable()) return;
    this.labels.run('set class', () => this.labels.setObjectFields(oid, { cls_name: name }));
  }

  // Carry the selected object's box to the next / previous frame and go
  // there. A draft or reviewed box already there is kept (accept or fix it).
  // Where the carried box would hold fewer than MIN_CARRY_POINTS LiDAR
  // returns the object has probably left (or is hidden): a held key stops
  // there; a fresh press carries anyway, with a warning, for occlusions.
  async propagate(dir, repeat = false) {
    const oid = this._needObj();
    if (!oid) return;
    const k = this.frameIdx + dir;
    if (k < 0 || k >= this.meta.frames.length) return;
    const tsid = this.labels.sids[k];
    if (!this.labels.owned(tsid)) { ui.toast('the next frame belongs to the neighbouring chunk', true); return; }
    const cur = this.labels.box(this.sid, oid);
    const there = this.labels.box(tsid, oid);
    if (!cur) { ui.toast('not boxed here — H adds it first'); return; }
    if (there && there.status !== REJECTED && there.status !== 'interp') {
      await this.setFrame(k);
      if (there.status === DRAFT) ui.toast('kept the draft there: Enter accepts it');
      return;
    }
    const pred = this.labels.predict(oid, k);
    let fd;
    try { fd = await this.frames.get(k); } catch { return; }
    const size = this.labels.object(oid).size;
    const support = geo.pointsIn(fd.points, pred, size, 0.2).length;
    if (support < MIN_CARRY_POINTS) {
      if (repeat) { ui.toast(`#${oid} has no LiDAR returns in frame ${k}: stopped carrying (press P again to carry anyway)`, true); return; }
      ui.toast(`#${oid}'s carried box holds ${support} LiDAR returns in frame ${k}: has it left? (Delete later boxes ends it)`, true);
    }
    if (this.labels.box(this.sid, oid) !== cur) return; // changed while loading
    this.labels.run('carry box', () => this.labels.setBox(tsid, oid, {
      ...cur, x: pred.x, y: pred.y, z: pred.z, yaw: pred.yaw, status: 'edited', note: '',
    }));
    await this.setFrame(k);
  }

  addHere() {
    const oid = this._needObj();
    if (!oid) return;
    if (!this.editable()) { ui.toast(this.frameLockReason(), true); return; }
    const b = this.labels.box(this.sid, oid);
    if (b && b.status !== REJECTED) { ui.toast('already boxed here'); return; }
    const pred = this.labels.predict(oid, this.frameIdx);
    if (!pred) return;
    this.labels.run('add box', () => this.labels.setBox(this.sid, oid, {
      x: pred.x, y: pred.y, z: pred.z, yaw: pred.yaw, status: 'edited',
      visibility: pred.visibility ?? null, unsure: false, note: '',
    }));
  }

  _reviewer() {
    if (this.labels.privileged) return true;
    ui.toast('Only reviewers mark frames done or reopen them.', true);
    return false;
  }

  toggleDone() {
    const sid = this.sid, f = this.labels.frame(sid);
    if (!this.editable()) { ui.toast(this.frameLockReason(), true); return; }
    if (!this._reviewer()) return;
    if (!f.done && !this._acceptDraftsPrompt([sid])) return;
    this.labels.run(f.done ? 'reopen frame' : 'mark done', () => this.labels.setDone(sid, !f.done));
  }

  // ------------------------------------------------------- context menu
  contextMenu(x, y, hit, p) {
    const entries = [];
    const ed = this.editable();
    if (hit && hit.kind === 'box') {
      this.select({ oid: hit.oid });
      const draft = this.labels.fromDraft(hit.oid);
      if (hit.status === DRAFT) entries.push({ label: 'Accept', key: 'Enter', action: () => this.action('accept') });
      if (hit.status === REJECTED) entries.push({ label: 'Restore', action: () => this.action('restore') });
      else entries.push({ label: draft ? 'Reject (false detection)' : 'Delete box', key: 'Del', action: () => this.action('reject') });
      entries.push({ label: draft ? 'Reject whole track' : 'Delete object', key: '⇧Del', action: () => this.action('rejectTrack') });
      entries.push('-',
        { label: 'Snap to points', key: 'F', action: () => this.action('snap') },
        { label: 'Fit heading', key: 'G', action: () => this.action('heading') },
        { label: 'Flip 180°', key: 'B', action: () => this.action('flip') },
        '-',
        { label: 'Delete later boxes (ends here)', action: () => this.action('trimAfter') },
        { label: 'Delete earlier boxes (starts here)', action: () => this.action('trimBefore') },
        { label: 'Split here', action: () => this.action('split') },
        { label: 'From here → #…', action: () => this.action('reassignForward') },
        { label: 'Merge into #…', action: () => this.action('merge') });
    } else if (hit && hit.kind === 'sugg') {
      this.select({ sugg: hit.sugId });
      entries.push({ label: 'Adopt as new object', key: 'Enter', action: () => this.adopt() },
        { label: 'Dismiss', key: 'Del', action: () => this.action('dismiss') });
    } else if (p && ed) {
      for (const c of this.meta.classes) {
        entries.push({ label: `New ${c.name} here`, key: c.key, color: c.color, action: () => this.createAt(p, c.name) });
      }
    }
    if (!ed && entries.length) entries.unshift({ label: '(frame not editable here)', action: () => {} });
    if (entries.length) ui.showMenu(x, y, entries);
  }

  // ---------------------------------------------------------- settings
  setSetting(k, v) {
    this.settings[k] = v;
    try { localStorage.setItem(SETTINGS_KEY, JSON.stringify(this.settings)); } catch { /* private mode */ }
    if (k === 'accumulate' || k === 'frameMode') {
      if (k === 'frameMode' && v === 'world') this.view.setReference(this.ego);
      this.view.setFrame(this.points, this.ego, this._neighbours(this.frameIdx));
    }
    this.updateCameraButtons();
    this.refreshAll();
  }

  // ----------------------------------------------------------- saving
  _startSaver() {
    this.saving = false;
    const status = document.getElementById('save-status');
    const set = (t, cls) => { status.textContent = t; status.className = `chip ${cls}`; };
    set('saved', 'ok');
    this.flush = async () => {
      if (this.saving) return false;
      const patch = this.labels.takePatch();
      if (!patch) return true;
      this.saving = true;
      this.writes = (this.writes || 0) + 1;
      set('saving…', 'warn');
      try {
        await api(ofClip('api/labels/patch'), { method: 'POST', body: JSON.stringify(patch), headers: { 'Content-Type': 'application/json' } });
        set(`saved ${new Date().toLocaleTimeString()}`, 'ok');
        return true;
      } catch (e) {
        if (e.status === 403) {
          // Not this user's to change (claimed or reviewed meanwhile): the
          // server's labels replace the refused edits.
          ui.toast(`not saved: ${e.message}`, true);
          await this.resync();
          set('reloaded', 'warn');
          return false;
        }
        this.labels.restoreDirty(patch);
        set('not saved', 'bad');
        if (e.status === 409) this._otherClip(e);
        else ui.toast(`saving failed: ${e.message}`, true);
        this.saveBackoff = Date.now() + (e.status === 400 ? 15000 : 3000);
        return false;
      } finally { this.saving = false; }
    };
    setInterval(() => {
      if (this.labels.hasDirty() && !this.labels.tx && Date.now() > (this.saveBackoff || 0)) this.flush();
      else if (this.labels.hasDirty()) set('unsaved', 'warn');
    }, SAVE_EVERY_MS);
    window.addEventListener('beforeunload', e => {
      if (this.otherClip) {
        // Nowhere to save them: only ask before they are lost.
        if (this.labels.hasDirty()) { e.preventDefault(); e.returnValue = ''; }
        return;
      }
      const patch = this.labels.takePatch();
      if (patch) navigator.sendBeacon(ofClip('api/labels/patch'), JSON.stringify(patch));
      if (patch || this.saving) { e.preventDefault(); e.returnValue = ''; }
    });
  }

  // ----------------------------------------------------------- sharing
  // Everyone's changes since the last look, this page's own included (they
  // bring back what the server added). A look that a save overlapped is
  // thrown away: it may predate the save, and would put back older values.
  _startSync() {
    setInterval(async () => {
      if (this.syncing || this.saving || this.labels.tx) return;
      this.syncing = true;
      const writes = this.writes || 0;
      try {
        const r = await (await api(ofClip(`api/changes?since=${this.labels.rev}`))).json();
        this.otherClip = false;
        if ((this.writes || 0) !== writes || this.saving) return;
        if (r.reload) { await this.flush(); await this.resync(); return; }
        for (const c of r.changes) this.labels.applyServer(c.change);
        this.labels.rev = r.rev;
      } catch (e) {
        if (e.status === 409) this._otherClip(e);
        // else offline for a moment: the next look catches up
      } finally { this.syncing = false; }
    }, SYNC_EVERY_MS);
  }

  // The server moved on to other data. Say so once; this page's edits stay
  // unsaved here (and save if the server comes back to its clip).
  _otherClip(e) {
    if (this.otherClip) return;
    this.otherClip = true;
    ui.showModal('<h2>This page is out of date</h2><p id="other-clip"></p>');
    document.getElementById('other-clip').textContent = e.message;
  }

  // Replace the labels with the server's (unsaved edits are dropped).
  async resync() {
    const store = await (await api(ofClip('api/labels'))).json();
    this.labels.reset(store);
    if (this.sel?.oid && !this.labels.object(this.sel.oid)) this.sel = null;
    this.refreshAll();
  }

  async _moreIds() {
    if (this._idsPending) return;
    this._idsPending = true;
    try {
      const r = await (await api(ofClip('api/ids'), { method: 'POST', body: '{}' })).json();
      this.labels.addIds(r.ids);
    } catch (e) { ui.toast(`no new object ids: ${e.message}`, true); } finally { this._idsPending = false; }
  }

  // claim: take the object; release: give it back; assign (admins): give it
  // to someone (an email; empty: nobody).
  async setOwner(act, oid) {
    const body = { oids: [oid] };
    if (act === 'assign') {
      const who = window.prompt(`Give #${oid} to (email; empty: unclaimed)`, this.labels.owner(oid) || '');
      if (who === null) return;
      body.owner = who.trim();
    }
    if (!(await this.flush())) { if (this.saving) ui.toast('still saving: try again', true); return; }
    this.writes = (this.writes || 0) + 1;
    try {
      const r = await (await api(ofClip(`api/${act}`), { method: 'POST', body: JSON.stringify(body), headers: { 'Content-Type': 'application/json' } })).json();
      this.labels.applyServer(r.change);
    } catch (e) { ui.toast(e.message, true); }
  }

  async exportLabels() {
    if (!window.confirm('Write every chunk\'s done frames of this bag to gt_boxes (replacing the annotator\'s earlier export)?')) return;
    await this.flush();
    try {
      const r = await (await api(ofClip('api/export'), { method: 'POST', body: '{}' })).json();
      const rows = Object.entries(r.objects_by_class).map(([k, n]) => `<tr><td>${k}</td><td>${n}</td></tr>`).join('');
      ui.showModal(`<h2>Exported to gt_boxes</h2>
        <p>${r.instants} labelled instants, ${r.boxes} boxes of ${r.objects} objects from chunk(s) ${r.chunks.join(', ')}
        (${r.unsure} unsure, ${r.regions} ignore regions). ${r.other_sources_kept} boxes of other sources kept.</p>
        ${r.not_done_boxes ? `<p class="muted">${r.not_done_boxes} reviewed boxes are in frames not marked done and were left out.</p>` : ''}
        <table>${rows}</table>`);
    } catch (e) { ui.toast(`export failed: ${e.message}`, true); }
  }

  // ------------------------------------------------------------ input
  _bindUi() {
    const $ = id => document.getElementById(id);
    $('btn-prev').onclick = () => this.step(-1);
    $('btn-next').onclick = () => this.step(1);
    $('btn-first').onclick = () => this.firstOwned(false);
    $('btn-last').onclick = () => this.firstOwned(true);
    $('btn-play').onclick = () => this.togglePlay();
    $('frame-input').onchange = e => this.setFrame(Number(e.target.value) || 0);
    $('btn-undo').onclick = () => this.undo();
    $('btn-redo').onclick = () => this.redo();
    $('btn-export').onclick = () => this.exportLabels();
    $('btn-help').onclick = () => ui.showModal(ui.helpHtml());
    $('btn-view').onclick = () => { this.view.setMode(this.view.mode === 'bev' ? '3d' : 'bev'); this.updateHeader(); };
    $('btn-focus').onclick = () => this.action('focus');
    $('btn-new').onclick = () => this.setCreateMode(!this.createMode);
    $('btn-cam-auto').onclick = () => { this.cameras.auto = !this.cameras.auto; this.cameras.followSelection(); this.updateCameraButtons(); };
    $('btn-cam-lidar').onclick = () => this.setSetting('lidarOnImage', !this.settings.lidarOnImage);
    $('btn-cam-reset').onclick = () => { this.cameras.view.fit = true; this.cameras.draw(); };
    const pop = $('settings-pop');
    $('btn-settings').onclick = e => {
      e.stopPropagation();
      pop.hidden = !pop.hidden;
      if (!pop.hidden) ui.renderSettings(this, pop);
    };
    document.addEventListener('pointerdown', e => {
      if (!pop.hidden && !pop.contains(e.target) && e.target.id !== 'btn-settings') pop.hidden = true;
      const m = $('context-menu');
      if (!m.hidden && !m.contains(e.target)) ui.hideMenu();
    });
  }

  undo() { const l = this.labels.undo(); if (l) ui.toast(`undid: ${l}`); }
  redo() { const l = this.labels.redo(); if (l) ui.toast(`redid: ${l}`); }

  togglePlay() {
    if (this.playing) { this.playing = false; document.getElementById('btn-play').textContent = 'Play'; return; }
    this.playing = true;
    document.getElementById('btn-play').textContent = 'Pause';
    const tick = async () => {
      if (!this.playing) return;
      const t0 = performance.now();
      if (this.frameIdx >= this.meta.frames.length - 1) { this.togglePlay(); return; }
      await this.step(1);
      const dt = (this.meta.frames[this.frameIdx].t_rel - (this.meta.frames[this.frameIdx - 1]?.t_rel ?? 0)) * 1000;
      setTimeout(tick, Math.max(0, dt / this.settings.playSpeed - (performance.now() - t0)));
    };
    tick();
  }

  _bindKeys() {
    document.addEventListener('keydown', e => {
      const tag = (e.target.tagName || '').toLowerCase();
      if (tag === 'input' || tag === 'textarea' || tag === 'select') {
        if (e.key === 'Escape') e.target.blur();
        return;
      }
      if (!document.getElementById('modal-back').hidden) {
        if (e.key === 'Escape') ui.hideModal();
        return;
      }
      const k = e.key, shift = e.shiftKey, ctrl = e.ctrlKey || e.metaKey;
      const big = shift ? 5 : 1;
      const handled = () => { e.preventDefault(); e.stopPropagation(); };
      if (ctrl) {
        if (k.toLowerCase() === 'z') { handled(); shift ? this.redo() : this.undo(); }
        else if (k.toLowerCase() === 'y') { handled(); this.redo(); }
        return;
      }
      // Shift+digit: visibility (the digit row gives !@#$ with shift).
      const digit = e.code?.startsWith('Digit') ? e.code.slice(5) : null;
      if (shift && digit && '1234'.includes(digit)) { handled(); this.setVisibility(Number(digit)); return; }
      if (!shift && digit) {
        const c = this.meta.classes.find(x => x.key === digit);
        if (c) { handled(); this.setClass(c.name); }
        return;
      }
      switch (k) {
        case ',': handled(); this.step(-1); break;
        case '.': handled(); this.step(1); break;
        case '<': handled(); this.step(-10); break;
        case '>': handled(); this.step(10); break;
        case 'Home': handled(); this.firstOwned(false); break;
        case 'End': handled(); this.firstOwned(true); break;
        case 'PageDown': handled(); this.nextToReview(1); break;
        case 'PageUp': handled(); this.nextToReview(-1); break;
        case ' ': handled(); this.togglePlay(); break;
        case 'Tab': handled(); this.cycleSelection(shift ? -1 : 1); break;
        case 'Escape':
          handled();
          ui.hideMenu();
          document.getElementById('settings-pop').hidden = true;
          if (this.createMode) this.setCreateMode(false); else this.select(null);
          break;
        case 'Enter':
          handled();
          if (this.sel?.sugg) this.adopt();
          else this.action(shift ? 'acceptTrack' : 'accept');
          break;
        case 'Delete': case 'Backspace':
          handled();
          if (this.sel?.sugg) this.action('dismiss');
          else this.action(shift ? 'rejectTrack' : 'reject');
          break;
        case '?': handled(); ui.showModal(ui.helpHtml()); break;
        case '[': handled(); this.setSetting('pointSize', Math.max(1, this.settings.pointSize - 0.5)); break;
        case ']': handled(); this.setSetting('pointSize', Math.min(8, this.settings.pointSize + 0.5)); break;
        default: {
          const lk = k.toLowerCase();
          const map = {
            n: () => this.setCreateMode(!this.createMode),
            w: () => this.nudge(MOVE_STEP * big, 0),
            s: () => this.nudge(-MOVE_STEP * big, 0),
            a: () => this.nudge(0, MOVE_STEP * big),
            h: () => { if (!e.repeat) this.addHere(); },
            d: () => this.nudge(0, -MOVE_STEP * big),
            x: () => this.nudge(0, 0, MOVE_STEP * big),
            z: () => this.nudge(0, 0, -MOVE_STEP * big),
            q: () => this.nudge(0, 0, 0, shift ? 3 * geo.DEG : TURN_STEP),
            e: () => this.nudge(0, 0, 0, -(shift ? 3 * geo.DEG : TURN_STEP)),
            f: () => this.action(shift ? 'tight' : 'snap'),
            g: () => this.action('heading'),
            b: () => this.action('flip'),
            p: () => this.propagate(shift ? -1 : 1, e.repeat),
            i: () => this.action(shift ? 'interpolateDrafts' : 'interpolate'),
            u: () => this.toggleUnsure(),
            m: () => this.toggleDone(),
            o: () => this.action('focus'),
            v: () => { this.view.setMode(this.view.mode === 'bev' ? '3d' : 'bev'); this.updateHeader(); },
            k: () => this.setSetting('showSuggestions', !this.settings.showSuggestions),
            l: () => this.setSetting('lidarOnImage', !this.settings.lidarOnImage),
          };
          if (map[lk]) { handled(); map[lk](); }
        }
      }
    });
  }
}

// A change refused for ownership (LabelModel's LockedError, already rolled
// back) surfaces from whichever handler made it: say why.
function lockedToast(e) {
  if (!e?.locked) return false;
  ui.toast(e.message, true);
  return true;
}
window.addEventListener('error', ev => { if (lockedToast(ev.error)) ev.preventDefault(); });
window.addEventListener('unhandledrejection', ev => { if (lockedToast(ev.reason)) ev.preventDefault(); });

async function main() {
  try {
    const meta = await (await api('api/meta')).json();
    clip = meta.clip;
    const me = await (await api(ofClip('api/session'), { method: 'POST', body: '{}' })).json();
    const store = await (await api(ofClip('api/labels'))).json();
    const app = new App(meta, store, me);
    window.annotator = app; // for the console
    const first = meta.frames.findIndex(f => f.owned);
    await app.setFrame(first >= 0 ? first : 0);
  } catch (e) {
    document.body.innerHTML = `<pre style="color:#ff8a86;padding:20px">The annotator failed to start: ${e.message}\n${e.stack || ''}</pre>`;
  }
}

main();

export { REVIEWED };
