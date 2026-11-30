// The label store in the browser: objects, their per-frame boxes, frame
// status. Every change goes through a transaction (begin / set* / commit),
// which records what it replaced for undo and marks it dirty for saving.
//
// Several people may label the chunk (store.py on the server): an annotator
// changes only objects that are theirs or unclaimed, no box in a done frame
// and no done flag. A change that breaks this throws LockedError and the
// whole transaction is rolled back; the server refuses it anyway. Others'
// changes arrive through applyServer.
//
// Box status: draft (the pipeline's, unreviewed), accepted (the pipeline's,
// confirmed), edited (placed or fixed by hand), interp (interpolated between
// reviewed boxes), rejected (a false detection). Exported to ground truth:
// accepted, edited and interp boxes in frames marked done.

import { lerpAngle, wrapAngle } from './geometry.js';

export const DRAFT = 'draft';
export const ACCEPTED = 'accepted';
export const EDITED = 'edited';
export const INTERP = 'interp';
export const REJECTED = 'rejected';
export const REVIEWED = new Set([ACCEPTED, EDITED, INTERP]);
export const KEYFRAME = new Set([ACCEPTED, EDITED]);

const cloneBox = b => (b ? { ...b } : undefined);
const cloneObj = o => (o ? { ...o, size: [...o.size] } : undefined);
const same = (a, b) => JSON.stringify(a ?? null) === JSON.stringify(b ?? null);

export class LockedError extends Error {
  constructor(msg) { super(msg); this.locked = true; }
}

export class LabelModel {
  // me: the session (/api/session): user, role, ids [first, end).
  constructor(store, meta, me) {
    this.meta = meta;
    this.me = me;
    this.privileged = me.role === 'reviewer' || me.role === 'admin';
    this.idBlocks = [[...me.ids]];
    this.sids = meta.frames.map(f => String(f.sweep_id));
    this.indexOf = new Map(this.sids.map((s, i) => [s, i]));
    this.listeners = new Set();
    this.version = 0;
    this._load(store);
  }

  _load(store) {
    this.objects = new Map(Object.entries(store.objects));
    this.boxes = new Map();
    this.tracks = new Map(); // oid -> Set(sid)
    for (const [sid, m] of Object.entries(store.boxes)) {
      const fm = new Map(Object.entries(m));
      this.boxes.set(sid, fm);
      for (const oid of fm.keys()) this._track(oid).add(sid);
    }
    this.frames = new Map(Object.entries(store.frames));
    this.dismissed = new Map(Object.entries(store.dismissed || {}).map(([s, l]) => [s, new Set(l)]));
    // The server's dismissals as last seen: patches send the difference.
    this.dismissedBase = new Map([...this.dismissed].map(([s, set]) => [s, new Set(set)]));
    this.rev = store.rev;
    this.undoStack = [];
    this.redoStack = [];
    this.tx = null;
    this.dirty = { o: new Set(), b: new Map(), f: new Set(), d: new Set() };
  }

  // The server's store in place of everything here, unsaved changes too
  // (after the server refused them, or missed changes).
  reset(store) {
    this._load(store);
    this._emit({ label: 'reload', remote: true });
  }

  _track(oid) {
    if (!this.tracks.has(oid)) this.tracks.set(oid, new Set());
    return this.tracks.get(oid);
  }

  onChange(fn) { this.listeners.add(fn); }
  _emit(info) { this.version++; for (const fn of this.listeners) fn(info); }

  // ------------------------------------------------------------- reading
  box(sid, oid) { return this.boxes.get(sid)?.get(oid); }
  frameBoxes(sid) { return this.boxes.get(sid) || new Map(); }
  object(oid) { return this.objects.get(oid); }
  frame(sid) { return this.frames.get(sid); }
  owned(sid) { return !!this.frames.get(sid)?.owned; }
  // Frames whose boxes this user changes: the chunk's own, not yet reviewed
  // (reviewers: every one of the chunk's).
  writable(sid) { return this.owned(sid) && (this.privileged || !this.frames.get(sid)?.done); }
  owner(oid) { return this.objects.get(oid)?.owner ?? null; }
  mine(oid) { return this.owner(oid) === this.me.user; }

  // Why this user may not change the object (its box in frame sid, when
  // given); null if they may.
  lockReason(oid, sid = null) {
    if (this.privileged) return null;
    const owner = oid == null ? null : this.owner(oid);
    if (owner && owner !== this.me.user) return `#${oid} is ${owner}'s: they can release it, or an admin can give it to you`;
    if (sid != null && this.frames.get(sid)?.done) return 'This frame is done (reviewed): a reviewer has to reopen it before its boxes change.';
    return null;
  }

  _guard(oid, sid = null) {
    const why = this.lockReason(oid, sid);
    if (why) throw new LockedError(why);
  }

  // [[frameIndex, sid, box], ...] in time order.
  objectBoxes(oid) {
    const out = [];
    for (const sid of this.tracks.get(oid) || []) {
      const b = this.box(sid, oid);
      if (b) out.push([this.indexOf.get(sid), sid, b]);
    }
    return out.sort((a, b) => a[0] - b[0]);
  }

  tOf(sid) { return this.meta.frames[this.indexOf.get(sid)].t_rel; }

  frameCounts(sid) {
    const c = { draft: 0, accepted: 0, edited: 0, interp: 0, rejected: 0 };
    for (const b of this.frameBoxes(sid).values()) c[b.status]++;
    return c;
  }

  progress() {
    let owned = 0, done = 0, drafts = 0, reviewed = 0;
    for (const [sid, f] of this.frames) {
      if (!f.owned) continue;
      owned++;
      if (f.done) done++;
      for (const b of this.frameBoxes(sid).values()) {
        if (b.status === DRAFT) drafts++;
        else if (REVIEWED.has(b.status)) reviewed++;
      }
    }
    return { owned, done, drafts, reviewed };
  }

  // The parked / moving verdict wato_common.eval.motion gives the object's
  // reviewed boxes (null with fewer than two).
  computedMotion(oid) {
    const rule = this.meta.motion_rule;
    const obs = this.objectBoxes(oid).filter(([, , b]) => REVIEWED.has(b.status));
    if (obs.length < 2) return null;
    const t = obs.map(([, sid]) => this.tOf(sid));
    const net = Math.hypot(obs.at(-1)[2].x - obs[0][2].x, obs.at(-1)[2].y - obs[0][2].y);
    let speed = 0;
    for (let k = 1; k < obs.length; k++) {
      const dt = t[k] - t[k - 1];
      if (dt > 0) {
        speed = Math.max(speed, Math.hypot(obs[k][2].x - obs[k - 1][2].x, obs[k][2].y - obs[k - 1][2].y) / dt);
      }
    }
    return net < rule.max_net_m && speed < rule.max_speed_mps ? 'parked' : 'moving';
  }

  // ------------------------------------------------------- transactions
  begin(label) {
    if (this.tx) this.commit();
    this.tx = { label, before: new Map() };
  }

  _record(key, value) {
    if (!this.tx) throw new Error('label change outside a transaction');
    if (!this.tx.before.has(key)) this.tx.before.set(key, value);
  }

  commit() {
    const tx = this.tx;
    this.tx = null;
    if (!tx || !tx.before.size) return;
    const after = new Map();
    for (const key of tx.before.keys()) after.set(key, this._get(key));
    this.undoStack.push({ label: tx.label, before: tx.before, after });
    if (this.undoStack.length > 300) this.undoStack.shift();
    this.redoStack = [];
    this._emit({ label: tx.label });
  }

  // Run fn inside its own transaction; a LockedError undoes all of it.
  run(label, fn) {
    this.begin(label);
    try { return fn(); } catch (e) {
      if (e?.locked) this.rollback();
      throw e;
    } finally { this.commit(); }
  }

  rollback() {
    const tx = this.tx;
    this.tx = null;
    if (!tx) return;
    for (const [k, v] of tx.before) this._put(k, v === undefined ? undefined : structuredClone(v));
    this._emit({ label: `cancelled ${tx.label}` });
  }

  _get(key) {
    const [kind, a, b] = key.split('|');
    if (kind === 'b') return cloneBox(this.box(a, b));
    if (kind === 'o') return cloneObj(this.objects.get(a));
    if (kind === 'f') return { ...this.frames.get(a) };
    if (kind === 'd') return new Set(this.dismissed.get(a) || []);
    return undefined;
  }

  _put(key, v) {
    const [kind, a, b] = key.split('|');
    if (kind === 'b') this._rawBox(a, b, v);
    else if (kind === 'o') this._rawObj(a, v);
    else if (kind === 'f') { this.frames.set(a, v); this.dirty.f.add(a); }
    else if (kind === 'd') { this.dismissed.set(a, v); this.dirty.d.add(a); }
  }

  _rawBox(sid, oid, v, dirty = true) {
    let fm = this.boxes.get(sid);
    if (v) {
      if (!fm) { fm = new Map(); this.boxes.set(sid, fm); }
      fm.set(oid, v);
      this._track(oid).add(sid);
    } else if (fm) {
      fm.delete(oid);
      this.tracks.get(oid)?.delete(sid);
    }
    if (!dirty) return;
    if (!this.dirty.b.has(sid)) this.dirty.b.set(sid, new Set());
    this.dirty.b.get(sid).add(oid);
  }

  _rawObj(oid, v, dirty = true) {
    if (v) this.objects.set(oid, v); else this.objects.delete(oid);
    if (dirty) this.dirty.o.add(oid);
  }

  // Undo / redo put back what a step replaced; one that touches what this
  // user may no longer change (claimed or reviewed since) is refused whole.
  _stepAllowed(step) {
    for (const key of step.before.keys()) {
      const [kind, a, b] = key.split('|');
      if (kind === 'b') this._guard(b, a);
      else if (kind === 'o') this._guard(a);
      else if (kind === 'f' && !this.privileged) throw new LockedError('Only reviewers mark frames done or reopen them.');
    }
  }

  undo() {
    const step = this.undoStack.at(-1);
    if (!step) return null;
    this._stepAllowed(step);
    this.undoStack.pop();
    for (const [k, v] of step.before) this._put(k, v === undefined ? undefined : structuredClone(v));
    this.redoStack.push(step);
    this._emit({ label: `undo ${step.label}`, undo: true });
    return step.label;
  }

  redo() {
    const step = this.redoStack.at(-1);
    if (!step) return null;
    this._stepAllowed(step);
    this.redoStack.pop();
    for (const [k, v] of step.after) this._put(k, v === undefined ? undefined : structuredClone(v));
    this.undoStack.push(step);
    this._emit({ label: `redo ${step.label}`, undo: true });
    return step.label;
  }

  // ------------------------------------------------- primitive changes
  setBox(sid, oid, box) {
    this._guard(oid, sid);
    const key = `b|${sid}|${oid}`;
    this._record(key, cloneBox(this.box(sid, oid)));
    this._rawBox(sid, oid, box ? { ...box } : undefined);
  }

  setObject(oid, obj) {
    this._guard(oid);
    const key = `o|${oid}`;
    this._record(key, cloneObj(this.objects.get(oid)));
    this._rawObj(oid, obj ? cloneObj(obj) : undefined);
  }

  setFrame(sid, rec) {
    if (!this.privileged) throw new LockedError('Only reviewers mark frames done or reopen them.');
    this._record(`f|${sid}`, { ...this.frames.get(sid) });
    this.frames.set(sid, { ...rec });
    this.dirty.f.add(sid);
  }

  setDismissed(sid, set) {
    this._record(`d|${sid}`, new Set(this.dismissed.get(sid) || []));
    this.dismissed.set(sid, new Set(set));
    this.dirty.d.add(sid);
  }

  // An object id from the blocks the server handed this page (they are
  // nobody else's); onIdsLow asks for another block in time.
  newId() {
    while (this.idBlocks.length && this.idBlocks[0][0] >= this.idBlocks[0][1]) this.idBlocks.shift();
    if (!this.idBlocks.length) throw new LockedError('No object ids left: reload the page.');
    const id = String(this.idBlocks[0][0]++);
    this.onIdsLow?.(this.idBlocks.reduce((n, [a, b]) => n + b - a, 0));
    return id;
  }

  addIds(block) { this.idBlocks.push([...block]); }

  // ----------------------------------------------------- saving
  hasDirty() {
    const d = this.dirty;
    return d.o.size || d.b.size || d.f.size || d.d.size;
  }

  // The patch for everything changed since the last one (null if nothing).
  takePatch() {
    if (!this.hasDirty() || this.tx) return null;
    const d = this.dirty;
    const patch = { objects: {}, boxes: {}, frames: {}, dismissed: {} };
    for (const oid of d.o) patch.objects[oid] = this.objects.get(oid) || null;
    for (const [sid, oids] of d.b) {
      patch.boxes[sid] = {};
      for (const oid of oids) patch.boxes[sid][oid] = this.box(sid, oid) || null;
    }
    for (const sid of d.f) patch.frames[sid] = { done: !!this.frames.get(sid).done };
    for (const sid of d.d) {
      const cur = this.dismissed.get(sid) || new Set(), base = this.dismissedBase.get(sid) || new Set();
      patch.dismissed[sid] = { add: [...cur].filter(x => !base.has(x)), remove: [...base].filter(x => !cur.has(x)) };
      this.dismissedBase.set(sid, new Set(cur));
    }
    this.dirty = { o: new Set(), b: new Map(), f: new Set(), d: new Set() };
    return patch;
  }

  // Put a patch that failed to save back into the dirty set.
  restoreDirty(patch) {
    for (const oid of Object.keys(patch.objects)) this.dirty.o.add(oid);
    for (const [sid, m] of Object.entries(patch.boxes)) {
      if (!this.dirty.b.has(sid)) this.dirty.b.set(sid, new Set());
      for (const oid of Object.keys(m)) this.dirty.b.get(sid).add(oid);
    }
    for (const sid of Object.keys(patch.frames)) this.dirty.f.add(sid);
    for (const [sid, { add, remove }] of Object.entries(patch.dismissed)) {
      const base = new Set(this.dismissedBase.get(sid) || []);
      for (const x of add) base.delete(x);
      for (const x of remove) base.add(x);
      this.dismissedBase.set(sid, base);
      this.dirty.d.add(sid);
    }
  }

  // A change the server applied (/api/changes: anyone's, this page's own
  // included, which brings back what the server added: owners, editors).
  // Keys with unsaved changes here keep them; the server judges those when
  // they are saved.
  applyServer(change) {
    const d = this.dirty;
    let changed = false;
    for (const [oid, o] of Object.entries(change.objects || {})) {
      if (d.o.has(oid) || same(this.objects.get(oid), o)) continue;
      this._rawObj(oid, o || undefined, false);
      changed = true;
    }
    for (const [sid, m] of Object.entries(change.boxes || {})) {
      for (const [oid, b] of Object.entries(m)) {
        if (d.b.get(sid)?.has(oid) || same(this.box(sid, oid), b)) continue;
        this._rawBox(sid, oid, b || undefined, false);
        changed = true;
      }
    }
    for (const [sid, f] of Object.entries(change.frames || {})) {
      const cur = this.frames.get(sid);
      if (d.f.has(sid) || !cur || cur.done === f.done) continue;
      this.frames.set(sid, { ...cur, done: f.done });
      changed = true;
    }
    for (const [sid, list] of Object.entries(change.dismissed || {})) {
      const base = this.dismissedBase.get(sid) || new Set(), cur = this.dismissed.get(sid) || new Set();
      const add = [...cur].filter(x => !base.has(x)), remove = new Set([...base].filter(x => !cur.has(x)));
      const next = new Set([...list, ...add].filter(x => !remove.has(x)));
      this.dismissedBase.set(sid, new Set(list));
      if (same([...next].sort(), [...cur].sort())) continue;
      this.dismissed.set(sid, next);
      changed = true;
    }
    if (changed) this._emit({ label: 'remote', remote: true });
  }

  // ------------------------------------------------------ operations
  fromDraft(oid) { return (this.objects.get(oid)?.origin || '').startsWith('draft:'); }

  editBox(sid, oid, fields) {
    const b = this.box(sid, oid);
    if (!b) return;
    this.setBox(sid, oid, { ...b, ...fields, status: EDITED });
  }

  accept(sid, oid) {
    const b = this.box(sid, oid);
    if (b && (b.status === DRAFT || b.status === REJECTED)) this.setBox(sid, oid, { ...b, status: ACCEPTED });
  }

  acceptTrack(oid) {
    let n = 0;
    for (const [, sid, b] of this.objectBoxes(oid)) {
      if (b.status === DRAFT && this.owned(sid)) { this.setBox(sid, oid, { ...b, status: ACCEPTED }); n++; }
    }
    return n;
  }

  // Every draft in the frame; an annotator's own objects' only (accepting
  // an unclaimed draft would claim it).
  acceptFrame(sid) {
    let n = 0;
    for (const [oid, b] of this.frameBoxes(sid)) {
      if (b.status !== DRAFT || (!this.privileged && !this.mine(oid))) continue;
      this.setBox(sid, oid, { ...b, status: ACCEPTED });
      n++;
    }
    return n;
  }

  // A false detection: the pipeline's box is kept as rejected; a box drawn
  // here is deleted (with its object, once it has no box left).
  reject(sid, oid) {
    const b = this.box(sid, oid);
    if (!b) return;
    if (this.fromDraft(oid)) this.setBox(sid, oid, { ...b, status: REJECTED });
    else {
      this.setBox(sid, oid, null);
      if (!(this.tracks.get(oid)?.size)) this.setObject(oid, null);
    }
  }

  rejectTrack(oid) {
    if (this.fromDraft(oid)) {
      for (const [, sid, b] of this.objectBoxes(oid)) {
        if (this.owned(sid)) this.setBox(sid, oid, { ...b, status: REJECTED });
      }
    } else this.deleteObject(oid);
  }

  // Undo a rejection: back to a draft, or accepted in a frame already done
  // (a done frame holds no draft).
  restore(sid, oid) {
    const b = this.box(sid, oid);
    if (b && b.status === REJECTED) {
      this.setBox(sid, oid, { ...b, status: this.frames.get(sid)?.done ? ACCEPTED : DRAFT });
    }
  }

  deleteObject(oid) {
    for (const [, sid] of this.objectBoxes(oid)) this.setBox(sid, oid, null);
    this.setObject(oid, null);
  }

  createObject(clsName, size, sid, box, origin = 'manual', extra = {}) {
    const oid = this.newId();
    this.setObject(oid, {
      cls_name: clsName, size: [...size], motion_override: null, origin, front_unverified: false, owner: this.me.user,
    });
    this.setBox(sid, oid, {
      x: box.x, y: box.y, z: box.z, yaw: wrapAngle(box.yaw),
      status: EDITED, visibility: null, unsure: false, note: '', ...extra,
    });
    return oid;
  }

  setObjectFields(oid, fields) {
    const o = this.objects.get(oid);
    if (o) this.setObject(oid, { ...o, ...fields });
  }

  // The object's box at frame index k from its nearest boxes: interpolated
  // between neighbours, else carried at the velocity of its last two boxes
  // (within maxGap s), else copied.
  predict(oid, k, maxGap = 1.5) {
    const obs = this.objectBoxes(oid).filter(([, , b]) => b.status !== REJECTED);
    if (!obs.length) return null;
    const t = this.meta.frames[k].t_rel;
    const before = obs.filter(o => o[0] < k), after = obs.filter(o => o[0] > k);
    const tf = o => this.meta.frames[o[0]].t_rel;
    if (before.length && after.length) {
      const a = before.at(-1), b = after[0];
      const u = (t - tf(a)) / (tf(b) - tf(a));
      return interpBox(a[2], b[2], u);
    }
    const side = before.length ? before : after;
    const a = before.length ? side.at(-1) : side[0];
    const b = before.length ? side.at(-2) : side[1];
    const base = { ...a[2] };
    if (b && Math.abs(tf(a) - tf(b)) > 0 && Math.abs(tf(a) - tf(b)) <= maxGap) {
      const dt = tf(a) - tf(b);
      const v = [(a[2].x - b[2].x) / dt, (a[2].y - b[2].y) / dt, (a[2].z - b[2].z) / dt];
      const h = t - tf(a);
      base.x += v[0] * h; base.y += v[1] * h; base.z += v[2] * h;
    }
    return base;
  }

  // Fill the frames between the object's reviewed keyframes (accepted /
  // edited) where it has no box or an interpolated one; overDrafts also
  // replaces drafts there. Only frames this user may change (writable).
  interpolate(oid, overDrafts = false) {
    const obs = this.objectBoxes(oid);
    const keys = obs.filter(([, , b]) => KEYFRAME.has(b.status));
    let n = 0;
    for (let j = 1; j < keys.length; j++) {
      const [k0, , a] = keys[j - 1], [k1, , b] = keys[j];
      const t0 = this.meta.frames[k0].t_rel, t1 = this.meta.frames[k1].t_rel;
      for (let k = k0 + 1; k < k1; k++) {
        const sid = this.sids[k];
        if (!this.writable(sid)) continue;
        const cur = this.box(sid, oid);
        if (cur && !(cur.status === INTERP || (overDrafts && cur.status === DRAFT))) continue;
        const u = (this.meta.frames[k].t_rel - t0) / (t1 - t0);
        const box = interpBox(a, b, u);
        this.setBox(sid, oid, { ...box, status: INTERP, unsure: false, note: '', visibility: cur?.visibility ?? a.visibility });
        n++;
      }
    }
    return n;
  }

  // Move frames of oid (k only, or k onward) to target; a frame where the
  // target already has a reviewed box is skipped. Returns [moved, skipped].
  reassign(oid, k, target, forward) {
    let moved = 0, skipped = 0;
    for (const [kk, sid, b] of this.objectBoxes(oid)) {
      if (kk < k || (!forward && kk !== k)) continue;
      const t = this.box(sid, target);
      if (t && REVIEWED.has(t.status)) { skipped++; continue; }
      this.setBox(sid, target, b);
      this.setBox(sid, oid, null);
      moved++;
    }
    if (!(this.tracks.get(oid)?.size)) this.setObject(oid, null);
    return [moved, skipped];
  }

  // The object doesn't exist after frame k (after = true) or before it:
  // remove its boxes there. The pipeline's own unreviewed or accepted boxes
  // become rejected (false detections, hidden, so their proposals aren't
  // offered again as possible misses); every other box is deleted. Returns
  // the number of boxes removed.
  trim(oid, k, after = true) {
    let n = 0;
    const draft = this.fromDraft(oid);
    for (const [kk, sid, b] of this.objectBoxes(oid)) {
      if (after ? kk <= k : kk >= k) continue;
      if (!this.owned(sid)) continue;
      if (draft && (b.status === DRAFT || b.status === ACCEPTED)) this.setBox(sid, oid, { ...b, status: REJECTED });
      else this.setBox(sid, oid, null);
      n++;
    }
    if (!(this.tracks.get(oid)?.size)) this.setObject(oid, null);
    return n;
  }

  // Frames k onward become a new object with the same properties.
  split(oid, k) {
    const o = this.objects.get(oid);
    const nid = this.newId();
    this.setObject(nid, { ...o, size: [...o.size], origin: `split:${oid}`, owner: this.me.user });
    for (const [kk, sid, b] of this.objectBoxes(oid)) {
      if (kk < k) continue;
      this.setBox(sid, nid, b);
      this.setBox(sid, oid, null);
    }
    return nid;
  }

  // Copy the box at frame k into frames [k0, k1] this user may change where
  // the object has no box or a draft / interpolated one (a static ignore
  // region, a parked car).
  copyToRange(oid, k, k0, k1) {
    const src = this.box(this.sids[k], oid);
    if (!src) return 0;
    let n = 0;
    for (let kk = Math.min(k0, k1); kk <= Math.max(k0, k1); kk++) {
      const sid = this.sids[kk];
      if (kk === k || !this.writable(sid)) continue;
      const cur = this.box(sid, oid);
      if (cur && REVIEWED.has(cur.status) && cur.status !== INTERP) continue;
      this.setBox(sid, oid, { ...src, status: EDITED, note: '' });
      n++;
    }
    return n;
  }

  // Set a field on the box at frame k: this frame, from k onward, or all.
  setBoxField(oid, k, field, value, scope = 'frame') {
    let n = 0;
    for (const [kk, sid, b] of this.objectBoxes(oid)) {
      if (scope === 'frame' && kk !== k) continue;
      if (scope === 'forward' && kk < k) continue;
      if (b.status === REJECTED) continue;
      this.setBox(sid, oid, { ...b, [field]: value });
      n++;
    }
    return n;
  }

  setDone(sid, done) {
    const f = this.frames.get(sid);
    if (!f || !f.owned || f.done === done) return false;
    if (done) this.acceptFrame(sid);
    this.setFrame(sid, { ...f, done });
    return true;
  }

  dismiss(sid, sugId, on = true) {
    const s = new Set(this.dismissed.get(sid) || []);
    if (on) s.add(sugId); else s.delete(sugId);
    this.setDismissed(sid, s);
  }
}

export function interpBox(a, b, u) {
  return {
    ...a,
    x: a.x + (b.x - a.x) * u,
    y: a.y + (b.y - a.y) * u,
    z: a.z + (b.z - a.z) * u,
    yaw: wrapAngle(lerpAngle(a.yaw, b.yaw, u)),
  };
}
