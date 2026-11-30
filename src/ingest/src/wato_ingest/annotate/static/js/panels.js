// The object list, the inspector, the settings popover, the context menu,
// the help sheet and toasts. Buttons carry data-act (run by App.action) and
// inputs data-field (App.setField), so the panels can be rebuilt freely.

import { REVIEWED } from './labels.js';

const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const fmt = (v, d = 2) => (Number.isFinite(v) ? v.toFixed(d) : '–');
const DEG = 180 / Math.PI;

export const VIS_LABELS = { 1: '0–40%', 2: '40–60%', 3: '60–80%', 4: '80–100%' };

export const TABS = [
  ['all', 'All'], ['review', 'Review'], ['unsure', 'Unsure'], ['rejected', 'Rejected'],
  ['misses', 'Possible misses'], ['regions', 'Regions'],
];
// With several people labelling the chunk.
const SHARED_TABS = [['mine', 'Mine'], ['unclaimed', 'Unclaimed']];

// Who owns the object, short: "you", the email's name, or nothing.
function whoHtml(app, oid) {
  if (!app.shared()) return '';
  const owner = app.labels.owner(oid);
  if (!owner) return '';
  const mine = owner === app.me.user;
  return ` <span class="who ${mine ? 'mine' : ''}" title="${esc(owner)}">${mine ? 'you' : esc(owner.split('@')[0])}</span>`;
}

// ---------------------------------------------------------------- list
export function renderObjectList(app) {
  const L = app.labels, sid = app.sid, ego = app.ego;
  const dist = b => (ego ? Math.hypot(b.x - ego.x, b.y - ego.y) : 0);
  const rows = [];
  for (const [oid, b] of L.frameBoxes(sid)) {
    const o = L.object(oid);
    rows.push({ oid, b, o, d: dist(b) });
  }
  const sugg = app.suggestionItems();
  const counts = {
    all: rows.filter(r => r.b.status !== 'rejected').length,
    review: rows.filter(r => r.b.status === 'draft').length,
    unsure: rows.filter(r => r.b.unsure).length,
    rejected: rows.filter(r => r.b.status === 'rejected').length,
    misses: sugg.length,
    regions: rows.filter(r => r.o.cls_name === 'ignore_region').length,
    mine: rows.filter(r => r.o.owner === app.me.user).length,
    unclaimed: rows.filter(r => !r.o.owner && r.b.status !== 'rejected').length,
  };
  const tab = app.listTab;
  const tabs = document.getElementById('object-tabs');
  tabs.innerHTML = [...TABS, ...(app.shared() ? SHARED_TABS : [])].map(([k, name]) =>
    `<button data-tab="${k}" class="${k === tab ? 'active' : ''}">${name} ${counts[k]}</button>`).join('');
  tabs.onclick = e => {
    const t = e.target.closest('[data-tab]');
    if (t) { app.listTab = t.dataset.tab; renderObjectList(app); }
  };
  const keep = {
    all: r => r.b.status !== 'rejected',
    review: r => r.b.status === 'draft',
    unsure: r => r.b.unsure,
    rejected: r => r.b.status === 'rejected',
    misses: () => false,
    regions: r => r.o.cls_name === 'ignore_region',
    mine: r => r.o.owner === app.me.user,
    unclaimed: r => !r.o.owner && r.b.status !== 'rejected',
  }[tab] || (r => r.b.status !== 'rejected');
  const shown = rows.filter(keep).sort((a, b) => a.d - b.d);
  const selOid = app.selectedOid(), selSug = app.sel?.sugg;
  const order = [];
  let html = '';
  if (selOid && !L.box(sid, selOid) && L.object(selOid)) {
    const o = L.object(selOid);
    html += `<div class="list-head">Selected, not boxed in this frame</div>
      <div class="obj-row selected" data-oid="${selOid}"><span class="dot" style="background:${app.color(o.cls_name)}"></span>
      <span>#${selOid}</span><span>${esc(o.cls_name)}</span><span class="badge">absent</span><span class="dist"></span></div>`;
  }
  if (tab !== 'misses') {
    if (!shown.length) html += `<div class="list-head">nothing here</div>`;
    for (const r of shown) {
      order.push({ oid: r.oid });
      const flags = (r.b.unsure ? ' <b title="unsure">?</b>' : '') + (r.b.visibility ? ` <span class="muted" title="visibility">v${r.b.visibility}</span>` : '');
      html += `<div class="obj-row ${r.oid === selOid ? 'selected' : ''}" data-oid="${r.oid}">
        <span class="dot" style="background:${app.color(r.o.cls_name)}"></span>
        <span>#${r.oid}</span><span>${esc(r.o.cls_name)}${flags}${whoHtml(app, r.oid)}</span>
        <span class="badge ${r.b.status}">${r.b.status}</span><span class="dist">${fmt(r.d, 0)} m</span></div>`;
    }
  }
  if (tab === 'misses' || tab === 'all') {
    if (sugg.length) html += `<div class="list-head">Possible misses (no label covers them)</div>`;
    for (const s of sugg.sort((a, b) => dist(a.box) - dist(b.box))) {
      order.push({ sugg: s.sugId });
      const src = s.src.kind === 'detector' ? `det ${fmt(s.src.score, 2)}` : `prop${s.src.verified ? ' ✓' : ''}`;
      html += `<div class="obj-row ${s.sugId === selSug ? 'selected' : ''}" data-sugg="${esc(s.sugId)}">
        <span class="dot" style="background:#ce93d8"></span><span>${src}</span><span>${esc(s.src.cls || '?')}</span>
        <span class="badge miss">miss?</span><span class="dist">${fmt(dist(s.box), 0)} m</span></div>`;
    }
  }
  app.listOrder = order;
  const list = document.getElementById('object-list');
  list.innerHTML = html;
  list.onclick = e => {
    const r = e.target.closest('.obj-row');
    if (!r) return;
    if (r.dataset.oid) app.select({ oid: r.dataset.oid });
    else if (r.dataset.sugg) app.select({ sugg: r.dataset.sugg });
  };
  list.ondblclick = () => app.action('focus');
  list.querySelector('.selected')?.scrollIntoView({ block: 'nearest' });
}

// ------------------------------------------------------------ inspector
function classOptions(app, current) {
  return app.meta.classes.map(c =>
    `<option value="${c.name}" ${c.name === current ? 'selected' : ''}>${c.key ? c.key + ' · ' : ''}${c.name}${c.cls ? '' : ' (ignored in eval)'}</option>`).join('');
}

function btn(act, text, title = '', cls = '', extra = '') {
  return `<button data-act="${act}" title="${esc(title)}" class="${cls}" ${extra}>${text}</button>`;
}

export function renderInspector(app) {
  const el = document.getElementById('inspector');
  const L = app.labels, sid = app.sid;
  const editable = app.editable();
  if (app.sel?.sugg) { el.innerHTML = suggestionHtml(app); bind(app, el); return; }
  const oid = app.selectedOid();
  const o = oid && L.object(oid);
  if (!o) { el.innerHTML = frameHtml(app); bind(app, el); return; }
  const b = L.box(sid, oid);
  const obs = L.objectBoxes(oid);
  const tally = { draft: 0, accepted: 0, edited: 0, interp: 0, rejected: 0 };
  for (const [, , bb] of obs) tally[bb.status]++;
  const motion = L.computedMotion(oid);
  const range = app.timeline.range;
  const locked = L.lockReason(oid);
  const dis = editable && !locked ? '' : 'disabled';
  let h = `<h3><span class="dot" style="display:inline-block;width:12px;height:12px;border-radius:50%;background:${app.color(o.cls_name)}"></span>
    #${oid} ${esc(o.cls_name)} ${b ? `<span class="badge ${b.status}">${b.status}</span>` : '<span class="badge">not in this frame</span>'}</h3>
    <div class="muted" style="font-size:11px">from ${esc(o.origin)} · ${obs.length} frames: ${Object.entries(tally).filter(([, n]) => n).map(([k, n]) => `${n} ${k}`).join(', ')}</div>`;
  if (o.front_unverified) {
    h += `<div class="warn-box">The pipeline didn't know which end is the front of this track. Check the
      arrow / front X; ${btn('flipAll', 'Flip whole track', 'Turn every box of the object 180°', '', dis)} ${btn('frontOk', 'Front is right', '', '', dis)}</div>`;
  }
  if (app.shared()) h += ownerHtml(app, oid);
  if (locked) h += `<div class="warn-box">${esc(locked)}</div>`;
  else if (!editable) h += `<div class="warn-box">${app.frameLockReason()}</div>`;
  if (b) {
    h += `<h4>This frame</h4><div class="row">`;
    if (b.status === 'draft') h += btn('accept', 'Accept ⏎', 'Accept the box as it is (Enter)', 'primary', dis);
    if (b.status === 'rejected') h += btn('restore', 'Restore', 'Not a false detection after all', '', dis);
    else h += btn('reject', L.fromDraft(oid) ? 'Reject ⌫' : 'Delete ⌫', 'False detection in this frame (Delete)', 'danger', dis);
    h += btn('snap', 'Snap F', 'Move onto the points, size kept (F)', '', dis)
      + btn('tight', 'Tight ⇧F', 'Resize to the points (Shift+F); changes the size for all frames', '', dis)
      + btn('heading', 'Heading G', 'Fit the heading to the points (G)', '', dis)
      + btn('flip', 'Flip B', 'Turn 180° (B)', '', dis) + `</div>`;
    h += `<div class="grid3">
      <label>x <input type="number" step="0.05" data-field="x" value="${fmt(b.x, 2)}" ${dis}></label>
      <label>y <input type="number" step="0.05" data-field="y" value="${fmt(b.y, 2)}" ${dis}></label>
      <label>z <input type="number" step="0.05" data-field="z" value="${fmt(b.z, 2)}" ${dis}></label>
      <label>yaw ° <input type="number" step="0.5" data-field="yaw" value="${fmt(b.yaw * DEG, 1)}" ${dis}></label>
      <label>range m <input disabled value="${app.ego ? fmt(Math.hypot(b.x - app.ego.x, b.y - app.ego.y), 1) : ''}"></label>
      <label>points <input disabled value="${app.pointsInSelected()}"></label></div>`;
    if (o.cls_name !== 'ignore_region') {
      h += `<h4>Visibility in the cameras</h4><div class="row"><span class="seg">
        ${[null, 1, 2, 3, 4].map(v => `<button data-act="vis" data-v="${v ?? ''}" class="${b.visibility === v ? 'active' : ''}" title="${v ? VIS_LABELS[v] + ' visible (Shift+' + v + ')' : 'not set'}" ${dis}>${v ? `${v}` : '–'}</button>`).join('')}
        </span><select data-field="visScope" title="Which boxes a visibility click sets">
          ${[['frame', 'this frame'], ['forward', 'from here on'], ['all', 'whole object']].map(([k, t]) => `<option value="${k}" ${app.visScope === k ? 'selected' : ''}>${t}</option>`).join('')}
        </select></div>
        <div class="muted" style="font-size:11px">${b.visibility ? VIS_LABELS[b.visibility] + ' of the object visible' : 'nuScenes bins: 1 = 0–40 %, 2 = 40–60 %, 3 = 60–80 %, 4 = 80–100 %'}</div>`;
    }
    h += `<h4>Review</h4><div class="row"><label><input type="checkbox" data-field="unsure" ${b.unsure ? 'checked' : ''} ${dis}> unsure (U) — evaluation ignores this box</label></div>
      <textarea data-field="note" placeholder="note on this box" ${dis}>${esc(b.note)}</textarea>`;
  } else {
    h += `<h4>This frame</h4><div class="row">${btn('addHere', 'Add box here H', 'Box this object in this frame from its nearest boxes (H)', 'primary', dis)}</div>`;
  }
  h += `<h4>Object (all frames)</h4>
    <div class="row"><select data-field="cls_name" ${dis}>${classOptions(app, o.cls_name)}</select>
      ${btn('classSize', 'Class size', 'Reset the size to the class default', '', dis)}</div>
    <div class="grid3">
      <label>length <input type="number" step="0.05" min="0.05" data-field="l" value="${fmt(o.size[0])}" ${dis}></label>
      <label>width <input type="number" step="0.05" min="0.05" data-field="w" value="${fmt(o.size[1])}" ${dis}></label>
      <label>height <input type="number" step="0.05" min="0.05" data-field="h" value="${fmt(o.size[2])}" ${dis}></label></div>`;
  if (o.cls_name !== 'ignore_region') {
    h += `<div class="row">motion <select data-field="motion_override" ${dis}>
        <option value="" ${!o.motion_override ? 'selected' : ''}>auto: ${motion || 'not enough boxes'}</option>
        <option value="parked" ${o.motion_override === 'parked' ? 'selected' : ''}>parked</option>
        <option value="moving" ${o.motion_override === 'moving' ? 'selected' : ''}>moving</option></select>
      <span class="muted" style="font-size:11px">auto: moved ≥ ${app.meta.motion_rule.max_net_m} m or ≥ ${app.meta.motion_rule.max_speed_mps} m/s</span></div>`;
  }
  h += `<div class="row">
      ${btn('acceptTrack', 'Accept track ⇧⏎', 'Accept every draft of this object (Shift+Enter)', '', dis)}
      ${btn('rejectTrack', L.fromDraft(oid) ? 'Reject track ⇧⌫' : 'Delete object ⇧⌫', 'The whole object is a false detection (Shift+Delete)', 'danger', dis)}</div>
    <div class="row">
      ${btn('propagate', 'Next frame P', 'Carry the box to the next frame and go there (P)', '', dis)}
      ${btn('propagateBack', 'Prev frame ⇧P', 'Carry the box to the previous frame and go there (Shift+P)', '', dis)}
      ${btn('interpolate', 'Interpolate I', 'Fill frames between reviewed boxes where there is no box (I)', '', dis)}
      ${btn('interpolateDrafts', '… over drafts ⇧I', 'Same, also replacing drafts between them (Shift+I)', '', dis)}</div>
    <div class="row">
      ${btn('jumpFirst', '|◀', 'First box')}${btn('jumpPrev', '◀', 'Previous box of this object')}
      ${btn('jumpNext', '▶', 'Next box of this object')}${btn('jumpLast', '▶|', 'Last box')}
      ${btn('focus', 'Focus O', 'Centre the 3D view on it (O)')}</div>
    <h4>Life span</h4>
    <div class="row">
      ${btn('trimBefore', 'Delete earlier boxes', 'The object doesn\'t exist before this frame: remove its boxes there', 'danger', dis)}
      ${btn('trimAfter', 'Delete later boxes', 'The object doesn\'t exist after this frame: remove its boxes there', 'danger', dis)}</div>
    <h4>Identity</h4>
    <div class="row">
      ${btn('reassignFrame', 'This frame → #…', 'This frame\'s box belongs to another object', '', dis)}
      ${btn('reassignForward', 'From here → #…', 'This and later frames belong to another object (an ID switch)', '', dis)}</div>
    <div class="row">
      ${btn('split', 'Split here', 'This and later frames become a new object', '', dis)}
      ${btn('merge', 'Merge into #…', 'Every box of this object moves to another one', '', dis)}
      ${btn('copyRange', `Copy to range${range ? ` ${Math.min(...range)}–${Math.max(...range)}` : ''}`, 'Copy this box to every frame of the timeline range (shift-click the timeline); for static objects and regions', '', range && b && !dis ? '' : 'disabled')}</div>
    <div class="row">${btn('deleteObject', 'Delete object', 'Remove the object and all its boxes', 'danger', dis)}</div>`;
  el.innerHTML = h;
  bind(app, el);
}

// The object's owner and what this user can do about it.
function ownerHtml(app, oid) {
  const L = app.labels, owner = L.owner(oid), me = app.me;
  let h = `<div class="row">owner <b title="${esc(owner || '')}">${owner ? (owner === me.user ? 'you' : esc(owner)) : 'nobody'}</b> `;
  if (!owner) h += btn('claim', 'Claim', 'Make it yours: only you (and reviewers) change it. Changing an unclaimed object claims it too.', 'primary');
  else if (owner === me.user) h += btn('release', 'Release', 'Give it back: anyone can claim it');
  if (me.role === 'admin') h += btn('assign', 'Assign…', 'Give it to someone (an email)');
  return `${h}</div>`;
}

function suggestionHtml(app) {
  const s = app.selectedSuggestion();
  if (!s) return frameHtml(app);
  const src = s.src;
  const dis = app.editable() ? '' : 'disabled';
  return `<h3><span class="badge miss">possible miss</span> ${esc(src.kind === 'detector' ? 'BEVFusion box' : 'fused proposal')}</h3>
    <div class="kv">
      <span>class</span><span>${esc(src.cls || 'none')}</span>
      <span>score</span><span>${fmt(src.score, 2)}</span>
      ${src.lidar_points != null ? `<span>LiDAR points</span><span>${src.lidar_points}</span>` : ''}
      ${src.verified != null ? `<span>LiDAR-verified</span><span>${src.verified ? 'yes' : 'no'}</span>` : ''}
      <span>size</span><span>${fmt(s.size[0])} × ${fmt(s.size[1])} × ${fmt(s.size[2])} m</span>
      <span>range</span><span>${app.ego ? fmt(Math.hypot(s.box.x - app.ego.x, s.box.y - app.ego.y), 1) : ''} m</span>
    </div>
    <p class="muted" style="font-size:12px">No label in this frame covers it. If it is a real object the
      pipeline missed, adopt it (then fix the box); if it belongs to an object labelled in other frames, adopt
      it and use “Merge into #…”. Otherwise dismiss it.</p>
    <div class="row">${btn('adopt', 'Adopt as new object ⏎', 'Enter', 'primary', dis)}
    <select data-field="adoptClass" ${dis}>${classOptions(app, app.adoptClassFor(src))}</select></div>
    <div class="row">${btn('dismiss', 'Dismiss ⌫', 'Not an object (Delete)', 'danger', dis)}</div>`;
}

function frameHtml(app) {
  const L = app.labels, sid = app.sid;
  const f = L.frame(sid);
  const c = L.frameCounts(sid);
  const p = L.progress();
  const dis = app.editable() ? '' : 'disabled';
  const range = app.timeline.range;
  const rev = L.privileged; // marks frames done, accepts anyone's drafts
  const revDis = rev && L.owned(sid) ? '' : 'disabled';
  const revTip = rev ? '' : ' (reviewers only)';
  return `<h3>Frame ${app.frameIdx}</h3>
    <div class="kv">
      <span>state</span><span>${!f.owned ? 'owned by the neighbouring chunk' : f.done ? 'done' : 'open'}</span>
      <span>boxes</span><span>${c.draft} draft · ${c.accepted} accepted · ${c.edited} edited · ${c.interp} interp · ${c.rejected} rejected</span>
      <span>possible misses</span><span>${app.suggestionItems().length}</span>
      <span>chunk</span><span>${p.done} / ${p.owned} frames done · ${p.drafts} drafts left</span>
    </div>
    <h4>This frame</h4>
    <div class="row">${btn('acceptFrame', rev ? 'Accept all drafts' : 'Accept my drafts', rev ? 'Accept every draft in this frame' : 'Accept the drafts of your objects in this frame', '', dis)}
      ${btn('toggleDone', f.done ? 'Reopen frame M' : 'Mark done M', `Every object in the frame is labelled (M)${revTip}`, f.done ? '' : 'primary', revDis)}</div>
    <h4>Timeline range ${range ? `${Math.min(...range)}–${Math.max(...range)}` : '(shift-click the timeline)'}</h4>
    <div class="row">${btn('rangeDone', 'Mark range done', revTip, '', range && rev ? '' : 'disabled')}
      ${btn('rangeOpen', 'Reopen range', revTip, '', range && rev ? '' : 'disabled')}
      ${btn('clearRange', 'Clear range', '', '', range ? '' : 'disabled')}</div>
    <h4>Next</h4>
    <div class="row">${btn('nextReview', 'Next frame to review ⇟', 'Next owned frame with drafts or not done (PageDown)')}
      ${btn('newBox', 'New box N', 'Click a point to box the object there (N)', '', dis)}</div>
    <p class="muted" style="font-size:12px">Select a box in the 3D view, a camera image or the list.
      <kbd>?</kbd> lists every shortcut.</p>`;
}

function bind(app, el) {
  el.onclick = e => {
    const a = e.target.closest('[data-act]');
    if (a && !a.disabled) app.action(a.dataset.act, a.dataset);
  };
  el.onchange = e => {
    const f = e.target.dataset.field;
    if (!f) return;
    const v = e.target.type === 'checkbox' ? e.target.checked : e.target.value;
    app.setField(f, v);
  };
}

// ------------------------------------------------------------- settings
export function renderSettings(app, el) {
  const s = app.settings;
  const sel = (k, opts) => `<select data-set="${k}">${opts.map(([v, t]) => `<option value="${v}" ${String(s[k]) === String(v) ? 'selected' : ''}>${t}</option>`).join('')}</select>`;
  const chk = k => `<input type="checkbox" data-set="${k}" ${s[k] ? 'checked' : ''}>`;
  const num = (k, min, max, step) => `<input type="number" data-set="${k}" min="${min}" max="${max}" step="${step}" value="${s[k]}">`;
  el.innerHTML = `
    <div class="row"><span>Point colour</span>${sel('colorMode', [['height', 'height'], ['intensity', 'intensity'], ['dynamic', 'dynamic (Step B)'], ['mono', 'plain']])}</div>
    <div class="row"><span>Point size [ ]</span>${num('pointSize', 1, 8, 0.5)}</div>
    <div class="row"><span>Colour points in boxes</span>${chk('inBoxColor')}</div>
    <div class="row"><span>Dim ground</span>${chk('dimGround')}</div>
    <div class="row"><span>Accumulate ± frames</span>${num('accumulate', 0, 10, 1)}</div>
    <div class="row"><span>Follow</span>${sel('frameMode', [['ego', 'the ego (view moves with it)'], ['world', 'the world (view fixed)']])}</div>
    <div class="row"><span>Box labels</span>${chk('showLabels')}</div>
    <div class="row"><span>Show rejected boxes</span>${chk('showRejected')}</div>
    <hr>
    <div class="row"><span>Possible misses (K)</span>${chk('showSuggestions')}</div>
    <div class="row"><span>· detector boxes, min score</span>${chk('showDetector')}${num('detScore', 0.05, 1, 0.05)}</div>
    <div class="row"><span>· fused proposals</span>${chk('showProposals')}</div>
    <hr>
    <div class="row"><span>LiDAR on image (L)</span>${chk('lidarOnImage')}</div>
    <div class="row"><span>· include ground</span>${chk('lidarGround')}</div>
    <div class="row"><span>Playback speed</span>${sel('playSpeed', [[0.5, '0.5×'], [1, '1×'], [2, '2×'], [4, '4×']])}</div>`;
  el.onchange = e => {
    const k = e.target.dataset.set;
    if (!k) return;
    let v = e.target.type === 'checkbox' ? e.target.checked : e.target.value;
    if (e.target.type === 'number' || k === 'playSpeed') v = Number(v);
    app.setSetting(k, v);
  };
}

// ---------------------------------------------------------- menu, toast
export function showMenu(x, y, entries) {
  const m = document.getElementById('context-menu');
  m.innerHTML = entries.map((e, i) => (e === '-' ? '<hr>'
    : `<div data-i="${i}">${e.color ? `<span><span class="sw" style="background:${e.color}"></span>${esc(e.label)}</span>` : `<span>${esc(e.label)}</span>`}<span class="muted">${esc(e.key || '')}</span></div>`)).join('');
  m.hidden = false;
  const r = m.getBoundingClientRect();
  m.style.left = `${Math.min(x, window.innerWidth - r.width - 4)}px`;
  m.style.top = `${Math.min(y, window.innerHeight - r.height - 4)}px`;
  m.onclick = e => {
    const d = e.target.closest('[data-i]');
    if (!d) return;
    hideMenu();
    entries[Number(d.dataset.i)].action();
  };
}

export function hideMenu() { document.getElementById('context-menu').hidden = true; }

let toastTimer = null;
export function toast(msg, bad = false) {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.className = `show${bad ? ' bad' : ''}`;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.className = ''; }, bad ? 5000 : 2200);
}

export function showModal(html) {
  const back = document.getElementById('modal-back');
  document.getElementById('modal').innerHTML = `${html}<div class="row" style="margin-top:12px;text-align:right"><button id="modal-close">Close</button></div>`;
  back.hidden = false;
  document.getElementById('modal-close').onclick = hideModal;
  back.onclick = e => { if (e.target === back) hideModal(); };
}

export function hideModal() { document.getElementById('modal-back').hidden = true; }

export function helpHtml() {
  const k = (keys, what) => `<tr><td>${keys.split(' ').map(x => `<kbd>${esc(x)}</kbd>`).join(' ')}</td><td>${what}</td></tr>`;
  return `<h2>Shortcuts</h2><div class="help-cols"><table>
    <tr><td colspan="2" class="muted">Frames</td></tr>
    ${k(', .', 'previous / next frame')}
    ${k('< >', '10 frames back / forward')}
    ${k('Home End', 'first / last owned frame')}
    ${k('PgDn PgUp', 'next / previous frame to review')}
    ${k('Space', 'play / pause')}
    ${k('M', 'mark the frame done (accepts its remaining drafts)')}
    <tr><td colspan="2" class="muted">Selecting</td></tr>
    ${k('Tab ⇧Tab', 'next / previous object in the list')}
    ${k('Esc', 'deselect, leave new-box mode, close menus')}
    ${k('O', 'centre the 3D view on the selection')}
    ${k('V', '3D / bird\'s-eye view')}
    <tr><td colspan="2" class="muted">Reviewing</td></tr>
    ${k('Enter', 'accept the draft / adopt the possible miss')}
    ${k('⇧Enter', 'accept every draft of the object')}
    ${k('Del', 'reject (false detection) / dismiss')}
    ${k('⇧Del', 'reject the whole track')}
    ${k('U', 'unsure (evaluation ignores the box)')}
    ${k('⇧1 ⇧2 ⇧3 ⇧4', 'visibility 0–40 / 40–60 / 60–80 / 80–100 %')}
    </table><table>
    <tr><td colspan="2" class="muted">Drawing and fixing</td></tr>
    ${k('N', 'new box: click a point of the object')}
    ${k('1 … 9 0', 'class of the selection (0 = ignore region)')}
    ${k('W S', 'move forward / back along the box (⇧ ×5)')}
    ${k('A D', 'move left / right')}
    ${k('H', 'add the selected object\'s box in this frame')}
    ${k('X Z', 'up / down (⇧ ×5)')}
    ${k('Q E', 'turn left / right 0.5° (⇧ 3°)')}
    ${k('F', 'snap onto the points, size kept')}
    ${k('⇧F', 'tight fit to the points (resizes)')}
    ${k('G', 'fit the heading to the points')}
    ${k('B', 'flip 180°')}
    ${k('P ⇧P', 'carry the box to the next / previous frame (holding P stops where the LiDAR has nothing in the box)')}
    ${k('I ⇧I', 'interpolate between reviewed boxes (⇧: over drafts)')}
    ${k('Ctrl+Z Ctrl+⇧Z', 'undo / redo')}
    ${k('[ ]', 'smaller / larger points')}
    ${k('K L', 'possible misses / LiDAR on the image')}
    </table></div>
    <p class="muted">In the 3D view: left-drag orbits, right-drag pans, wheel zooms, double-click centres on a box;
      drag the selected box to move it; right-click for a menu. In the top / side / rear views drag an edge
      (the opposite face stays), a corner, the inside, or the ⟳ knob.</p>
    <h2>Workflow</h2><ol>
      <li><b>Tracks.</b> Drafts (dashed) are the pipeline's labels. Pick one in the Review list, scrub its row
        in the timeline. Fix boxes where they are off; <kbd>⇧Enter</kbd> accepts the rest of the track,
        <kbd>⇧Del</kbd> rejects a false track, “Delete later / earlier boxes” ends or starts it at the frame on show. Fix ID switches with “From here → #…”, “Split here”, “Merge into”.</li>
      <li><b>Misses.</b> Possible misses (purple) are detector boxes and proposals no label covers.
        Adopt real ones; draw others with <kbd>N</kbd>. Carry a box through frames with <kbd>P</kbd>,
        or set it every ~10 frames and press <kbd>I</kbd>.</li>
      <li><b>Regions.</b> Where objects can't be labelled (a far lot, a crowd), draw an ignore region
        (class 0) and copy it over the frames with a timeline range.</li>
      <li><b>Done.</b> Mark frames done (<kbd>M</kbd>, or a range). Only done frames are exported, and each
        done frame counts as completely labelled: anything predicted there that is not labelled is a false positive.</li>
      <li><b>Export</b> writes every chunk's done frames to gt_boxes (source “annotator”).</li></ol>
    <h2>Labelling together</h2>
    <p>When several people label a chunk, each object (all its boxes) has an owner. Claim objects
      (or just change an unclaimed one) and only you change them; others see your changes within a few
      seconds. Reviewers mark frames done; a done frame's boxes are locked until a reviewer reopens it.
      The Mine / Unclaimed tabs list what is yours and what is still free.</p>`;
}

export { REVIEWED };
