// Box math, fitting boxes to points, and camera projection.
//
// Coordinates are the chunk's world frame shifted by its origin (metres). A
// box is {x, y, z, yaw} (centre, heading of its front = +x in its own frame)
// with its object's size [l, w, h]. Point buffers are Float32Array rows of
// STRIDE floats: x, y, z, intensity, flags (GROUND_BIT, DYNAMIC_BIT).

export const STRIDE = 5;
export const GROUND_BIT = 1;
export const DYNAMIC_BIT = 2;
export const TAU = Math.PI * 2;
export const DEG = Math.PI / 180;

export function wrapAngle(a) {
  a = (a + Math.PI) % TAU;
  if (a < 0) a += TAU;
  return a - Math.PI;
}

export function lerpAngle(a, b, t) {
  return a + wrapAngle(b - a) * t;
}

export function isGround(pts, i) {
  return (pts[i * STRIDE + 4] & GROUND_BIT) !== 0;
}

// World → box frame (q) and back.
export function toBox(box, x, y, z) {
  const c = Math.cos(box.yaw), s = Math.sin(box.yaw);
  const dx = x - box.x, dy = y - box.y;
  return [c * dx + s * dy, -s * dx + c * dy, z - box.z];
}

export function fromBox(box, qx, qy, qz) {
  const c = Math.cos(box.yaw), s = Math.sin(box.yaw);
  return [box.x + c * qx - s * qy, box.y + s * qx + c * qy, box.z + qz];
}

// The world-frame shift of a box-frame displacement.
export function boxDelta(yaw, dqx, dqy) {
  const c = Math.cos(yaw), s = Math.sin(yaw);
  return [c * dqx - s * dqy, s * dqx + c * dqy];
}

// Corner i: x sign from bit 0, y from bit 1, z from bit 2 (set = +).
export function corners(box, size) {
  const out = [];
  for (let i = 0; i < 8; i++) {
    out.push(fromBox(box,
      (i & 1 ? 0.5 : -0.5) * size[0],
      (i & 2 ? 0.5 : -0.5) * size[1],
      (i & 4 ? 0.5 : -0.5) * size[2]));
  }
  return out;
}

export const EDGES = [
  [0, 1], [2, 3], [4, 5], [6, 7],
  [0, 2], [1, 3], [4, 6], [5, 7],
  [0, 4], [1, 5], [2, 6], [3, 7],
];
// The front face's diagonals (corners with +x), drawn as an X.
export const FRONT_X = [[1, 7], [3, 5]];

export function inside(box, size, x, y, z, margin = 0) {
  const q = toBox(box, x, y, z);
  return Math.abs(q[0]) <= size[0] / 2 + margin
    && Math.abs(q[1]) <= size[1] / 2 + margin
    && Math.abs(q[2]) <= size[2] / 2 + margin;
}

export function insideBev(box, size, x, y, margin = 0) {
  const q = toBox(box, x, y, box.z);
  return Math.abs(q[0]) <= size[0] / 2 + margin && Math.abs(q[1]) <= size[1] / 2 + margin;
}

// Indices of points inside the box grown by margin (m); ground points
// excluded unless withGround.
export function pointsIn(pts, box, size, margin = 0, withGround = false) {
  const n = pts.length / STRIDE;
  const r = Math.hypot(size[0], size[1]) / 2 + margin;
  const out = [];
  const c = Math.cos(box.yaw), s = Math.sin(box.yaw);
  const hl = size[0] / 2 + margin, hw = size[1] / 2 + margin, hh = size[2] / 2 + margin;
  for (let i = 0; i < n; i++) {
    const o = i * STRIDE;
    const dx = pts[o] - box.x, dy = pts[o + 1] - box.y;
    if (Math.abs(dx) > r || Math.abs(dy) > r) continue;
    if (!withGround && (pts[o + 4] & GROUND_BIT)) continue;
    const qx = c * dx + s * dy, qy = -s * dx + c * dy, qz = pts[o + 2] - box.z;
    if (Math.abs(qx) <= hl && Math.abs(qy) <= hw && Math.abs(qz) <= hh) out.push(i);
  }
  return out;
}

// Median height of ground points within r of (x, y); null when there are none.
export function groundZ(pts, x, y, r = 3) {
  const n = pts.length / STRIDE;
  const zs = [];
  for (let i = 0; i < n; i++) {
    const o = i * STRIDE;
    if (!(pts[o + 4] & GROUND_BIT)) continue;
    const dx = pts[o] - x, dy = pts[o + 1] - y;
    if (dx * dx + dy * dy <= r * r) zs.push(pts[o + 2]);
  }
  if (!zs.length) return null;
  zs.sort((a, b) => a - b);
  return zs[zs.length >> 1];
}

// Zhang et al.'s L-shape closeness score of a 2D point set at angle th.
function closeness(xy, th) {
  const c = Math.cos(th), s = Math.sin(th);
  const n = xy.length / 2;
  const a = new Float64Array(n), b = new Float64Array(n);
  let amin = Infinity, amax = -Infinity, bmin = Infinity, bmax = -Infinity;
  for (let i = 0; i < n; i++) {
    a[i] = c * xy[2 * i] + s * xy[2 * i + 1];
    b[i] = -s * xy[2 * i] + c * xy[2 * i + 1];
    amin = Math.min(amin, a[i]); amax = Math.max(amax, a[i]);
    bmin = Math.min(bmin, b[i]); bmax = Math.max(bmax, b[i]);
  }
  let score = 0;
  for (let i = 0; i < n; i++) {
    const d1 = Math.min(amax - a[i], a[i] - amin);
    const d2 = Math.min(bmax - b[i], b[i] - bmin);
    score += 1 / Math.max(Math.min(d1, d2), 0.01);
  }
  return { score, amin, amax, bmin, bmax };
}

// The heading (within ±span of yaw) whose rectangle fits the points best.
export function bestHeading(xy, yaw, span = 25 * DEG, step = 0.5 * DEG) {
  let best = { th: yaw, score: -Infinity };
  for (let th = yaw - span; th <= yaw + span + 1e-9; th += step) {
    const r = closeness(xy, th);
    if (r.score > best.score) best = { th, score: r.score };
  }
  return best.th;
}

// Points near a box (non-ground, box grown by margin) as BEV xy and z.
function nearBox(pts, box, size, margin) {
  const idx = pointsIn(pts, box, [size[0], size[1], size[2]], margin);
  const xy = new Float64Array(idx.length * 2), z = new Float64Array(idx.length);
  idx.forEach((i, k) => {
    xy[2 * k] = pts[i * STRIDE]; xy[2 * k + 1] = pts[i * STRIDE + 1]; z[k] = pts[i * STRIDE + 2];
  });
  return { xy, z, n: idx.length };
}

function extents(xy, z, box) {
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity, z0 = Infinity, z1 = -Infinity;
  for (let k = 0; k < z.length; k++) {
    const q = toBox(box, xy[2 * k], xy[2 * k + 1], z[k]);
    x0 = Math.min(x0, q[0]); x1 = Math.max(x1, q[0]);
    y0 = Math.min(y0, q[1]); y1 = Math.max(y1, q[1]);
    z0 = Math.min(z0, q[2]); z1 = Math.max(z1, q[2]);
  }
  return { x0, x1, y0, y1, z0, z1 };
}

// How far outside a box snapping looks for its points (m): a box dragged
// roughly into place is within it; a neighbour parked alongside mostly isn't.
const SNAP_MARGIN = 0.6;

// Keep size and heading; move the box onto the points around it. On each
// horizontal axis the face toward the ego is the observed one, so it is put
// on the nearest returns and the box extends away from the ego; the bottom
// goes on the lowest return (or the ground there, if lower).
export function snap(pts, box, size, ego) {
  const near = nearBox(pts, box, size, SNAP_MARGIN);
  if (near.n < 3) return null;
  const e = extents(near.xy, near.z, box);
  const qe = toBox(box, ego.x, ego.y, box.z);
  const axis = (lo, hi, len, egoq) => {
    if (hi - lo >= len) return (lo + hi) / 2;
    return egoq > 0 ? hi - len / 2 : lo + len / 2;
  };
  const cx = axis(e.x0, e.x1, size[0], qe[0]);
  const cy = axis(e.y0, e.y1, size[1], qe[1]);
  const [x, y] = fromBox(box, cx, cy, 0);
  const g = groundZ(pts, x, y, 2.5);
  const bottom = g === null ? box.z + e.z0 : Math.min(box.z + e.z0, g);
  return { ...box, x, y, z: bottom + size[2] / 2 };
}

// The box resized to the points around it (heading kept).
export function tight(pts, box, size) {
  const near = nearBox(pts, box, size, 0.3);
  if (near.n < 3) return null;
  const e = extents(near.xy, near.z, box);
  const g = groundZ(pts, box.x, box.y, 2.5);
  const z0 = g === null ? e.z0 : Math.min(e.z0, g - box.z);
  const s = [Math.max(e.x1 - e.x0, 0.2), Math.max(e.y1 - e.y0, 0.2), Math.max(e.z1 - z0, 0.2)];
  const [x, y] = fromBox(box, (e.x0 + e.x1) / 2, (e.y0 + e.y1) / 2, 0);
  return { box: { ...box, x, y, z: box.z + (z0 + e.z1) / 2 }, size: s };
}

// Heading search around the current one, then snap.
export function autoHeading(pts, box, size, ego) {
  const near = nearBox(pts, box, size, SNAP_MARGIN);
  if (near.n < 5) return null;
  const yaw = bestHeading(near.xy, box.yaw);
  const turned = { ...box, yaw };
  return snap(pts, turned, size, ego) || turned;
}

// A new box around the object under a clicked point: grow the connected
// non-ground returns from the click, fit a rectangle (L-shape closeness),
// extend it to the class size away from the ego where only the near face
// was seen, and stand it on the ground.
export function boxFromClick(pts, click, prior, ego) {
  const n = pts.length / STRIDE;
  const reach = Math.max(prior[0], prior[1]) * 0.8 + 1.0;
  const link = Math.max(prior[0], prior[1]) > 2 ? 0.6 : 0.35;
  const cand = [];
  for (let i = 0; i < n; i++) {
    const o = i * STRIDE;
    if (pts[o + 4] & GROUND_BIT) continue;
    const dx = pts[o] - click[0], dy = pts[o + 1] - click[1];
    if (dx * dx + dy * dy > reach * reach) continue;
    if (Math.abs(pts[o + 2] - click[2]) > 3) continue;
    cand.push(i);
  }
  const fallback = () => {
    const g = groundZ(pts, click[0], click[1]);
    const bottom = g === null ? click[2] - prior[2] / 2 : g;
    return { box: { x: click[0], y: click[1], z: bottom + prior[2] / 2, yaw: wrapAngle(ego.yaw) }, size: [...prior] };
  };
  if (cand.length < 3) return fallback();
  // Region growing on a hash grid of cell size `link`.
  const key = (x, y) => `${Math.floor(x / link)},${Math.floor(y / link)}`;
  const grid = new Map();
  for (const i of cand) {
    const k = key(pts[i * STRIDE], pts[i * STRIDE + 1]);
    if (!grid.has(k)) grid.set(k, []);
    grid.get(k).push(i);
  }
  let seed = cand[0], bd = Infinity;
  for (const i of cand) {
    const o = i * STRIDE;
    const d = Math.hypot(pts[o] - click[0], pts[o + 1] - click[1], pts[o + 2] - click[2]);
    if (d < bd) { bd = d; seed = i; }
  }
  const seen = new Set([seed]);
  const queue = [seed];
  while (queue.length) {
    const i = queue.pop();
    const o = i * STRIDE;
    const gx = Math.floor(pts[o] / link), gy = Math.floor(pts[o + 1] / link);
    for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) {
      for (const j of grid.get(`${gx + a},${gy + b}`) || []) {
        if (seen.has(j)) continue;
        const p = j * STRIDE;
        if (Math.hypot(pts[p] - pts[o], pts[p + 1] - pts[o + 1], pts[p + 2] - pts[o + 2]) <= link) {
          seen.add(j); queue.push(j);
        }
      }
    }
  }
  const idx = [...seen];
  if (idx.length < 3) return fallback();
  const xy = new Float64Array(idx.length * 2);
  let zmin = Infinity, zmax = -Infinity;
  idx.forEach((i, k) => {
    xy[2 * k] = pts[i * STRIDE]; xy[2 * k + 1] = pts[i * STRIDE + 1];
    zmin = Math.min(zmin, pts[i * STRIDE + 2]); zmax = Math.max(zmax, pts[i * STRIDE + 2]);
  });
  // Best rectangle angle in [0, 90°).
  let best = null;
  for (let th = 0; th < Math.PI / 2; th += 1 * DEG) {
    const r = closeness(xy, th);
    if (!best || r.score > best.score) best = { ...r, th };
  }
  let yaw = best.th, len = best.amax - best.amin, wid = best.bmax - best.bmin;
  let ca = (best.amin + best.amax) / 2, cb = (best.bmin + best.bmax) / 2;
  const turn = () => { // swap the rectangle's axes (heading +90°)
    yaw += Math.PI / 2;
    [len, wid] = [wid, len];
    [ca, cb] = [cb, -ca];
  };
  if (wid > len) turn(); // the long side is the heading
  // One face seen (a thin line of returns): it is the object's end, not its
  // side, when its length is nearer the class width than the class length.
  if (wid < 0.4 && prior[0] > 1.3 * prior[1] && Math.abs(len - prior[1]) < Math.abs(len - prior[0])) turn();
  // Point the front along the ego's heading (most traffic goes with it).
  if (Math.cos(yaw - ego.yaw) < 0) { yaw += Math.PI; ca = -ca; cb = -cb; }
  yaw = wrapAngle(yaw);
  const c = Math.cos(yaw), s = Math.sin(yaw);
  let cx = c * ca - s * cb, cy = s * ca + c * cb;
  const box = { x: cx, y: cy, z: 0, yaw };
  // Grow each horizontal axis to the class size, away from the ego; evenly
  // on an axis the ego looks along the middle of (it saw neither end).
  const qe = toBox(box, ego.x, ego.y, 0);
  const grow = (obs, want, egoq) => {
    if (obs >= want) return [obs, 0];
    if (Math.abs(egoq) < obs / 2) return [want, 0];
    return [want, (egoq > 0 ? -1 : 1) * (want - obs) / 2];
  };
  const [L, sx] = grow(len, prior[0], qe[0]);
  const [W, sy] = grow(wid, prior[1], qe[1]);
  [cx, cy] = fromBox(box, sx, sy, 0);
  const g = groundZ(pts, cx, cy, 2.5);
  const bottom = g === null ? zmin : Math.min(zmin, g);
  let H = zmax - bottom;
  if (H < prior[2] * 0.5) H = prior[2];
  return { box: { x: cx, y: cy, z: bottom + H / 2, yaw }, size: [L, W, H] };
}

// ------------------------------------------------------------------------
// 4x4 row-major rigid transforms and camera projection.
// ------------------------------------------------------------------------

export function mul4(a, b) {
  const o = new Array(16).fill(0);
  for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) {
    let v = 0;
    for (let k = 0; k < 4; k++) v += a[r * 4 + k] * b[k * 4 + c];
    o[r * 4 + c] = v;
  }
  return o;
}

export function invRigid(m) {
  const o = new Array(16).fill(0);
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) o[r * 4 + c] = m[c * 4 + r];
  for (let r = 0; r < 3; r++) {
    o[r * 4 + 3] = -(o[r * 4] * m[3] + o[r * 4 + 1] * m[7] + o[r * 4 + 2] * m[11]);
  }
  o[15] = 1;
  return o;
}

// One camera image's projection, with the lens models wato_common's
// CameraModel supports (pinhole, plumb_bob / rational_polynomial Brown,
// equidistant / fisheye).
export class Projector {
  constructor(cam, worldTEgo) {
    this.cam = cam;
    this.T = invRigid(mul4(worldTEgo, cam.ego_T_cam));
    this.K = cam.K;
    const d = cam.distortion || [];
    this.fisheye = cam.distortion_model === 'equidistant' || cam.distortion_model === 'fisheye';
    this.d = d;
    this.linear = !this.fisheye && !d.some(v => v !== 0);
    this.width = cam.width || 1;
    this.height = cam.height || 1;
  }

  toCam(x, y, z) {
    const T = this.T;
    return [
      T[0] * x + T[1] * y + T[2] * z + T[3],
      T[4] * x + T[5] * y + T[6] * z + T[7],
      T[8] * x + T[9] * y + T[10] * z + T[11],
    ];
  }

  // Camera coordinates → pixel [u, v], or null behind the camera / folded.
  pixel(p) {
    if (p[2] <= 0.05) return null;
    let xn = p[0] / p[2], yn = p[1] / p[2];
    if (!this.linear) {
      if (this.fisheye) {
        const r = Math.hypot(xn, yn);
        if (r > 0) {
          const th = Math.atan(r), s2 = th * th;
          const [k1, k2, k3, k4] = this.d;
          const thd = th * (1 + s2 * (k1 + s2 * (k2 + s2 * (k3 + s2 * k4))));
          xn *= thd / r; yn *= thd / r;
        }
      } else {
        const d = [0, 0, 0, 0, 0, 0, 0, 0];
        this.d.forEach((v, i) => { d[i] = v; });
        const [k1, k2, p1, p2, k3, k4, k5, k6] = d;
        const r2 = xn * xn + yn * yn;
        const num = 1 + r2 * (k1 + r2 * (k2 + r2 * k3));
        const den = 1 + r2 * (k4 + r2 * (k5 + r2 * k6));
        const radial = num / den;
        if (!(den > 0) || !(radial > 0)) return null;
        const x2 = xn * radial + 2 * p1 * xn * yn + p2 * (r2 + 2 * xn * xn);
        const y2 = yn * radial + p1 * (r2 + 2 * yn * yn) + 2 * p2 * xn * yn;
        xn = x2; yn = y2;
      }
    }
    const K = this.K;
    return [K[0] * xn + K[1] * yn + K[2], K[4] * yn + K[5]];
  }

  project(x, y, z) {
    const p = this.toCam(x, y, z);
    const uv = this.pixel(p);
    return uv ? [uv[0], uv[1], p[2]] : null;
  }

  // A 3D segment as polylines in pixels: clipped at the near plane and
  // sampled so distortion bends it.
  segment(a, b, samples) {
    let p = this.toCam(...a), q = this.toCam(...b);
    const near = 0.1;
    if (p[2] < near && q[2] < near) return null;
    if (p[2] < near || q[2] < near) {
      const t = (near - p[2]) / (q[2] - p[2]);
      const m = [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t, near];
      if (p[2] < near) p = m; else q = m;
    }
    const k = this.linear ? 1 : samples;
    const line = [];
    for (let i = 0; i <= k; i++) {
      const t = i / k;
      const uv = this.pixel([p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t, p[2] + (q[2] - p[2]) * t]);
      if (uv) line.push(uv);
    }
    return line.length > 1 ? line : null;
  }

  // Projected corners' bounding rectangle clipped to the image, or null.
  rect(box, size) {
    let u0 = Infinity, u1 = -Infinity, v0 = Infinity, v1 = -Infinity, any = false;
    for (const c of corners(box, size)) {
      const uv = this.project(...c);
      if (!uv) continue;
      any = true;
      u0 = Math.min(u0, uv[0]); u1 = Math.max(u1, uv[0]);
      v0 = Math.min(v0, uv[1]); v1 = Math.max(v1, uv[1]);
    }
    if (!any) return null;
    u0 = Math.max(u0, 0); v0 = Math.max(v0, 0);
    u1 = Math.min(u1, this.width); v1 = Math.min(v1, this.height);
    if (u1 <= u0 || v1 <= v0) return null;
    return [u0, v0, u1, v1];
  }
}

// A perceptual colour ramp (turbo-like) for t in [0, 1] → [r, g, b] in [0, 1].
export function ramp(t) {
  t = Math.min(1, Math.max(0, t));
  const r = Math.max(0, Math.min(1, 0.13572 + t * (4.6153 + t * (-42.66 + t * (132.13 + t * (-152.95 + t * 59.29))))));
  const g = Math.max(0, Math.min(1, 0.09140 + t * (2.1942 + t * (4.8430 + t * (-14.185 + t * (4.2773 + t * 2.8296))))));
  const b = Math.max(0, Math.min(1, 0.10667 + t * (12.642 + t * (-60.582 + t * (110.36 + t * (-89.903 + t * 27.348))))));
  return [r, g, b];
}

export function hexToRgb(hex) {
  const v = parseInt(hex.slice(1), 16);
  return [((v >> 16) & 255) / 255, ((v >> 8) & 255) / 255, (v & 255) / 255];
}
