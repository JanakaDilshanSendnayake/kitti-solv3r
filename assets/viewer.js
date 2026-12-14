// Solv3R on KITTI: drive-through viewer. Data per sequence in data/<seq>/ (see tools/package_site.py).
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/OrbitControls.js';

window.__viewerBooted = true;
const $ = (id) => document.getElementById(id);
const fmt = (x, d = 0) => Number(x).toLocaleString(undefined, { minimumFractionDigits: d, maximumFractionDigits: d });
const pad6 = (i) => String(i).padStart(6, '0');
const LINK = new URLSearchParams(location.hash.slice(1));
window.addEventListener('hashchange', () => location.reload());

const FILE_MSG = 'Browsers block a page opened straight from disk from reading its data files. Serve the folder instead: ' +
  'python -m http.server, then open http://localhost:8000.';

/* ================================================================== picker */
async function showPicker() {
  const pk = $('picker'); pk.classList.remove('hidden');
  let list;
  try {
    const r = await fetch('data/sequences.json'); if (!r.ok) throw new Error(`HTTP ${r.status}`);
    list = await r.json();
  } catch (e) {
    $('pk-msg').textContent = location.protocol === 'file:' ? FILE_MSG : `Could not load the sequence list (${e.message}).`;
    return;
  }
  const grid = $('pk-grid');
  for (const s of list) {
    const sc = s.scores || {};
    const card = document.createElement('button');
    card.className = 'pk-card'; card.setAttribute('role', 'listitem');
    card.setAttribute('aria-label', `Open ${s.title}`);
    card.innerHTML = `<img loading="lazy" alt="" src="${s.preview}">
      <div class="pk-body">
        <div class="pk-title"><b></b><span>${fmt(s.km, 2)} km · ${fmt(s.raw_frames)} frames</span></div>
        <div class="pk-stats">
          <div><b>${sc.t_rel_percent != null ? fmt(sc.t_rel_percent, 2) + '%' : '–'}</b><span>transl. drift</span></div>
          <div><b>${sc.r_rel_deg_per_100m != null ? fmt(sc.r_rel_deg_per_100m, 2) + '°' : '–'}</b><span>rot. /100 m</span></div>
          <div><b>${sc.ate_m != null ? fmt(sc.ate_m, 1) + ' m' : '–'}</b><span>ATE</span></div>
        </div>
        <div class="pk-go"><span>${fmt(s.points / 1e6, 0)}M points · ${fmt(s.mb, 0)} MB</span><em>Drive →</em></div>
      </div>`;
    card.querySelector('.pk-title b').textContent = s.title;
    card.addEventListener('click', () => { location.hash = `seq=${encodeURIComponent(s.seq)}`; });
    grid.appendChild(card);
  }
  if (!list.length) $('pk-msg').textContent = 'No sequences packaged yet.';
}

/* ================================================================== viewer */
async function startViewer(seq) {
  const base = `data/${encodeURIComponent(seq)}/`;
  const loading = $('loading'); loading.classList.remove('hidden');
  $('load-msg').textContent = `Loading sequence ${seq}…`;
  let D, overviewBuf;
  try {
    const r = await fetch(base + 'meta.json'); if (!r.ok) throw new Error(`meta.json: HTTP ${r.status}`);
    D = await r.json();
    $('load-msg').textContent = `Loading the overview of ${D.title} (${fmt(D.overview.bytes / 1e6, 1)} MB)…`;
    const o = await fetch(base + D.overview.file); if (!o.ok) throw new Error(`overview: HTTP ${o.status}`);
    overviewBuf = await o.arrayBuffer();
    try {                                   // per-sequence viewer defaults from the sequence list (optional)
      const l = await fetch('data/sequences.json');
      if (l.ok) D.listing = (await l.json()).find((e) => e.seq === seq) || null;
    } catch (e) { D.listing = null; }
  } catch (e) {
    $('load-msg').textContent = 'Could not load this sequence.';
    $('load-sub').innerHTML = (location.protocol === 'file:' ? FILE_MSG : String(e.message)) +
      ' <a href="#">Back to all sequences</a>';
    return;
  }
  run(D, base, overviewBuf);
}

function run(D, base, overviewBuf) {
  const N = D.frames.n;
  document.title = `${D.title} · Solv3R drive-through`;
  $('title').textContent = D.title;
  $('subtitle').textContent = `${fmt(D.km, 2)} km · ${fmt(N)} frames · ${fmt(D.points / 1e6, 0)}M points · ` +
    (D.metric ? 'metres (aligned to ground truth)' : 'scale guessed');

  const P = D.frames.pos.map((p) => new THREE.Vector3(...p));
  const Qr = D.frames.quat.map((q) => new THREE.Quaternion(...q));
  const times = D.frames.times;
  const UP = new THREE.Vector3(0, 1, 0);
  const CAM_H = 1.65;   // KITTI camera height above the road (m)

  /* ---------------------------------------------------------------- track */
  function smoothTrack(sigma) {
    const r = Math.ceil(sigma * 2.5), Ps = [], Qs = [];
    for (let i = 0; i < N; i++) {
      const p = new THREE.Vector3(), q = new THREE.Quaternion(0, 0, 0, 0);
      let wsum = 0;
      for (let k = -r; k <= r; k++) {
        const j = Math.min(N - 1, Math.max(0, i + k)), w = Math.exp(-0.5 * (k / sigma) ** 2);
        p.addScaledVector(P[j], w);
        const s = Qr[j].dot(Qr[i]) < 0 ? -w : w;
        q.x += s * Qr[j].x; q.y += s * Qr[j].y; q.z += s * Qr[j].z; q.w += s * Qr[j].w;
        wsum += w;
      }
      Ps.push(p.multiplyScalar(1 / wsum)); Qs.push(q.normalize());
    }
    return { P: Ps, Q: Qs };
  }
  const RAW = { P, Q: Qr };
  const SMOOTH = smoothTrack(1.5);
  let track = SMOOTH;
  const cum = [0];
  for (let i = 1; i < N; i++) cum.push(cum[i - 1] + P[i].distanceTo(P[i - 1]));
  const totalDist = cum[N - 1];

  function catmull(p0, p1, p2, p3, t, out) {
    const t2 = t * t, t3 = t2 * t;
    for (const c of ['x', 'y', 'z']) {
      out[c] = 0.5 * (2 * p1[c] + (-p0[c] + p2[c]) * t + (2 * p0[c] - 5 * p1[c] + 4 * p2[c] - p3[c]) * t2 +
        (-p0[c] + 3 * p1[c] - 3 * p2[c] + p3[c]) * t3);
    }
    return out;
  }
  const _pose = { p: new THREE.Vector3(), q: new THREE.Quaternion() };
  function poseAt(u, out = _pose) {
    if (N === 1) { out.p.copy(track.P[0]); out.q.copy(track.Q[0]); return out; }
    u = Math.min(N - 1, Math.max(0, u));
    const i = Math.min(N - 2, Math.floor(u)), f = u - i, T = track;
    catmull(T.P[Math.max(0, i - 1)], T.P[i], T.P[i + 1], T.P[Math.min(N - 1, i + 2)], f, out.p);
    out.q.slerpQuaternions(T.Q[i], T.Q[i + 1], f);
    return out;
  }
  const lerpArr = (arr, u) => { const i = Math.min(arr.length - 2, Math.floor(u)), f = u - i; return arr[i] + (arr[i + 1] - arr[i]) * f; };
  const timeAt = (u) => N > 1 ? lerpArr(times, Math.min(N - 1, Math.max(0, u))) : 0;
  const distAt = (u) => N > 1 ? lerpArr(cum, Math.min(N - 1, Math.max(0, u))) : 0;

  /* ---------------------------------------------------------------- renderer */
  const canvas = $('gl');
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  const BG = new THREE.Color(0x0a0d12);
  renderer.setClearColor(BG);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(70, 1, 0.1, 20000);
  scene.add(new THREE.HemisphereLight(0xdfe8ff, 0x202020, 1.6));
  const sun = new THREE.DirectionalLight(0xffffff, 1.6); sun.position.set(30, 60, 20); scene.add(sun);

  const olo = new THREE.Vector3(...D.overview.lo), ohi = new THREE.Vector3(...D.overview.hi);
  const center = olo.clone().add(ohi).multiplyScalar(0.5), radius = ohi.clone().sub(olo).length() / 2;

  /* ---------------------------------------------------------------- points */
  const U = {
    uSize: { value: 0.07 }, uScale: { value: 500 }, uMaxPx: { value: 14 },
    uFrame: { value: 0 }, uWin: { value: 15 }, uReveal: { value: 0 }, uColor: { value: 0 }, uN: { value: N },
    uCar: { value: new THREE.Vector3() }, uHlo: { value: olo.y }, uHhi: { value: Math.min(ohi.y, olo.y + 25) },
    uHilite: { value: 0 }, uFog: { value: 0.006 }, uBg: { value: new THREE.Vector3(BG.r, BG.g, BG.b) },
  };
  const VS = `
    uniform vec3 uLo, uSpan, uCar; uniform float uSize, uScale, uMaxPx, uFrame, uWin, uN, uHlo, uHhi, uFog, uHilite;
    uniform int uReveal, uColor;
    attribute vec3 aCol; attribute float aFrame;
    varying vec3 vCol; varying float vFog;
    vec3 turbo(float x){
      const vec4 kR=vec4(0.13572138,4.61539260,-42.66032258,132.13108234); const vec2 kR2=vec2(-152.94239396,59.28637943);
      const vec4 kG=vec4(0.09140261,2.19418839,4.84296658,-14.18503333);   const vec2 kG2=vec2(4.27729857,2.82956604);
      const vec4 kB=vec4(0.10667330,12.64194608,-60.58204836,110.36276771); const vec2 kB2=vec2(-89.90310912,27.34824973);
      x=clamp(x,0.,1.); vec4 v4=vec4(1.,x,x*x,x*x*x); vec2 v2=v4.zw*v4.z;
      return vec3(dot(v4,kR)+dot(v2,kR2), dot(v4,kG)+dot(v2,kG2), dot(v4,kB)+dot(v2,kB2));
    }
    void main(){
      bool hide = (uReveal==1 && aFrame>uFrame+0.5) || (uReveal==2 && abs(aFrame-uFrame)>uWin);
      if(hide){ gl_Position=vec4(2.,2.,2.,1.); gl_PointSize=0.; return; }
      vec3 p = uLo + position*uSpan;
      vec4 mv = modelViewMatrix*vec4(p,1.);
      gl_Position = projectionMatrix*mv;
      float dist = max(-mv.z, 0.05);
      gl_PointSize = clamp(uSize*uScale/dist, 1., uMaxPx);
      vec3 c = aCol;
      if(uColor==1) c = turbo((p.y-uHlo)/max(uHhi-uHlo,1e-3));
      else if(uColor==2) c = turbo(1.-length(p-uCar)/60.);
      else if(uColor==3) c = turbo(aFrame/max(uN-1.,1.));
      if(uHilite>0.5 && abs(aFrame-uFrame)<0.6) c = mix(c, vec3(1.,.71,.28), .6);
      vCol = c;
      vFog = 1.-exp(-uFog*uFog*dist*dist);
    }`;
  const FS = `
    uniform vec3 uBg; varying vec3 vCol; varying float vFog;
    void main(){ vec2 d=gl_PointCoord-.5; if(dot(d,d)>.25) discard; gl_FragColor=vec4(mix(vCol,uBg,vFog),1.); }`;
  function makePoints(buf, info) {     // n x 3 uint16 positions | n x 3 uint8 colours; frames from info.runs
    const n = info.n;
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Uint16Array(buf, 0, n * 3), 3, true));
    g.setAttribute('aCol', new THREE.BufferAttribute(new Uint8Array(buf, n * 6, n * 3), 3, true));
    let fr;
    if (info.runs) {                   // [[frame, count], ...] in file order
      fr = new Uint16Array(n); let k = 0;
      for (const [f, c] of info.runs) { fr.fill(f, k, k + c); k += c; }
    } else fr = new Uint16Array(buf.slice(n * 9, n * 11));      // older files: n uint16 frames after the colours
    g.setAttribute('aFrame', new THREE.BufferAttribute(fr, 1, false));
    const lo = new THREE.Vector3(...info.lo), span = new THREE.Vector3(...info.hi).sub(lo);
    const m = new THREE.ShaderMaterial({ uniforms: { ...U, uLo: { value: lo }, uSpan: { value: span } }, vertexShader: VS, fragmentShader: FS });
    const pts = new THREE.Points(g, m); pts.frustumCulled = false;
    return pts;
  }
  scene.add(makePoints(overviewBuf, D.overview));

  /* detail chunks: loaded around the car and wherever the camera is, within a point budget; far ones are dropped */
  const toV = (a) => new THREE.Vector3(...a);
  const CH = D.chunks.map((c) => ({ ...c, state: 0, obj: null, box: new THREE.Box3(toV(c.lo), toV(c.hi)) }));
  const lowMem = (navigator.deviceMemory && navigator.deviceMemory <= 4) || matchMedia('(pointer: coarse)').matches;
  const BUDGET = lowMem ? 5e6 : 16e6;
  const chunkFrames = CH.length ? Math.max(1, CH[0].f1 - CH[0].f0 + 1) : 50;
  let loadedPts = 0, inflight = 0, bytesLoaded = 0;
  function chunkScore(c, inCar) {
    const df = Math.max(0, c.f0 - S.u, S.u - c.f1) / chunkFrames;
    let ds = c.box.distanceToPoint(camera.position) / 90;
    if (!inCar && S.view === 'orbit') ds = Math.min(ds, c.box.distanceToPoint(controls.target) / 90);
    return inCar ? Math.min(df, ds * 2) : Math.min(df * 1.5, ds);
  }
  function manageChunks() {
    const range = +$('detail').value, inCar = isInCar();
    const scored = CH.map((c) => [chunkScore(c, inCar), c]).sort((a, b) => a[0] - b[0]);
    const want = new Set(); let budget = BUDGET;
    for (const [s, c] of scored) { if (s > range || budget < c.n) break; budget -= c.n; want.add(c); }
    for (const c of CH) {
      if (c.state === 2 && !want.has(c) && (loadedPts > BUDGET * 0.8 || chunkScore(c, inCar) > range * 2.5)) unload(c);
      if (c.state === 3 && performance.now() - c.failedAt > 15000) c.state = 0;    // retry failed downloads later
    }
    for (const [, c] of scored) { if (inflight >= 3) break; if (want.has(c) && c.state === 0) load(c); }
    updateNet();
  }
  async function load(c) {
    c.state = 1; inflight++; updateNet();
    try {
      const r = await fetch(base + 'chunks/' + c.file); if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const buf = await r.arrayBuffer();
      if (c.state !== 1) return;
      c.obj = makePoints(buf, c); scene.add(c.obj); c.state = 2; loadedPts += c.n; bytesLoaded += buf.byteLength;
    } catch (e) { c.state = 3; c.failedAt = performance.now(); console.warn('chunk', c.file, e); }
    finally { inflight--; updateNet(); }
  }
  function unload(c) {
    scene.remove(c.obj); c.obj.geometry.dispose(); c.obj.material.dispose(); c.obj = null; c.state = 0; loadedPts -= c.n;
  }
  function updateNet() {
    const n = CH.filter((c) => c.state === 2).length, err = CH.some((c) => c.state === 3);
    $('net').textContent = `detail ${n}/${CH.length} areas · ${fmt(loadedPts / 1e6, 1)}M pts` +
      (inflight ? ` · loading ${inflight}…` : '') + (err ? ' · some downloads failed, retrying' : '');
  }

  /* ---------------------------------------------------------------- helpers in the scene */
  /* route lines on the road. In the car they fade out PATH_FADE metres from it (on long drives the estimate drifts
     in height, so far parts of the route would hang in the air); outside the car the whole route shows. */
  const PATH_FADE = [200, 320];
  const LU = { uCar: { value: new THREE.Vector3() }, uNear: { value: 1 }, uFade: { value: new THREE.Vector2(...PATH_FADE) } };
  function groundLine(pts, color, dashed, opacity) {
    const g = new THREE.BufferGeometry().setFromPoints(pts.map((p) => p.clone().addScaledVector(UP, -CAM_H + 0.05)));
    const d = new Float32Array(pts.length);
    for (let i = 1; i < pts.length; i++) d[i] = d[i - 1] + pts[i].distanceTo(pts[i - 1]);
    g.setAttribute('aDist', new THREE.BufferAttribute(d, 1));
    const m = new THREE.ShaderMaterial({
      uniforms: { ...LU, uColor: { value: new THREE.Color(color) }, uOpacity: { value: opacity }, uDash: { value: dashed ? 1 : 0 } },
      vertexShader: `attribute float aDist; varying float vDist; varying vec3 vW;
        void main(){ vDist=aDist; vec4 w=modelMatrix*vec4(position,1.); vW=w.xyz; gl_Position=projectionMatrix*viewMatrix*w; }`,
      fragmentShader: `uniform vec3 uColor, uCar; uniform float uOpacity, uDash, uNear; uniform vec2 uFade;
        varying float vDist; varying vec3 vW;
        void main(){
          if(uDash>0.5 && mod(vDist, 2.0) > 1.2) discard;
          float a = uOpacity;
          if(uNear>0.5) a *= 1.0 - smoothstep(uFade.x, uFade.y, distance(vW, uCar));
          if(a < 0.01) discard;
          gl_FragColor = vec4(uColor, a);
        }`,
      transparent: true, depthWrite: false,
    });
    return new THREE.Line(g, m);
  }
  const pathLine = groundLine(P, 0x4cc2ff, false, 0.95); scene.add(pathLine);
  let gtLine = null;
  const gtPts = D.gt ? D.gt.map((p) => new THREE.Vector3(...p)) : null;
  if (gtPts) { gtLine = groundLine(gtPts, 0xc9d1dd, true, 0.85); scene.add(gtLine); }
  else { $('gt-row').classList.add('hidden'); }
  /* true path: 'outside' (default: only in orbit / fly, where comparing routes is the point), 'always', 'never' */
  const gtSel = $('gt-mode');
  const GT_MODES = ['outside', 'always', 'never'];

  const fx = D.frames.fx, fy = D.frames.fy, hw = D.frames.w / 2, hh = D.frames.h / 2;
  function frustumVerts(depth) {
    const x = hw / fx * depth, y = hh / fy * depth, z = -depth;
    const c = [[-x, y, z], [x, y, z], [x, -y, z], [-x, -y, z]], o = [0, 0, 0], v = [];
    for (let k = 0; k < 4; k++) v.push(...o, ...c[k], ...c[k], ...c[(k + 1) % 4]);
    return v;
  }
  const frustums = (() => {
    const base = frustumVerts(1.2), v = [], m = new THREE.Matrix4(), tmp = new THREE.Vector3(), one = new THREE.Vector3(1, 1, 1);
    for (let i = 0; i < N; i++) {
      m.compose(P[i], Qr[i], one);
      for (let k = 0; k < base.length; k += 3) { tmp.set(base[k], base[k + 1], base[k + 2]).applyMatrix4(m); v.push(tmp.x, tmp.y, tmp.z); }
    }
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(v, 3));
    return new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: 0x4cc2ff, transparent: true, opacity: 0.35 }));
  })();
  frustums.visible = false; scene.add(frustums);
  const liveFrustum = (() => {
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(frustumVerts(4), 3));
    return new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: 0xffb547 }));
  })();
  scene.add(liveFrustum);

  function makeCar() {
    const car = new THREE.Group();
    const paint = new THREE.MeshStandardMaterial({ color: 0xe9eef5, metalness: 0.35, roughness: 0.35 });
    const glass = new THREE.MeshStandardMaterial({ color: 0x1b2633, metalness: 0.6, roughness: 0.15 });
    const dark = new THREE.MeshStandardMaterial({ color: 0x15181d, roughness: 0.8 });
    const add = (geo, mat, x, y, z) => { const m = new THREE.Mesh(geo, mat); m.position.set(x, y, z); car.add(m); return m; };
    add(new THREE.BoxGeometry(1.78, 0.62, 4.4), paint, 0, 0.62, 0);
    add(new THREE.BoxGeometry(1.6, 0.56, 2.3), glass, 0, 1.2, 0.25);
    add(new THREE.BoxGeometry(1.5, 0.06, 2.1), paint, 0, 1.5, 0.25);
    const wheel = new THREE.CylinderGeometry(0.34, 0.34, 0.26, 20); wheel.rotateZ(Math.PI / 2);
    for (const [x, z] of [[-0.86, -1.38], [0.86, -1.38], [-0.86, 1.42], [0.86, 1.42]]) add(wheel, dark, x, 0.34, z);
    const head = new THREE.MeshBasicMaterial({ color: 0xfff4d6 }), tail = new THREE.MeshBasicMaterial({ color: 0xff3b3b });
    for (const x of [-0.6, 0.6]) { add(new THREE.BoxGeometry(0.38, 0.12, 0.04), head, x, 0.72, -2.21); add(new THREE.BoxGeometry(0.36, 0.1, 0.04), tail, x, 0.78, 2.21); }
    add(new THREE.BoxGeometry(0.9, 0.12, 0.25), dark, 0, 1.6, -0.35);
    add(new THREE.BoxGeometry(0.16, 0.1, 0.06), new THREE.MeshBasicMaterial({ color: 0xffb547 }), 0, 1.6, -0.5);
    return car;
  }
  const car = makeCar(); scene.add(car);
  const CAR_OFFSET = new THREE.Vector3(0, -CAM_H, 0.35);

  /* ---------------------------------------------------------------- state and camera rigs */
  const S = {
    u: 0, rate: 0, playing: false, dir: 1, mult: 1, loop: false,
    view: '', lastInCar: 'chase', lookYaw: 0, lookPitch: 0, chaseDist: 9, topH: 55,
    flyYaw: 0, flyPitch: 0, follow: true, followInit: false, keys: new Set(), hold: 0,
  };
  const isInCar = () => ['driver', 'chase', 'top'].includes(S.view);
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true; controls.dampingFactor = 0.08; controls.enabled = false;
  controls.maxDistance = radius * 4; controls.minDistance = 0.5;
  let tween = null;

  const tmpV = new THREE.Vector3(), tmpV2 = new THREE.Vector3(), tmpQ = new THREE.Quaternion(), tmpE = new THREE.Euler();
  const chasePos = new THREE.Vector3(), chaseLook = new THREE.Vector3();
  let chaseInit = false;
  const heading = (q, out) => { out.set(0, 0, -1).applyQuaternion(q); out.y = 0; if (out.lengthSq() < 1e-6) out.set(0, 0, -1); return out.normalize(); };
  const goal = { pos: new THREE.Vector3(), quat: new THREE.Quaternion() };
  const lookQuat = (from, to, up) => new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().lookAt(from, to, up));

  function inCarGoal(dt, out, snap) {
    const { p, q } = poseAt(S.u);
    if (S.view === 'driver') {
      tmpE.set(S.lookPitch, S.lookYaw, 0, 'YXZ');
      out.pos.copy(p); out.quat.copy(q).multiply(tmpQ.setFromEuler(tmpE));
      return out;
    }
    const f = heading(q, tmpV);
    if (S.view === 'chase') {
      const back = f.clone().applyAxisAngle(UP, S.lookYaw).multiplyScalar(-S.chaseDist);
      const desired = p.clone().add(back).addScaledVector(UP, 1.6 + S.chaseDist * (0.28 + S.lookPitch));
      const look = p.clone().addScaledVector(f, 5).addScaledVector(UP, -0.6);
      const k = snap || !chaseInit ? 1 : 1 - Math.exp(-dt * 5);
      chasePos.lerp(desired, k); chaseLook.lerp(look, k); chaseInit = true;
      out.pos.copy(chasePos); out.quat.copy(lookQuat(chasePos, chaseLook, UP));
      return out;
    }
    out.pos.copy(p).addScaledVector(UP, S.topH).addScaledVector(f, -S.topH * 0.08);
    out.quat.copy(lookQuat(out.pos, p, f.clone().applyAxisAngle(UP, S.lookYaw)));
    return out;
  }
  function startTween(goalFn, dur = 0.9, onDone = null) {
    tween = { t: 0, dur, fromPos: camera.position.clone(), fromQuat: camera.quaternion.clone(), goalFn, onDone };
  }
  function finishTween() {
    if (!tween) return;
    const g = tween.goalFn(0); camera.position.copy(g.pos); camera.quaternion.copy(g.quat);
    const d = tween.onDone; tween = null; d && d();
  }
  const ease = (t) => t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;

  function setView(v, opts = {}) {
    const prev = S.view;
    if (v === prev && !opts.force) return;
    S.view = v;
    document.querySelectorAll('#modes button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.view === v)));
    controls.enabled = false;
    if (isInCar()) {
      S.lastInCar = v; S.lookYaw = 0; S.lookPitch = 0; chaseInit = false;
      startTween((dt) => inCarGoal(dt, goal, true));
      hint(v === 'driver' ? 'Driver view · drag to look around · ↑/↓ or W/S to drive · Space: auto-drive'
        : v === 'chase' ? 'Chase view · drag to swing around the car · wheel: distance'
        : 'Top view · wheel: height · drag: rotate');
    } else if (v === 'orbit') {
      const { p, q } = poseAt(S.u); const f = heading(q, new THREE.Vector3());
      const target = p.clone().addScaledVector(UP, -CAM_H);
      const from = prev === 'fly' ? null : p.clone().addScaledVector(f, -28).addScaledVector(UP, 22);
      startTween(() => {
        goal.pos.copy(from || camera.position); goal.quat.copy(lookQuat(goal.pos, target, UP)); return goal;
      }, 1.0, () => { controls.target.copy(target); controls.enabled = true; controls.update(); S.followInit = false; });
      hint('Outside · drag: rotate · right-drag: pan · wheel: zoom · F: follow car · O: overview · Enter: back in the car');
    } else if (v === 'fly') {
      tween = null;
      tmpE.setFromQuaternion(camera.quaternion, 'YXZ'); S.flyYaw = tmpE.y; S.flyPitch = tmpE.x;
      hint('Fly · W/A/S/D move · Q/E down/up · drag to look · Shift: faster · Enter: back in the car');
    }
    if (!opts.silent) toast({ driver: 'Driver view', chase: 'Chase camera', top: 'Top view', orbit: 'Stepped out: orbit', fly: 'Free flight' }[v]);
  }
  function overview() {
    if (S.view !== 'orbit') setView('orbit', { silent: true });
    finishTween();
    const to = center.clone().add(new THREE.Vector3(0, radius * 1.1, radius * 0.5));
    startTween(() => { goal.pos.copy(to); goal.quat.copy(lookQuat(to, center, UP)); return goal; },
      1.2, () => { controls.target.copy(center); controls.enabled = true; controls.update(); });
    S.follow = false; toast('Whole route · follow car off (F)');
  }

  /* ---------------------------------------------------------------- UI */
  let toastT = 0, hintT = 0;
  function toast(msg) { const t = $('toast'); t.textContent = msg; t.classList.add('show'); clearTimeout(toastT); toastT = setTimeout(() => t.classList.remove('show'), 1400); }
  function hint(msg) { const h = $('hint'); h.textContent = msg; h.style.opacity = 1; clearTimeout(hintT); hintT = setTimeout(() => (h.style.opacity = 0), 6000); }
  document.querySelectorAll('#modes button').forEach((b) => b.addEventListener('click', () => setView(b.dataset.view)));
  $('btn-seqs').addEventListener('click', () => { location.hash = ''; });

  function setPlaying(on) {
    S.playing = on;
    $('i-play').classList.toggle('hidden', on); $('i-pause').classList.toggle('hidden', !on);
    $('b-play').classList.toggle('active', on);
    if (on && ((S.dir > 0 && S.u >= N - 1.001) || (S.dir < 0 && S.u <= 0.001))) S.u = S.dir > 0 ? 0 : N - 1;
  }
  $('b-play').addEventListener('click', () => setPlaying(!S.playing));
  $('b-start').addEventListener('click', () => { S.u = 0; S.rate = 0; });
  $('b-end').addEventListener('click', () => { S.u = N - 1; S.rate = 0; });
  $('b-dir').addEventListener('click', () => { S.dir *= -1; $('b-dir').classList.toggle('active', S.dir < 0); toast(S.dir > 0 ? 'Auto-drive: forward' : 'Auto-drive: reverse'); });
  function holdBtn(el, v) {
    const on = (e) => { e.preventDefault(); S.hold = v; el.classList.add('active'); el.setPointerCapture?.(e.pointerId); };
    const off = () => { if (S.hold === v) S.hold = 0; el.classList.remove('active'); };
    el.addEventListener('pointerdown', on); el.addEventListener('pointerup', off); el.addEventListener('pointercancel', off); el.addEventListener('lostpointercapture', off);
  }
  holdBtn($('b-fwd'), 1); holdBtn($('b-back'), -1);
  const speedSel = $('speed');
  speedSel.addEventListener('change', () => { S.mult = +speedSel.value; });
  function bumpSpeed(d) { speedSel.selectedIndex = Math.min(speedSel.options.length - 1, Math.max(0, speedSel.selectedIndex + d)); S.mult = +speedSel.value; toast(`Speed ${speedSel.value}×`); }

  const scrub = $('scrub');
  scrub.max = String(Math.max(1, N - 1));
  let scrubbing = false;
  scrub.addEventListener('input', () => { scrubbing = true; S.u = +scrub.value; S.rate = 0; });
  scrub.addEventListener('change', () => { scrubbing = false; });
  $('t-r').textContent = `${fmt(times[N - 1], 0)} s · ${fmt(totalDist / 1000, 2)} km`;

  function bindRange(id, fmtFn, apply) {
    const el = $(id), o = $(id + '-o');
    const f = () => { apply(+el.value); if (o) o.textContent = fmtFn(+el.value); };
    el.addEventListener('input', f); f();
  }
  bindRange('psize', (v) => `${(v * 100).toFixed(0)} cm`, (v) => (U.uSize.value = v));
  bindRange('win', (v) => `±${v}`, (v) => (U.uWin.value = v));
  bindRange('fog', (v) => v === 0 ? 'off' : (v * 1000).toFixed(0), (v) => (U.uFog.value = v));
  bindRange('fov', (v) => `${v}°`, (v) => { camera.fov = v; camera.updateProjectionMatrix(); updateScale(); });
  bindRange('flyspeed', (v) => `${v} m/s`, () => {});
  bindRange('detail', (v) => `~${fmt(v * chunkFrames * 2 * 0.1 * 10)} m`, () => {});
  const cmode = $('cmode'), reveal = $('reveal');
  cmode.addEventListener('change', () => (U.uColor.value = +cmode.value));
  const syncReveal = () => { U.uReveal.value = +reveal.value; $('win-row').classList.toggle('hidden', reveal.value !== '2'); };
  reveal.addEventListener('change', syncReveal); syncReveal();
  /* routes that revisit streets (listing.in_car_view = 'nearby'): in the car show only nearby frames, so the other
     passes (placed slightly elsewhere: no loop closure) do not double the street; outside the car show the whole map.
     Choosing a "Show" option by hand (or B) turns this off. */
  const nearbyInCar = D.listing?.in_car_view === 'nearby';
  let autoReveal = true;
  reveal.addEventListener('change', () => { autoReveal = false; });
  function applyAutoReveal() {
    if (!autoReveal) return;
    const want = isInCar() && nearbyInCar ? '2' : '0';
    if (reveal.value !== want) { reveal.value = want; syncReveal(); }
  }
  const hiliteBox = $('hilite');
  hiliteBox.addEventListener('change', () => (U.uHilite.value = hiliteBox.checked ? 1 : 0));
  U.uHilite.value = hiliteBox.checked ? 1 : 0;
  $('smooth').addEventListener('change', (e) => { track = e.target.checked ? SMOOTH : RAW; });
  $('loop').addEventListener('change', (e) => (S.loop = e.target.checked));
  const vis = {
    'show-car': () => {}, 'show-path': (v) => (pathLine.visible = v),
    'show-frustums': (v) => (frustums.visible = v), 'show-mini': (v) => $('mini').classList.toggle('hidden', !v),
    'show-pip': (v) => $('pip').classList.toggle('hidden', !v),
  };
  for (const [id, fn] of Object.entries(vis)) { const el = $(id); el.addEventListener('change', () => fn(el.checked)); fn(el.checked); }
  const toggleCheck = (id) => { const el = $(id); el.checked = !el.checked; el.dispatchEvent(new Event('change')); return el.checked; };
  if (window.innerWidth < 640) for (const id of ['show-mini', 'show-pip']) { $(id).checked = false; $(id).dispatchEvent(new Event('change')); }

  function togglePanel(show) {
    const p = $('panel'), on = show ?? p.classList.contains('hidden');
    p.classList.toggle('hidden', !on); $('btn-panel').setAttribute('aria-expanded', String(on));
  }
  $('btn-panel').addEventListener('click', () => togglePanel());
  const help = $('help');
  $('btn-help').addEventListener('click', () => help.classList.toggle('hidden'));
  help.addEventListener('click', (e) => { if (e.target === help) help.classList.add('hidden'); });

  (() => {
    const s = D.scores, el = $('scores');
    if (!s) { el.innerHTML = '<p class="note">No ground truth for this sequence.</p>'; return; }
    const row = (k, v) => `<tr><td>${k}</td><td>${v}</td></tr>`;
    el.innerHTML = `<table class="scores">${row('Trajectory error (ATE)', fmt(s.ate_m, 2) + ' m')}` +
      (s.t_rel_percent != null ? row('Translation drift (KITTI)', fmt(s.t_rel_percent, 2) + ' %') : '') +
      (s.r_rel_deg_per_100m != null ? row('Rotation drift (KITTI)', fmt(s.r_rel_deg_per_100m, 2) + ' °/100 m') : '') +
      `</table><p class="note">Monocular Solv3R, every 2nd frame, 32-view windows joined into one trajectory, no loop closure.
      Path and points aligned to the KITTI ground truth by one similarity transform (scale, rotation, translation).</p>`;
  })();

  /* camera image, with the next few preloaded */
  const pipImg = $('pip-img'), pre = new Map();
  let pipShown = -1;
  const frameUrl = (i) => `${base}frames/${pad6(D.frames.ids[i])}.jpg`;
  function updatePip(i) {
    if (i === pipShown) return;
    pipShown = i; pipImg.src = frameUrl(i);
    for (let k = 1; k <= 4; k++) {
      const j = i + k * (S.rate < 0 ? -1 : 1);
      if (j >= 0 && j < N && !pre.has(j)) { const im = new Image(); im.src = frameUrl(j); pre.set(j, im); if (pre.size > 40) pre.delete(pre.keys().next().value); }
    }
  }

  /* mini-map */
  const mini = $('mini-c'), mctx = mini.getContext('2d');
  const mapPts = gtPts ? [...P, ...gtPts] : P;
  let mx0 = Infinity, mx1 = -Infinity, mz0 = Infinity, mz1 = -Infinity;
  for (const p of mapPts) { mx0 = Math.min(mx0, p.x); mx1 = Math.max(mx1, p.x); mz0 = Math.min(mz0, p.z); mz1 = Math.max(mz1, p.z); }
  const MS = 220, MP = 14, msc = (MS - 2 * MP) / Math.max(mx1 - mx0, mz1 - mz0, 1e-3);
  const mox = MP + ((MS - 2 * MP) - (mx1 - mx0) * msc) / 2, moz = MP + ((MS - 2 * MP) - (mz1 - mz0) * msc) / 2;
  const m2c = (x, z) => [mox + (x - mx0) * msc, moz + (z - mz0) * msc];
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  mini.width = MS * dpr; mini.height = MS * dpr; mini.style.width = mini.style.height = MS + 'px';
  const bar = Math.pow(10, Math.floor(Math.log10(Math.max(mx1 - mx0, mz1 - mz0) / 4)));
  $('mini-l').textContent = `bar = ${fmt(bar)} m`;
  const mapBase = document.createElement('canvas'); mapBase.width = mapBase.height = MS * dpr;
  (() => {
    const c = mapBase.getContext('2d'); c.scale(dpr, dpr); c.lineJoin = c.lineCap = 'round';
    const line = (pts, style, w, dash) => { c.beginPath(); pts.forEach((p, i) => { const [x, y] = m2c(p.x, p.z); i ? c.lineTo(x, y) : c.moveTo(x, y); }); c.strokeStyle = style; c.lineWidth = w; c.setLineDash(dash || []); c.stroke(); };
    if (gtPts) line(gtPts, 'rgba(201,209,221,.75)', 1.5, [4, 3]);
    line(P, '#4cc2ff', 2);
    const [sx, sy] = m2c(P[0].x, P[0].z); c.fillStyle = '#5ee0a0'; c.beginPath(); c.arc(sx, sy, 3.5, 0, 7); c.fill();
    c.setLineDash([]); c.strokeStyle = 'rgba(255,255,255,.6)'; c.lineWidth = 2;
    c.beginPath(); c.moveTo(MP, MS - 8); c.lineTo(MP + bar * msc, MS - 8); c.stroke();
  })();
  function drawMini() {
    if ($('mini').classList.contains('hidden')) return;
    mctx.setTransform(dpr, 0, 0, dpr, 0, 0); mctx.clearRect(0, 0, MS, MS); mctx.drawImage(mapBase, 0, 0, MS, MS);
    mctx.fillStyle = 'rgba(76,194,255,.16)';
    for (const c of CH) if (c.state === 2) { const [a, b] = m2c(c.box.min.x, c.box.min.z), [e, f] = m2c(c.box.max.x, c.box.max.z); mctx.fillRect(a, b, e - a, f - b); }
    const { p, q } = poseAt(S.u, { p: new THREE.Vector3(), q: new THREE.Quaternion() });
    const f = heading(q, new THREE.Vector3()), [x, y] = m2c(p.x, p.z);
    mctx.save(); mctx.translate(x, y); mctx.rotate(Math.atan2(f.z, f.x));
    mctx.fillStyle = '#ffb547'; mctx.strokeStyle = '#000'; mctx.lineWidth = 1;
    mctx.beginPath(); mctx.moveTo(8, 0); mctx.lineTo(-5, 5); mctx.lineTo(-2, 0); mctx.lineTo(-5, -5); mctx.closePath(); mctx.fill(); mctx.stroke();
    mctx.restore();
    if (!isInCar()) {
      const [cx, cy] = m2c(camera.position.x, camera.position.z), cf = new THREE.Vector3(0, 0, -1).applyQuaternion(camera.quaternion);
      const X = Math.max(4, Math.min(MS - 4, cx)), Y = Math.max(4, Math.min(MS - 4, cy));
      mctx.strokeStyle = 'rgba(255,255,255,.9)'; mctx.lineWidth = 1.5;
      mctx.beginPath(); mctx.arc(X, Y, 4, 0, 7); mctx.stroke();
      mctx.beginPath(); mctx.moveTo(X, Y); mctx.lineTo(X + cf.x * 14, Y + cf.z * 14); mctx.stroke();
    }
  }
  mini.addEventListener('click', (e) => {
    const r = mini.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    let best = 0, bd = Infinity;
    P.forEach((p, i) => { const [px, py] = m2c(p.x, p.z), d = (px - x) ** 2 + (py - y) ** 2; if (d < bd) { bd = d; best = i; } });
    S.u = best; S.rate = 0; toast(`Jumped to frame ${D.frames.ids[best]}`);
  });

  /* ---------------------------------------------------------------- input */
  window.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'INPUT' && e.target.type === 'range' && e.key.startsWith('Arrow')) e.target.blur();
    if (e.target.tagName === 'SELECT' || e.ctrlKey || e.metaKey || e.altKey) return;
    const k = e.key;
    S.keys.add(k.length === 1 ? k.toLowerCase() : k);
    if (k === 'ArrowUp' || k === 'ArrowDown' || k === ' ') e.preventDefault();
    if (e.repeat) return;
    switch (k) {
      case ' ': setPlaying(!S.playing); break;
      case '1': setView('driver'); break; case '2': setView('chase'); break; case '3': setView('top'); break;
      case '4': setView('orbit'); break; case '5': setView('fly'); break;
      case 'Escape': if (!help.classList.contains('hidden')) help.classList.add('hidden'); else if (isInCar()) setView('orbit'); break;
      case 'Enter': if (!isInCar()) setView(S.lastInCar); break;
      case '[': bumpSpeed(-1); break; case ']': bumpSpeed(1); break;
      case ',': S.u = Math.max(0, Math.round(S.u) - 1); S.rate = 0; break;
      case '.': S.u = Math.min(N - 1, Math.round(S.u) + 1); S.rate = 0; break;
      case 'Home': S.u = 0; S.rate = 0; break; case 'End': S.u = N - 1; S.rate = 0; break;
    }
    switch (k.toLowerCase()) {
      case 'r': $('b-dir').click(); break;
      case 'h': case '?': help.classList.toggle('hidden'); break;
      case 'p': togglePanel(); break;
      case 'm': toggleCheck('show-mini'); break;
      case 'i': toggleCheck('show-pip'); break;
      case 'g': if (gtLine) { gtSel.value = GT_MODES[(GT_MODES.indexOf(gtSel.value) + 1) % 3]; toast('True path: ' + gtSel.selectedOptions[0].text.toLowerCase()); } break;
      case 'b': autoReveal = false; reveal.value = reveal.value === '1' ? '0' : '1'; syncReveal(); toast(reveal.value === '1' ? 'Building the map as you drive' : 'Whole map'); break;
      case 'c': cmode.selectedIndex = (cmode.selectedIndex + 1) % cmode.options.length; U.uColor.value = +cmode.value; toast('Colour: ' + cmode.selectedOptions[0].text); break;
      case 'f': if (S.view === 'orbit') { S.follow = !S.follow; S.followInit = false; toast(S.follow ? 'Following the car' : 'Not following'); } break;
      case 'o': overview(); break;
    }
  });
  window.addEventListener('keyup', (e) => S.keys.delete(e.key.length === 1 ? e.key.toLowerCase() : e.key));
  window.addEventListener('blur', () => S.keys.clear());

  let drag = null;
  canvas.addEventListener('pointerdown', (e) => {
    if (S.view === 'orbit') return;
    drag = { x: e.clientX, y: e.clientY }; canvas.setPointerCapture(e.pointerId); canvas.classList.add('dragging');
  });
  canvas.addEventListener('pointermove', (e) => {
    if (!drag) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag = { x: e.clientX, y: e.clientY };
    const k = 0.004 * camera.fov / 70;
    if (S.view === 'fly') { S.flyYaw -= dx * k; S.flyPitch = Math.max(-1.5, Math.min(1.5, S.flyPitch - dy * k)); }
    else if (S.view === 'driver') { S.lookYaw -= dx * k; S.lookPitch = Math.max(-1.3, Math.min(1.3, S.lookPitch - dy * k)); }
    else if (S.view === 'chase') { S.lookYaw -= dx * 0.006; S.lookPitch = Math.max(-0.2, Math.min(1.2, S.lookPitch + dy * 0.004)); }
    else if (S.view === 'top') S.lookYaw -= dx * 0.006;
  });
  const endDrag = () => { drag = null; canvas.classList.remove('dragging'); };
  canvas.addEventListener('pointerup', endDrag); canvas.addEventListener('pointercancel', endDrag);
  canvas.addEventListener('dblclick', () => { S.lookYaw = 0; S.lookPitch = 0; });
  canvas.addEventListener('wheel', (e) => {
    if (S.view === 'orbit') return;
    e.preventDefault();
    const s = Math.exp(e.deltaY * 0.001);
    if (S.view === 'driver' || S.view === 'fly') { const el = $('fov'); el.value = Math.max(30, Math.min(110, camera.fov * s)); el.dispatchEvent(new Event('input')); }
    else if (S.view === 'chase') S.chaseDist = Math.max(3, Math.min(80, S.chaseDist * s));
    else if (S.view === 'top') S.topH = Math.max(8, Math.min(1500, S.topH * s));
  }, { passive: false });

  /* ---------------------------------------------------------------- loop */
  function updateScale() {
    const h = renderer.getDrawingBufferSize(new THREE.Vector2()).y;
    U.uScale.value = h / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2));
  }
  function resize() {
    renderer.setSize(window.innerWidth, window.innerHeight, false);
    camera.aspect = window.innerWidth / window.innerHeight; camera.updateProjectionMatrix(); updateScale();
  }
  window.addEventListener('resize', resize);

  const lastCar = new THREE.Vector3(), prevCarPos = new THREE.Vector3();
  let speedKmh = 0, last = performance.now(), lastManage = 0;
  function frame(now) {
    const dt = Math.min(0.1, (now - last) / 1000); last = now;
    const inCar = isInCar();

    let dir = S.hold;
    if (S.keys.has('ArrowUp') || (inCar && S.keys.has('w'))) dir += 1;
    if (S.keys.has('ArrowDown') || (inCar && S.keys.has('s'))) dir -= 1;
    const target = (dir !== 0 ? Math.sign(dir) : S.playing ? S.dir : 0) * S.mult;
    S.rate += (target - S.rate) * (1 - Math.exp(-dt * (target === 0 ? 4 : 2.5)));
    if (Math.abs(S.rate) < 1e-3 && target === 0) S.rate = 0;
    if (!scrubbing && S.rate !== 0 && N > 1) {
      const i = Math.min(N - 2, Math.max(0, Math.floor(S.u))), fdt = Math.max(1e-3, times[i + 1] - times[i]);
      S.u += S.rate * dt / fdt;
      if (S.u >= N - 1 || S.u <= 0) {
        if (S.playing && S.loop && dir === 0) S.u = S.u >= N - 1 ? 0 : N - 1;
        else { S.u = Math.min(N - 1, Math.max(0, S.u)); if (S.playing && dir === 0) setPlaying(false); S.rate = 0; }
      }
    }

    const { p, q } = poseAt(S.u);
    car.position.copy(CAR_OFFSET).applyQuaternion(q).add(p);
    car.quaternion.copy(q);
    car.visible = $('show-car').checked && !(S.view === 'driver' && !tween);
    liveFrustum.position.copy(p); liveFrustum.quaternion.copy(q);
    liveFrustum.visible = S.view !== 'driver';
    const v = car.position.distanceTo(prevCarPos) / Math.max(dt, 1e-3) * 3.6; prevCarPos.copy(car.position);
    speedKmh += (Math.min(v, 300) - speedKmh) * (1 - Math.exp(-dt * 4));
    U.uFrame.value = S.u; U.uCar.value.copy(p);
    LU.uCar.value.copy(p).addScaledVector(UP, -CAM_H);          // route lines: fade around the car when in it
    LU.uNear.value = inCar && !tween ? 1 : 0;
    applyAutoReveal();
    if (gtLine) gtLine.visible = gtSel.value === 'always' || (gtSel.value === 'outside' && !inCar);

    if (tween) {
      tween.t += dt / tween.dur;
      const g = tween.goalFn(dt), e = ease(Math.min(1, tween.t));
      camera.position.lerpVectors(tween.fromPos, g.pos, e);
      camera.quaternion.slerpQuaternions(tween.fromQuat, g.quat, e);
      if (tween.t >= 1) { const done = tween.onDone; tween = null; done && done(); }
    } else if (inCar) {
      const g = inCarGoal(dt, goal, false); camera.position.copy(g.pos); camera.quaternion.copy(g.quat);
    } else if (S.view === 'orbit') {
      if (S.follow && S.followInit) { tmpV2.copy(car.position).sub(lastCar); camera.position.add(tmpV2); controls.target.add(tmpV2); }
      lastCar.copy(car.position); S.followInit = true;
      controls.update();
    } else if (S.view === 'fly') {
      const sp = +$('flyspeed').value * (S.keys.has('Shift') ? 4 : 1) * dt;
      tmpE.set(S.flyPitch, S.flyYaw, 0, 'YXZ'); camera.quaternion.setFromEuler(tmpE);
      const fwd = new THREE.Vector3(0, 0, -1).applyQuaternion(camera.quaternion), right = new THREE.Vector3(1, 0, 0).applyQuaternion(camera.quaternion);
      if (S.keys.has('w')) camera.position.addScaledVector(fwd, sp);
      if (S.keys.has('s')) camera.position.addScaledVector(fwd, -sp);
      if (S.keys.has('d')) camera.position.addScaledVector(right, sp);
      if (S.keys.has('a')) camera.position.addScaledVector(right, -sp);
      if (S.keys.has('e')) camera.position.addScaledVector(UP, sp);
      if (S.keys.has('q')) camera.position.addScaledVector(UP, -sp);
    }
    camera.near = S.view === 'driver' ? 0.3 : 0.1; camera.updateProjectionMatrix();
    U.uMaxPx.value = (S.view === 'driver' ? 6 : 14) * renderer.getPixelRatio();

    if (now - lastManage > 300) { lastManage = now; manageChunks(); }
    const i = Math.round(S.u);
    if (!scrubbing) scrub.value = String(S.u);
    $('r-speed').textContent = fmt(speedKmh);
    $('r-dist').textContent = fmt(distAt(S.u));
    $('r-frame').textContent = pad6(D.frames.ids[i]);
    $('t-l').textContent = `${fmt(timeAt(S.u), 1)} s`;
    $('pip-l').textContent = `Camera · ${pad6(D.frames.ids[i])}.png`;
    $('pip-r').textContent = `t = ${fmt(timeAt(S.u), 1)} s`;
    if (!$('pip').classList.contains('hidden')) updatePip(i);
    drawMini();

    renderer.render(scene, camera);
    requestAnimationFrame(frame);
  }

  /* ---------------------------------------------------------------- start (link parameters: seq, view, frame, ...) */
  resize();
  if (LINK.has('frame')) {   // frame number in the sequence -> nearest solved frame
    const want = +LINK.get('frame') || 0; let best = 0;
    D.frames.ids.forEach((id, i) => { if (Math.abs(id - want) < Math.abs(D.frames.ids[best] - want)) best = i; });
    S.u = best;
  }
  if (LINK.has('reveal')) { autoReveal = false; reveal.value = LINK.get('reveal'); syncReveal(); }
  if (LINK.has('color')) { cmode.value = LINK.get('color'); U.uColor.value = +cmode.value; }
  if (LINK.get('panel') === '1') togglePanel(true);
  if (GT_MODES.includes(LINK.get('gt'))) gtSel.value = LINK.get('gt');
  for (const id of ['frustums', 'mini', 'pip', 'car', 'path']) if (LINK.has(id)) { $('show-' + id).checked = LINK.get(id) === '1'; $('show-' + id).dispatchEvent(new Event('change')); }
  const v0 = ['driver', 'chase', 'top', 'orbit', 'fly'].includes(LINK.get('view')) ? LINK.get('view') : 'chase';
  if (LINK.has('view')) {
    setView(v0, { force: true, silent: true }); finishTween();
    if (v0 === 'fly') { camera.position.copy(poseAt(S.u).p).addScaledVector(UP, 12); tmpE.setFromQuaternion(poseAt(S.u).q, 'YXZ'); S.flyYaw = tmpE.y; S.flyPitch = -0.35; }
  } else {                    // start high above the car, then swoop into the chase camera
    S.view = 'chase';
    const g0 = inCarGoal(0, goal, true); camera.position.copy(g0.pos).addScaledVector(UP, 25); camera.quaternion.copy(g0.quat);
    S.view = '';
    setView('chase', { force: true, silent: true });
  }
  if (LINK.get('play') === '1') setPlaying(true);
  manageChunks();
  $('loading').classList.add('hidden');
  $('ui').classList.remove('hidden');
  requestAnimationFrame((t) => { last = t; frame(t); });
  setTimeout(() => toast('Space: auto-drive · H: all controls'), 1200);
}

/* ================================================================== boot */
if (LINK.get('seq')) startViewer(LINK.get('seq'));
else showPicker();
