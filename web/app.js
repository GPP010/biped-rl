import * as THREE from '/vendor/three.module.min.js';
import { OrbitControls } from '/vendor/OrbitControls.js';

const BODY_NAMES = [
  'pelvis', 'torso', 'head',
  'upper_arm_r', 'forearm_r', 'upper_arm_l', 'forearm_l',
  'thigh_r', 'shin_r', 'foot_r', 'thigh_l', 'shin_l', 'foot_l',
];
const TRAIL_MAX = 80;
const TRACK_LEN = 220;
const TRACK_START_X = -8;

const uiState = {
  ws: null,
  numEnvs: 30,
  goalDist: 200.0,
  trackLength: 200.0,
  trackHalfWidth: 1.80,
  obstacles: [],
  paused: false,
  speedMult: 1,
  evalMode: false,
  showAllRunners: true,
  focusAuto: true,
  camMode: 'chase', // chase | side | stadium | top
  latestState: null,
  lastGoalSeq: 0,
  bannerTimer: null,
  fpsFrames: 0,
  fpsLastTime: performance.now(),
};

const dom = {
  sceneCanvas: document.getElementById('scene-canvas'),
  nnCanvas: document.getElementById('nn-canvas'),
  chartCanvas: document.getElementById('chart-canvas'),
  badgeUpd: document.getElementById('badge-upd'),
  hudBestX: document.getElementById('hud-best-x'),
  hudProgFill: document.getElementById('hud-prog-fill'),
  hudSpeedMain: document.getElementById('hud-speed-main'),
  hudStepsSub: document.getElementById('hud-steps-sub'),
  badgeGoal: document.getElementById('badge-goal'),
  leaderboard: document.getElementById('leaderboard'),
  lbRows: document.getElementById('lb-rows'),
  btnToggleLb: document.getElementById('btn-toggle-lb'),
  goalBanner: document.getElementById('goal-banner'),
  goalSubtitle: document.getElementById('goal-subtitle'),
  gStatTime: document.getElementById('g-stat-time'),
  gStatSpd: document.getElementById('g-stat-spd'),
  gStatUpd: document.getElementById('g-stat-upd'),
  gStatLane: document.getElementById('g-stat-lane'),
  btnDismissGoal: document.getElementById('btn-dismiss-goal'),
  toast: document.getElementById('toast'),
  sidebar: document.getElementById('sidebar'),
  btnToggleSidebar: document.getElementById('btn-toggle-sidebar'),
  btnPause: document.getElementById('btn-pause'),
  btnEval: document.getElementById('btn-eval'),
  btnReset: document.getElementById('btn-reset'),
  btnLanes: document.getElementById('btn-lanes'),
  btnFocusAuto: document.getElementById('btn-focus-auto'),
  btnSave: document.getElementById('btn-save'),
  btnLoad: document.getElementById('btn-load'),
  savedDot: document.getElementById('saved-dot'),
  fpsPill: document.getElementById('fps-pill'),
  rolloutLbl: document.getElementById('rollout-lbl'),
  focusTag: document.getElementById('focus-tag'),
  mVel: document.getElementById('m-vel'),
  mDist: document.getElementById('m-dist'),
  mUp: document.getElementById('m-up'),
  mVal: document.getElementById('m-val'),
  chartDelta: document.getElementById('chart-delta'),
  chartStd: document.getElementById('chart-std'),
};

let toastTimer = null;
function showToast(msg, tone = 'info') {
  dom.toast.textContent = msg;
  dom.toast.classList.remove('hidden', 'warn');
  if (tone === 'warn') dom.toast.classList.add('warn');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => dom.toast.classList.add('hidden'), 2600);
}

// ---------------------------------------------------------------------------
// Escena 3D Three.js WebGL2 (Estadio de Atletismo)
// ---------------------------------------------------------------------------
const renderer = new THREE.WebGLRenderer({
  canvas: dom.sceneCanvas,
  antialias: true,
  powerPreference: 'high-performance',
});
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75));
renderer.shadowMap.enabled = true;
renderer.shadowMap.autoUpdate = false;
renderer.shadowMap.needsUpdate = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.15;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x070b14);
scene.fog = new THREE.FogExp2(0x070b14, 0.0042);

const camera = new THREE.PerspectiveCamera(46, 16 / 10, 0.1, 480);
camera.position.set(-2.5, 2.5, 5.2);

const controls = new OrbitControls(camera, dom.sceneCanvas);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.maxPolarAngle = Math.PI * 0.485;
controls.minDistance = 1.8;
controls.maxDistance = 240;
controls.target.set(0.5, 0.9, 0);

// Luces del estadio
const hemiLight = new THREE.HemisphereLight(0xbae6fd, 0x0b1222, 0.78);
scene.add(hemiLight);

const sunLight = new THREE.DirectionalLight(0xf8fafc, 1.85);
sunLight.position.set(14, 24, 16);
sunLight.castShadow = true;
sunLight.shadow.mapSize.set(1024, 1024);
sunLight.shadow.camera.near = 2;
sunLight.shadow.camera.far = 90;
const dSh = 30;
sunLight.shadow.camera.left = -dSh;
sunLight.shadow.camera.right = dSh;
sunLight.shadow.camera.top = dSh;
sunLight.shadow.camera.bottom = -dSh;
sunLight.shadow.bias = -0.0005;
scene.add(sunLight);
scene.add(sunLight.target);

const rimLight = new THREE.DirectionalLight(0x38bdf8, 0.55);
rimLight.position.set(-12, 10, -14);
scene.add(rimLight);

// Suelo exterior del estadio + césped para pista de 200m
const grassGeo = new THREE.PlaneGeometry(360, 120);
const grassMat = new THREE.MeshStandardMaterial({ color: 0x09161b, roughness: 0.95 });
const grassMesh = new THREE.Mesh(grassGeo, grassMat);
grassMesh.rotation.x = -Math.PI * 0.5;
grassMesh.position.set(100, -0.02, 0);
grassMesh.receiveShadow = true;
scene.add(grassMesh);

const gridHelper = new THREE.GridHelper(320, 160, 0x1e293b, 0x0f172a);
gridHelper.position.set(100, -0.01, 0);
scene.add(gridHelper);

// Contenedor rotado -90° en X para mapear directamente coordenadas MuJoCo (Z arriba)
const worldRoot = new THREE.Group();
worldRoot.rotation.x = -Math.PI * 0.5;
scene.add(worldRoot);

// Pista única de 200m, obstáculos físicos y arco de meta
const stadiumGroup = new THREE.Group();
scene.add(stadiumGroup);
const goalGroup = new THREE.Group();
scene.add(goalGroup);
const obstacleGroup = new THREE.Group();
worldRoot.add(obstacleGroup);

function clearGroup(grp) {
  while (grp.children.length > 0) {
    const ch = grp.children.pop();
    if (ch.geometry) ch.geometry.dispose();
  }
}

function buildObstacles(obstacles) {
  clearGroup(obstacleGroup);
  if (!obstacles || obstacles.length === 0) return;

  const mats = {
    step: new THREE.MeshStandardMaterial({
      color: 0x0284c7, emissive: 0x075985, emissiveIntensity: 0.25, roughness: 0.42, metalness: 0.35,
    }),
    ramp: new THREE.MeshStandardMaterial({
      color: 0x059669, emissive: 0x065f46, emissiveIntensity: 0.25, roughness: 0.45, metalness: 0.3,
    }),
    hurdle: new THREE.MeshStandardMaterial({
      color: 0xf59e0b, emissive: 0xb45309, emissiveIntensity: 0.35, roughness: 0.35, metalness: 0.25,
    }),
    block: new THREE.MeshStandardMaterial({
      color: 0xf43f5e, emissive: 0x9f1239, emissiveIntensity: 0.38, roughness: 0.38, metalness: 0.25,
    }),
  };
  const stripeMat = new THREE.MeshBasicMaterial({ color: 0xf8fafc, transparent: true, opacity: 0.9 });

  for (const ob of obstacles) {
    const geo = new THREE.BoxGeometry(ob.hx * 2, ob.hy * 2, ob.hz * 2);
    const mesh = new THREE.Mesh(geo, mats[ob.kind] || mats.block);
    mesh.position.set(ob.x, ob.y, ob.z);
    mesh.rotation.y = ob.rot_y || 0;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    obstacleGroup.add(mesh);

    // Banda blanca superior de contraste en vallas y bloques
    if (ob.kind === 'hurdle' || ob.kind === 'block') {
      const stripGeo = new THREE.BoxGeometry(ob.hx * 2.02, ob.hy * 2.01, Math.min(0.055, ob.hz * 0.45));
      const strip = new THREE.Mesh(stripGeo, stripeMat);
      strip.position.set(ob.x, ob.y, ob.z * 2 - 0.025);
      obstacleGroup.add(strip);
    }
  }
}

function buildStadium(halfWidth, trackLength, obstacles) {
  clearGroup(stadiumGroup);
  clearGroup(goalGroup);

  const trackWidth = halfWidth * 2.0;
  const trackCenterX = TRACK_START_X + TRACK_LEN * 0.5;

  const trackMesh = new THREE.Mesh(
    new THREE.BoxGeometry(TRACK_LEN, 0.08, trackWidth),
    new THREE.MeshStandardMaterial({ color: 0x6b1d28, roughness: 0.85, metalness: 0.05 })
  );
  trackMesh.position.set(trackCenterX, -0.04, 0);
  trackMesh.receiveShadow = true;
  stadiumGroup.add(trackMesh);

  // Bordes físicos laterales exactos de la pista única
  const curbMat = new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.48, metalness: 0.4 });
  for (const side of [-1, 1]) {
    const border = new THREE.Mesh(new THREE.BoxGeometry(TRACK_LEN, 0.36, 0.20), curbMat);
    border.position.set(trackCenterX, 0.18, side * (halfWidth + 0.10));
    border.castShadow = true;
    border.receiveShadow = true;
    stadiumGroup.add(border);
  }

  // Líneas blancas exteriores y guía central de la pista única
  const lineMat = new THREE.MeshBasicMaterial({ color: 0xf8fafc, transparent: true, opacity: 0.72 });
  for (const side of [-1, 1]) {
    const edgeLine = new THREE.Mesh(new THREE.PlaneGeometry(TRACK_LEN, 0.06), lineMat);
    edgeLine.rotation.x = -Math.PI * 0.5;
    edgeLine.position.set(trackCenterX, 0.005, side * (halfWidth - 0.04));
    stadiumGroup.add(edgeLine);
  }
  const centerMat = new THREE.MeshBasicMaterial({ color: 0x94a3b8, transparent: true, opacity: 0.26 });
  for (let x = 2; x < trackLength; x += 3) {
    const dash = new THREE.Mesh(new THREE.PlaneGeometry(1.4, 0.035), centerMat);
    dash.rotation.x = -Math.PI * 0.5;
    dash.position.set(x, 0.005, 0);
    stadiumGroup.add(dash);
  }

  // Línea de salida (x = 0) y marcas cada 10 metros hasta 200m
  const startLine = new THREE.Mesh(
    new THREE.PlaneGeometry(0.18, trackWidth),
    new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.92 })
  );
  startLine.rotation.x = -Math.PI * 0.5;
  startLine.position.set(0, 0.008, 0);
  stadiumGroup.add(startLine);

  const markerMat = new THREE.MeshBasicMaterial({ color: 0xf8fafc, transparent: true, opacity: 0.26 });
  const majorMarkerMat = new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.52 });
  const postMat = new THREE.MeshStandardMaterial({ color: 0x334155, metalness: 0.6, roughness: 0.4 });
  const majorPostMat = new THREE.MeshStandardMaterial({ color: 0x38bdf8, emissive: 0x0369a1, emissiveIntensity: 0.55, metalness: 0.5, roughness: 0.35 });

  for (let d = 10; d <= trackLength; d += 10) {
    const isMajor = d % 25 === 0 || d === 50 || d === 100 || d === 150 || d === 200;
    const strip = new THREE.Mesh(
      new THREE.PlaneGeometry(isMajor ? 0.13 : 0.07, trackWidth),
      isMajor ? majorMarkerMat : markerMat
    );
    strip.rotation.x = -Math.PI * 0.5;
    strip.position.set(d, 0.006, 0);
    stadiumGroup.add(strip);

    for (const side of [-1, 1]) {
      const h = isMajor ? 1.10 : 0.65;
      const post = new THREE.Mesh(
        new THREE.BoxGeometry(isMajor ? 0.16 : 0.11, h, isMajor ? 0.16 : 0.11),
        isMajor ? majorPostMat : postMat
      );
      post.position.set(d, h * 0.5, side * (halfWidth + 0.46));
      stadiumGroup.add(post);
    }
  }

  // Torres de iluminación a lo largo de los 200 metros
  const towerMat = new THREE.MeshStandardMaterial({ color: 0x1e293b, metalness: 0.7, roughness: 0.35 });
  const lampMat = new THREE.MeshStandardMaterial({ color: 0xe0f2fe, emissive: 0xbae6fd, emissiveIntensity: 1.5 });
  for (let tx = 0; tx <= trackLength; tx += 25) {
    for (const side of [-1, 1]) {
      const tz = side * (halfWidth + 4.4);
      const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.34, 11.5, 8), towerMat);
      pole.position.set(tx, 5.75, tz);
      stadiumGroup.add(pole);

      const head = new THREE.Mesh(new THREE.BoxGeometry(1.9, 0.55, 0.45), lampMat);
      head.position.set(tx, 11.6, tz);
      stadiumGroup.add(head);
    }
  }

  // Arco y cinta de META
  const span = trackWidth + 0.8;
  const pillarGeo = new THREE.BoxGeometry(0.36, 4.4, 0.36);
  const archMat = new THREE.MeshStandardMaterial({ color: 0x0f172a, metalness: 0.75, roughness: 0.3 });
  for (const side of [-1, 1]) {
    const p = new THREE.Mesh(pillarGeo, archMat);
    p.position.set(0, 2.2, side * (span * 0.5));
    p.castShadow = true;
    goalGroup.add(p);
  }
  const topBar = new THREE.Mesh(new THREE.BoxGeometry(0.55, 0.65, span + 0.45), archMat);
  topBar.position.set(0, 4.3, 0);
  topBar.castShadow = true;
  goalGroup.add(topBar);

  const ledStrip = new THREE.Mesh(
    new THREE.BoxGeometry(0.62, 0.22, span * 0.92),
    new THREE.MeshStandardMaterial({ color: 0x10b981, emissive: 0x10b981, emissiveIntensity: 1.8 })
  );
  ledStrip.position.set(0, 3.95, 0);
  goalGroup.add(ledStrip);

  const tape = new THREE.Mesh(
    new THREE.BoxGeometry(0.05, 0.14, span - 0.5),
    new THREE.MeshStandardMaterial({ color: 0xf43f5e, emissive: 0xe11d48, emissiveIntensity: 0.75, transparent: true, opacity: 0.85 })
  );
  tape.position.set(0, 1.15, 0);
  goalGroup.add(tape);

  const c = document.createElement('canvas');
  c.width = 32;
  c.height = 128;
  const ctx = c.getContext('2d');
  for (let r = 0; r < 12; r++) {
    for (let col = 0; col < 2; col++) {
      ctx.fillStyle = (r + col) % 2 === 0 ? '#f8fafc' : '#0f172a';
      ctx.fillRect(col * 16, r * (128 / 12), 16, 128 / 12 + 1);
    }
  }
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  const finishFloor = new THREE.Mesh(
    new THREE.PlaneGeometry(0.7, trackWidth),
    new THREE.MeshStandardMaterial({ map: tex, roughness: 0.65 })
  );
  finishFloor.rotation.x = -Math.PI * 0.5;
  finishFloor.position.set(0, 0.012, 0);
  goalGroup.add(finishFloor);

  buildObstacles(obstacles);
}
buildStadium(uiState.trackHalfWidth, uiState.trackLength, uiState.obstacles);

// ---------------------------------------------------------------------------
// Construcción del Humanoide Articulado 3D (SOLO torso, piernas y brazos)
// ---------------------------------------------------------------------------
const HERO_MAT_PRIMARY = new THREE.MeshStandardMaterial({ color: 0x38bdf8, emissive: 0x0369a1, emissiveIntensity: 0.32, roughness: 0.3, metalness: 0.45 });
const HERO_MAT_ACCENT = new THREE.MeshStandardMaterial({ color: 0xf59e0b, emissive: 0x92400e, emissiveIntensity: 0.42, roughness: 0.28, metalness: 0.5 });
const HERO_MAT_JOINT = new THREE.MeshStandardMaterial({ color: 0xf8fafc, emissive: 0x38bdf8, emissiveIntensity: 0.55, roughness: 0.25, metalness: 0.6 });
const HERO_MAT_SHOE = new THREE.MeshStandardMaterial({ color: 0xf1f5f9, roughness: 0.45, metalness: 0.2 });

const PACK_MAT_PRIMARY = new THREE.MeshStandardMaterial({ color: 0x0ea5e9, roughness: 0.4, metalness: 0.35, transparent: true, opacity: 0.28, depthWrite: false });
const PACK_MAT_ACCENT = new THREE.MeshStandardMaterial({ color: 0x10b981, roughness: 0.4, metalness: 0.35, transparent: true, opacity: 0.28, depthWrite: false });
const PACK_MAT_JOINT = new THREE.MeshStandardMaterial({ color: 0x94a3b8, roughness: 0.5, transparent: true, opacity: 0.28, depthWrite: false });
const PACK_MAT_SHOE = new THREE.MeshStandardMaterial({ color: 0xcbd5e1, roughness: 0.6, transparent: true, opacity: 0.28, depthWrite: false });

const geoCache = new Map();
function getSharedGeo(key, createFn) {
  let g = geoCache.get(key);
  if (!g) {
    g = createFn();
    geoCache.set(key, g);
  }
  return g;
}

function makeCapsuleLimb(radius, length, mat) {
  const geo = getSharedGeo(`cap:${radius}:${length}`, () => new THREE.CapsuleGeometry(radius, length, 6, 12));
  const mesh = new THREE.Mesh(geo, mat);
  mesh.castShadow = true;
  return mesh;
}

function makeSphereMesh(radius, segs, mat) {
  const geo = getSharedGeo(`sph:${radius}:${segs}`, () => new THREE.SphereGeometry(radius, segs, segs));
  return new THREE.Mesh(geo, mat);
}

const HITBOX_GEO = new THREE.BoxGeometry(0.45, 0.55, 0.65);
const HITBOX_MAT = new THREE.MeshBasicMaterial({ visible: false });
const SHOE_GEO = new THREE.BoxGeometry(0.23, 0.104, 0.052);
const VISOR_GEO = new THREE.BoxGeometry(0.055, 0.14, 0.042);
const RING_GEO = new THREE.RingGeometry(0.32, 0.44, 28);
const RING_MAT = new THREE.MeshBasicMaterial({ color: 0xf59e0b, side: THREE.DoubleSide, transparent: true, opacity: 0.88 });
const HERO_MAT_VISOR = new THREE.MeshStandardMaterial({ color: 0x7dd3fc, emissive: 0x38bdf8, emissiveIntensity: 1.4, roughness: 0.2 });
const PACK_MAT_VISOR = new THREE.MeshStandardMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.25, depthWrite: false });

const runnerRigs = [];
const runnerHitboxes = [];

function createHumanoidRig(runnerIdx) {
  const laneGroup = new THREE.Group();
  const bodies = {};
  const coloredMeshes = [];

  function addPart(bodyName, buildFn) {
    const g = new THREE.Group();
    buildFn(g);
    laneGroup.add(g);
    bodies[bodyName] = g;
  }

  function reg(mesh, role) {
    coloredMeshes.push({ mesh, role });
    return mesh;
  }

  // 1. Pelvis
  addPart('pelvis', (g) => {
    g.add(reg(makeCapsuleLimb(0.082, 0.19, HERO_MAT_PRIMARY), 'primary'));
  });

  // 2. Torso (cintura, pecho y barra de hombros — sin cabeza)
  addPart('torso', (g) => {
    const waist = reg(makeCapsuleLimb(0.102, 0.20, HERO_MAT_PRIMARY), 'primary');
    waist.rotation.x = Math.PI * 0.5;
    waist.position.set(0, 0, 0.12);
    g.add(waist);

    const chest = reg(makeCapsuleLimb(0.115, 0.13, HERO_MAT_PRIMARY), 'primary');
    chest.position.set(0, 0, 0.27);
    g.add(chest);

    const shoulders = reg(makeCapsuleLimb(0.054, 0.42, HERO_MAT_ACCENT), 'accent');
    shoulders.position.set(0, 0, 0.36);
    g.add(shoulders);

    // Hitbox invisible para selección por clic
    const hit = new THREE.Mesh(HITBOX_GEO, HITBOX_MAT);
    hit.position.set(0, 0, 0.22);
    hit.userData.runnerIdx = runnerIdx;
    g.add(hit);
    runnerHitboxes.push(hit);
  });

  // 2b. Cuello y Cabeza articulada con visor frontal
  addPart('head', (g) => {
    const neckJoint = reg(makeSphereMesh(0.048, 10, HERO_MAT_JOINT), 'joint');
    g.add(neckJoint);
    const neckLimb = reg(makeCapsuleLimb(0.044, 0.06, HERO_MAT_ACCENT), 'accent');
    neckLimb.rotation.x = Math.PI * 0.5;
    neckLimb.position.set(0, 0, 0.03);
    g.add(neckLimb);
    const cranium = reg(makeSphereMesh(0.102, 14, HERO_MAT_PRIMARY), 'primary');
    cranium.position.set(0, 0, 0.135);
    cranium.castShadow = true;
    g.add(cranium);
    const visor = reg(new THREE.Mesh(VISOR_GEO, HERO_MAT_VISOR), 'visor');
    visor.position.set(0.088, 0, 0.145);
    g.add(visor);
  });

  // 3. Brazos (superior + antebrazo + mano + articulación codo/hombro)
  for (const side of ['r', 'l']) {
    addPart(`upper_arm_${side}`, (g) => {
      const joint = reg(makeSphereMesh(0.054, 12, HERO_MAT_JOINT), 'joint');
      g.add(joint);
      const limb = reg(makeCapsuleLimb(0.044, 0.27, HERO_MAT_PRIMARY), 'primary');
      limb.rotation.x = Math.PI * 0.5;
      limb.position.set(0, 0, -0.135);
      g.add(limb);
    });

    addPart(`forearm_${side}`, (g) => {
      const elbow = reg(makeSphereMesh(0.046, 10, HERO_MAT_JOINT), 'joint');
      g.add(elbow);
      const limb = reg(makeCapsuleLimb(0.036, 0.24, HERO_MAT_ACCENT), 'accent');
      limb.rotation.x = Math.PI * 0.5;
      limb.position.set(0, 0, -0.12);
      g.add(limb);
      const hand = reg(makeSphereMesh(0.044, 10, HERO_MAT_SHOE), 'shoe');
      hand.position.set(0, 0, -0.26);
      g.add(hand);
    });
  }

  // 4. Piernas (muslo + espinilla + pie/zapatilla + articulaciones cadera/rodilla/tobillo)
  for (const side of ['r', 'l']) {
    addPart(`thigh_${side}`, (g) => {
      const hip = reg(makeSphereMesh(0.072, 12, HERO_MAT_JOINT), 'joint');
      g.add(hip);
      const limb = reg(makeCapsuleLimb(0.066, 0.41, HERO_MAT_PRIMARY), 'primary');
      limb.rotation.x = Math.PI * 0.5;
      limb.position.set(0, 0, -0.205);
      g.add(limb);
    });

    addPart(`shin_${side}`, (g) => {
      const knee = reg(makeSphereMesh(0.058, 12, HERO_MAT_JOINT), 'joint');
      g.add(knee);
      const limb = reg(makeCapsuleLimb(0.048, 0.40, HERO_MAT_ACCENT), 'accent');
      limb.rotation.x = Math.PI * 0.5;
      limb.position.set(0, 0, -0.20);
      g.add(limb);
    });

    addPart(`foot_${side}`, (g) => {
      const ankle = reg(makeSphereMesh(0.044, 10, HERO_MAT_JOINT), 'joint');
      g.add(ankle);
      const shoe = reg(new THREE.Mesh(SHOE_GEO, HERO_MAT_SHOE), 'shoe');
      shoe.position.set(0.05, 0, -0.045);
      shoe.castShadow = true;
      g.add(shoe);
    });
  }

  // Aro luminoso en el suelo bajo el corredor destacado
  const shadowRing = new THREE.Mesh(RING_GEO, RING_MAT);
  shadowRing.position.z = 0.015;
  shadowRing.visible = false;
  laneGroup.add(shadowRing);

  worldRoot.add(laneGroup);
  return { laneGroup, bodies, coloredMeshes, shadowRing, isHeroStyled: null };
}

function setRunnerStyle(rig, isHero) {
  if (rig.isHeroStyled === isHero) return;
  rig.isHeroStyled = isHero;
  for (const { mesh, role } of rig.coloredMeshes) {
    if (role === 'primary') mesh.material = isHero ? HERO_MAT_PRIMARY : PACK_MAT_PRIMARY;
    else if (role === 'accent') mesh.material = isHero ? HERO_MAT_ACCENT : PACK_MAT_ACCENT;
    else if (role === 'joint') mesh.material = isHero ? HERO_MAT_JOINT : PACK_MAT_JOINT;
    else if (role === 'visor') mesh.material = isHero ? HERO_MAT_VISOR : PACK_MAT_VISOR;
    else mesh.material = isHero ? HERO_MAT_SHOE : PACK_MAT_SHOE;
  }
}

// Cono visual 3D de visión de 60° desde la cabeza del corredor enfocado
const VISION_RAYS = 9;
const visionGroup = new THREE.Group();
worldRoot.add(visionGroup);
const visionRayLines = [];
const visionHitDots = [];
const VIS_CLEAR_MAT = new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.26 });
const VIS_HIT_MAT = new THREE.LineBasicMaterial({ color: 0xf59e0b, transparent: true, opacity: 0.68 });
const VIS_DOT_GEO = new THREE.SphereGeometry(0.055, 8, 8);
const VIS_DOT_MAT = new THREE.MeshBasicMaterial({ color: 0xf43f5e, transparent: true, opacity: 0.9 });
for (let k = 0; k < VISION_RAYS; k++) {
  const posArr = new Float32Array(6);
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(posArr, 3));
  const line = new THREE.Line(g, VIS_CLEAR_MAT);
  line.frustumCulled = false;
  visionGroup.add(line);
  visionRayLines.push({ line, posArr, attr: g.attributes.position });

  const dot = new THREE.Mesh(VIS_DOT_GEO, VIS_DOT_MAT);
  dot.visible = false;
  visionGroup.add(dot);
  visionHitDots.push(dot);
}
const fanPos = new Float32Array((VISION_RAYS + 1) * 3);
const fanIdx = [];
for (let k = 0; k < VISION_RAYS - 1; k++) fanIdx.push(0, k + 1, k + 2);
const fanGeo = new THREE.BufferGeometry();
fanGeo.setAttribute('position', new THREE.BufferAttribute(fanPos, 3));
fanGeo.setIndex(fanIdx);
const fanMesh = new THREE.Mesh(
  fanGeo,
  new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.08, side: THREE.DoubleSide, depthWrite: false })
);
fanMesh.frustumCulled = false;
visionGroup.add(fanMesh);

function updateVisionCone(vis) {
  if (!vis || !vis.eye || !vis.pts) {
    visionGroup.visible = false;
    return;
  }
  visionGroup.visible = true;
  const [ex, ey, ez] = vis.eye;
  fanPos[0] = ex; fanPos[1] = ey; fanPos[2] = ez;
  for (let k = 0; k < VISION_RAYS && k < vis.pts.length; k++) {
    const [px, py, pz] = vis.pts[k];
    const isHit = Boolean(vis.hits && vis.hits[k]);
    const r = visionRayLines[k];
    r.posArr[0] = ex; r.posArr[1] = ey; r.posArr[2] = ez;
    r.posArr[3] = px; r.posArr[4] = py; r.posArr[5] = pz;
    r.attr.needsUpdate = true;
    r.line.material = isHit ? VIS_HIT_MAT : VIS_CLEAR_MAT;
    visionHitDots[k].visible = isHit;
    if (isHit) visionHitDots[k].position.set(px, py, pz);
    const fi = (k + 1) * 3;
    fanPos[fi] = px; fanPos[fi + 1] = py; fanPos[fi + 2] = pz;
  }
  fanGeo.attributes.position.needsUpdate = true;
}

// Estela 3D de velocidad tras el corredor enfocado
const trailPos = new Float32Array(TRAIL_MAX * 3);
const trailGeo = new THREE.BufferGeometry();
trailGeo.setAttribute('position', new THREE.BufferAttribute(trailPos, 3));
trailGeo.setDrawRange(0, 0);
const trailLine = new THREE.Line(
  trailGeo,
  new THREE.LineBasicMaterial({ color: 0xf59e0b, transparent: true, opacity: 0.78 })
);
trailLine.frustumCulled = false;
scene.add(trailLine);
const trailPoints = [];
let lastFocusIdx = -1;
let lastTrailElapsed = 0;
let shadowTick = 0;

// ---------------------------------------------------------------------------
// Actualización 3D + HUD + Redes y Gráficas
// ---------------------------------------------------------------------------
function updateFromState(st) {
  uiState.latestState = st;
  uiState.goalDist = st.goal_dist;
  goalGroup.position.set(st.goal_dist, 0, 0);

  const runners = st.runners || [];
  while (runnerRigs.length < runners.length) {
    runnerRigs.push(createHumanoidRig(runnerRigs.length));
  }

  const focusIdx = st.focus_idx;
  for (let i = 0; i < runners.length; i++) {
    const r = runners[i];
    const rig = runnerRigs[i];
    const isFocus = i === focusIdx;

    rig.laneGroup.visible = uiState.showAllRunners || isFocus;
    rig.laneGroup.position.set(0, 0, 0);
    setRunnerStyle(rig, isFocus);

    for (let b = 0; b < BODY_NAMES.length; b++) {
      const bName = BODY_NAMES[b];
      const pose = r.poses[b];
      const meshGroup = rig.bodies[bName];
      if (!meshGroup || !pose) continue;
      meshGroup.position.set(pose[0], pose[1], pose[2]);
      meshGroup.quaternion.set(pose[4], pose[5], pose[6], pose[3]);
    }

    rig.shadowRing.visible = isFocus;
    rig.shadowRing.position.set(r.x, r.y, 0.015);
  }

  // Actualizar estela del corredor enfocado en pista única
  const fRunner = runners[focusIdx];
  if (fRunner) {
    const tx = fRunner.x;
    const ty = fRunner.z + 0.1;
    const tz = -fRunner.y;
    const restarted = fRunner.elapsed_s < lastTrailElapsed;
    if (
      focusIdx !== lastFocusIdx ||
      restarted ||
      (trailPoints.length > 0 && Math.abs(tx - trailPoints[trailPoints.length - 1][0]) > 1.5)
    ) {
      trailPoints.length = 0;
      lastFocusIdx = focusIdx;
    }
    lastTrailElapsed = fRunner.elapsed_s;
    trailPoints.push([tx, ty, tz]);
    if (trailPoints.length > TRAIL_MAX) trailPoints.shift();

    for (let k = 0; k < trailPoints.length; k++) {
      trailPos[k * 3] = trailPoints[k][0];
      trailPos[k * 3 + 1] = trailPoints[k][1];
      trailPos[k * 3 + 2] = trailPoints[k][2];
    }
    trailGeo.attributes.position.needsUpdate = true;
    trailGeo.setDrawRange(0, trailPoints.length);

    // Mover centro de luz solar siguiendo al corredor enfocado
    sunLight.position.set(tx + 12, 24, tz + 14);
    sunLight.target.position.set(tx + 2, 0, tz);
  }
  if (uiState.speedMult < 15 || (++shadowTick & 1) === 0) {
    renderer.shadowMap.needsUpdate = true;
  }

  updateVisionCone(st.vision);
  updateHUD(st, fRunner);
  updateLeaderboard(st);
  handleGoalBanner(st);
  drawActorNN(st.nn);
  if (st.history) drawRLChart(st.history, st);
}

function handleGoalBanner(st) {
  const achieved = st.goals_count > 0;
  dom.badgeGoal.classList.toggle('hidden', !achieved);

  if (!achieved) {
    uiState.lastGoalSeq = st.goal_event_seq || 0;
    dom.goalBanner.classList.add('hidden');
    return;
  }

  const seq = st.goal_event_seq || 0;
  if (seq > uiState.lastGoalSeq) {
    const isFirst = uiState.lastGoalSeq === 0;
    uiState.lastGoalSeq = seq;
    if (isFirst || st.last_goal_time <= (st.best_goal_time ?? 999)) {
      dom.goalSubtitle.textContent = `Meta de ${Math.round(st.goal_dist)}m completada con Aprendizaje por Refuerzo (PPO)`;
      dom.gStatTime.textContent = `${(st.last_goal_time || 0).toFixed(2)}s`;
      dom.gStatSpd.textContent = `${(st.last_goal_speed || 0).toFixed(2)} m/s`;
      dom.gStatUpd.textContent = `#${st.updates_done}`;
      dom.gStatLane.textContent = `#${(st.last_goal_runner || 0) + 1}`;
      dom.goalBanner.classList.remove('hidden');

      clearTimeout(uiState.bannerTimer);
      uiState.bannerTimer = setTimeout(() => dom.goalBanner.classList.add('hidden'), 9000);
    }
  }
}

const lbPool = [];
function ensureLbPool() {
  if (lbPool.length > 0) return;
  for (let i = 0; i < 6; i++) {
    const el = document.createElement('div');
    el.className = 'lb-row';
    const pos = document.createElement('span');
    pos.className = `lb-pos p${i + 1}`;
    pos.textContent = String(i + 1);
    const car = document.createElement('span');
    car.className = 'lb-car';
    const dist = document.createElement('span');
    dist.className = 'lb-pct';
    const spd = document.createElement('span');
    spd.className = 'lb-spd';
    el.append(pos, car, dist, spd);
    dom.lbRows.appendChild(el);
    lbPool.push({ el, car, dist, spd });
  }
}

function updateLeaderboard(st) {
  if (!st.runners || st.runners.length === 0) return;
  ensureLbPool();
  const sorted = [...st.runners].sort((a, b) => b.x - a.x).slice(0, 6);
  for (let i = 0; i < 6; i++) {
    const slot = lbPool[i];
    const r = sorted[i];
    if (!r) {
      slot.el.classList.add('hidden');
      continue;
    }
    slot.el.classList.remove('hidden');
    slot.el.dataset.idx = String(r.id);
    slot.el.classList.toggle('selected', r.id === st.focus_idx);
    slot.car.textContent = `Corredor #${r.id + 1}`;
    slot.dist.textContent = `${r.x.toFixed(1)}m`;
    slot.spd.textContent = `${r.vx.toFixed(1)}`;
  }
}

function updateHUD(st, fRunner) {
  dom.badgeUpd.textContent = `PPO #${String(st.updates_done).padStart(2, '0')}`;
  const bestX = Math.max(0, st.best_dist);
  dom.hudBestX.textContent = `${bestX.toFixed(1)} / ${Math.round(st.goal_dist)}m`;
  const pct = Math.min(100, (bestX / Math.max(1, st.goal_dist)) * 100);
  dom.hudProgFill.style.width = `${pct.toFixed(1)}%`;

  const bestT = st.best_goal_time != null ? ` · Mejor meta: ${st.best_goal_time.toFixed(2)}s` : '';
  dom.hudSpeedMain.textContent = `Vel máx: ${st.best_speed.toFixed(1)} m/s${bestT}`;
  const stepsStr = st.total_steps >= 1000 ? `${(st.total_steps / 1000).toFixed(1)}k` : String(st.total_steps);
  dom.hudStepsSub.textContent = `${stepsStr} pasos · ${st.episodes_done} episodios · Metas: ${st.goals_count}`;

  const spdTag = st.real_speed_x && st.real_speed_x > 1.1 ? ` · ${st.real_speed_x.toFixed(1)}x` : '';
  dom.rolloutLbl.textContent = `Lote: ${Math.round(st.rollout_pct)}%${spdTag}`;
  dom.focusTag.textContent = st.is_manual_focus ? `Corredor #${st.focus_idx + 1} (Fijo)` : `Líder · #${st.focus_idx + 1}`;
  dom.btnFocusAuto.classList.toggle('active', !st.is_manual_focus);

  if (fRunner) {
    dom.mVel.textContent = `${fRunner.vx.toFixed(1)} m/s`;
    dom.mDist.textContent = `${fRunner.x.toFixed(1)} m`;
    dom.mUp.textContent = `${Math.round(Math.max(0, fRunner.upright) * 100)}%`;
  }
  dom.mVal.textContent = st.value_est.toFixed(1);
  dom.chartStd.textContent = `Ruido σ: ${st.policy_std.toFixed(2)}`;
}

// ---------------------------------------------------------------------------
// Canvases Retina: Red Actor PPO & Curva de Aprendizaje
// ---------------------------------------------------------------------------
const canvasSizeCache = new Map();
function sizeCanvasHiDPI(canvas) {
  let cached = canvasSizeCache.get(canvas);
  if (!cached) {
    const rect = canvas.parentElement.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(120, Math.floor(rect.width));
    const h = Math.max(80, Math.floor(rect.height));
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr;
      canvas.height = h * dpr;
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    cached = { ctx, w, h };
    canvasSizeCache.set(canvas, cached);
  }
  return cached;
}

function drawActorNN(nn) {
  if (!nn) return;
  const { ctx, w, h } = sizeCanvasHiDPI(dom.nnCanvas);
  ctx.clearRect(0, 0, w, h);

  const layers = [nn.in, nn.h1, nn.h2, nn.out];
  const leftPad = 42;
  const rightPad = 48;
  const usableW = Math.max(60, w - leftPad - rightPad);
  const usableH = Math.max(50, h - 16);

  const nodePos = layers.map((vals, lIdx) => {
    const n = vals.length;
    const x = leftPad + (lIdx * usableW) / 3;
    const span = usableH * 0.92;
    const y0 = h * 0.5 - span * 0.5;
    return vals.map((_, j) => [x, n === 1 ? h * 0.5 : y0 + (j * span) / (n - 1)]);
  });

  // Sinapsis estilizadas guiadas por actividad
  for (let l = 0; l < 3; l++) {
    const src = nodePos[l];
    const dst = nodePos[l + 1];
    const aSrc = layers[l];
    const aDst = layers[l + 1];
    for (let i = 0; i < src.length; i++) {
      for (let j = 0; j < dst.length; j++) {
        if ((i + j) % 2 !== 0 && l > 0) continue;
        const prod = (aSrc[i] || 0) * (aDst[j] || 0);
        const mag = Math.min(1, Math.abs(prod) * 1.3);
        if (mag < 0.08) continue;
        ctx.strokeStyle = prod >= 0
          ? `rgba(56, 189, 248, ${(0.08 + 0.52 * mag).toFixed(2)})`
          : `rgba(244, 63, 94, ${(0.08 + 0.52 * mag).toFixed(2)})`;
        ctx.lineWidth = mag > 0.55 ? 1.4 : 0.7;
        ctx.beginPath();
        ctx.moveTo(src[i][0], src[i][1]);
        ctx.lineTo(dst[j][0], dst[j][1]);
        ctx.stroke();
      }
    }
  }

  const inLabels = ['Alt.Z', 'Torso', 'Vel.X', 'Abdom', 'Pier.D', 'Pier.I', 'Braz.D', 'Braz.I', 'Pie.D', 'Pie.I', 'Vis60°'];
  ctx.font = '9.5px -apple-system, BlinkMacSystemFont, sans-serif';
  ctx.textBaseline = 'middle';

  for (let l = 0; l < layers.length; l++) {
    const coords = nodePos[l];
    const vals = layers[l];
    const r = l === 3 ? 3.1 : l === 0 ? 4.0 : 4.2;
    for (let j = 0; j < coords.length; j++) {
      const [nx, ny] = coords[j];
      const v = vals[j] || 0;
      const mag = Math.min(1, Math.abs(v));
      if (l === 0) {
        ctx.textAlign = 'right';
        ctx.fillStyle = '#94a3b8';
        ctx.fillText(inLabels[j] || '', nx - 7, ny);
      }
      ctx.fillStyle = v >= 0
        ? `rgb(${Math.round(20 + 25 * mag)}, ${Math.round(45 + 145 * mag)}, ${Math.round(65 + 160 * mag)})`
        : `rgb(${Math.round(50 + 190 * mag)}, ${Math.round(24 + 40 * mag)}, ${Math.round(38 + 56 * mag)})`;
      ctx.beginPath();
      ctx.arc(nx, ny, r, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = mag > 0.5 ? '#f8fafc' : '#475569';
      ctx.lineWidth = 0.9;
      ctx.stroke();
    }
  }

  ctx.textAlign = 'left';
  ctx.fillStyle = '#94a3b8';
  ctx.fillText('Torso', nodePos[3][1][0] + 7, nodePos[3][1][1]);
  ctx.fillText('Pierna D', nodePos[3][5][0] + 7, nodePos[3][5][1]);
  ctx.fillText('Pierna I', nodePos[3][10][0] + 7, nodePos[3][10][1]);
  ctx.fillText('Brazos', nodePos[3][16][0] + 7, nodePos[3][16][1]);
}

let cachedHistory = [];
function drawRLChart(history, st) {
  cachedHistory = history;
  const { ctx, w, h } = sizeCanvasHiDPI(dom.chartCanvas);
  ctx.clearRect(0, 0, w, h);

  if (history.length >= 2) {
    const prev = history[history.length - 2].mean_reward;
    const cur = history[history.length - 1].mean_reward;
    dom.chartDelta.textContent = `Recompensa: ${cur.toFixed(0)} (${cur - prev >= 0 ? '+' : ''}${(cur - prev).toFixed(0)})`;
    dom.chartDelta.style.color = cur >= prev ? '#10b981' : '#f43f5e';
  } else if (history.length === 1) {
    dom.chartDelta.textContent = `Recompensa: ${history[0].mean_reward.toFixed(0)}`;
    dom.chartDelta.style.color = '#38bdf8';
  } else {
    dom.chartDelta.textContent = `Primer lote PPO (${Math.round(st.rollout_pct)}%)`;
    dom.chartDelta.style.color = '#64748b';
  }

  const padL = 36;
  const padR = 30;
  const padT = 10;
  const padB = 12;
  const iw = Math.max(30, w - padL - padR);
  const ih = Math.max(30, h - padT - padB);

  if (history.length === 0) {
    ctx.font = '10px -apple-system, BlinkMacSystemFont, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = '#64748b';
    ctx.fillText('Entrenando desde 0... esperando actualización PPO #1', w * 0.5, h * 0.5);
    return;
  }

  const minR = Math.min(0, ...history.map((d) => d.mean_reward));
  const maxR = Math.max(60, ...history.map((d) => d.mean_reward)) * 1.12;
  const spanR = Math.max(10, maxR - minR);
  const maxD = Math.max(st.goal_dist, ...history.map((d) => d.best_dist));

  ctx.font = '9.5px -apple-system, BlinkMacSystemFont, sans-serif';
  ctx.textBaseline = 'middle';
  for (const frac of [0, 0.5, 1]) {
    const gy = padT + ih * (1 - frac);
    ctx.strokeStyle = 'rgba(30, 41, 59, 0.9)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, gy);
    ctx.lineTo(w - padR, gy);
    ctx.stroke();

    ctx.textAlign = 'right';
    ctx.fillStyle = '#64748b';
    ctx.fillText(String(Math.round(minR + spanR * frac)), padL - 5, gy);

    ctx.textAlign = 'left';
    ctx.fillStyle = '#38bdf8';
    ctx.fillText(`${Math.round(maxD * frac)}m`, w - padR + 4, gy);
  }

  const ptsR = history.map((d, i) => [
    history.length === 1 ? padL + iw * 0.5 : padL + (i / (history.length - 1)) * iw,
    padT + ih * (1 - Math.max(0, Math.min(1, (d.mean_reward - minR) / spanR))),
  ]);
  const ptsD = history.map((d, i) => [
    history.length === 1 ? padL + iw * 0.5 : padL + (i / (history.length - 1)) * iw,
    padT + ih * (1 - Math.max(0, Math.min(1, d.mean_dist / maxD))),
  ]);

  if (history.length >= 2) {
    const grad = ctx.createLinearGradient(0, padT, 0, padT + ih);
    grad.addColorStop(0, 'rgba(16, 185, 129, 0.25)');
    grad.addColorStop(1, 'rgba(16, 185, 129, 0.01)');
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.moveTo(ptsR[0][0], padT + ih);
    for (const [px, py] of ptsR) ctx.lineTo(px, py);
    ctx.lineTo(ptsR[ptsR.length - 1][0], padT + ih);
    ctx.closePath();
    ctx.fill();

    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ptsD.forEach(([px, py], i) => (i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py)));
    ctx.stroke();

    ctx.strokeStyle = '#10b981';
    ctx.lineWidth = 2.0;
    ctx.beginPath();
    ptsR.forEach(([px, py], i) => (i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py)));
    ctx.stroke();
  }

  for (let i = 0; i < history.length; i++) {
    if (history[i].goals > 0 || history.length === 1) {
      ctx.fillStyle = history[i].goals > 0 ? '#f59e0b' : '#10b981';
      ctx.beginPath();
      ctx.arc(ptsR[i][0], ptsR[i][1], 3, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}

// ---------------------------------------------------------------------------
// Cámaras 3D + Bucle de Renderizado
// ---------------------------------------------------------------------------
const _camGoal = new THREE.Vector3();
const _targetGoal = new THREE.Vector3();
let userOrbiting = false;

controls.addEventListener('start', () => { userOrbiting = true; });
controls.addEventListener('end', () => { userOrbiting = false; });

function setCameraMode(mode) {
  uiState.camMode = mode;
  document.querySelectorAll('.cam-btn[data-cam]').forEach((b) => {
    b.classList.toggle('active', b.dataset.cam === mode);
  });
  if (mode === 'stadium') {
    const span = Math.max(24, uiState.goalDist * 0.65);
    camera.position.set(uiState.goalDist * 0.42 - 8, Math.max(14, span * 0.28), Math.max(26, span * 0.42));
    controls.target.set(uiState.goalDist * 0.5, 0.9, 0);
    controls.update();
  } else if (mode === 'top') {
    const alt = Math.max(32, uiState.goalDist * 0.95);
    camera.position.set(uiState.goalDist * 0.5, alt, 0.5);
    controls.target.set(uiState.goalDist * 0.5, 0, 0);
    controls.update();
  }
}

function updateDynamicCamera(dt) {
  const st = uiState.latestState;
  if (!st || !st.runners || st.runners.length === 0) {
    controls.update();
    return;
  }

  const fIdx = st.focus_idx;
  const r = st.runners[fIdx] || st.runners[0];
  const rx = r.x;
  const rz = -r.y;

  if ((uiState.camMode === 'chase' || uiState.camMode === 'side') && !userOrbiting) {
    const alpha = 1 - Math.exp(-6.5 * dt);
    _targetGoal.set(rx + 0.6, 0.95, rz);
    controls.target.lerp(_targetGoal, alpha);
    if (uiState.camMode === 'chase') {
      _camGoal.set(rx - 2.6, 2.25, rz + 4.4);
    } else {
      _camGoal.set(rx + 0.4, 1.45, rz + 5.6);
    }
    camera.position.lerp(_camGoal, alpha);
  }
  controls.update();
}

function resizeViewport() {
  canvasSizeCache.clear();
  const wrap = dom.sceneCanvas.parentElement;
  const w = Math.max(200, wrap.clientWidth);
  const h = Math.max(200, wrap.clientHeight);
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  if (uiState.latestState) {
    drawActorNN(uiState.latestState.nn);
    if (cachedHistory.length) drawRLChart(cachedHistory, uiState.latestState);
  }
}
window.addEventListener('resize', resizeViewport);

// Clic directo en un humanoide 3D para enfocarlo
const raycaster = new THREE.Raycaster();
const pointerNDC = new THREE.Vector2();
let downXY = [0, 0];

dom.sceneCanvas.addEventListener('pointerdown', (e) => { downXY = [e.clientX, e.clientY]; });
dom.sceneCanvas.addEventListener('pointerup', (e) => {
  if (e.button !== 0) return;
  if (Math.hypot(e.clientX - downXY[0], e.clientY - downXY[1]) > 5) return;
  const rect = dom.sceneCanvas.getBoundingClientRect();
  pointerNDC.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
  pointerNDC.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
  raycaster.setFromCamera(pointerNDC, camera);
  const hits = raycaster.intersectObjects(runnerHitboxes, false);
  const visibleHit = hits.find((h) => h.object.parent?.parent?.visible !== false);
  if (visibleHit) {
    const rIdx = visibleHit.object.userData.runnerIdx;
    sendCmd({ action: 'set_focus', runner_idx: rIdx });
    showToast(`Enfocando Corredor #${rIdx + 1}`);
  }
});

// ---------------------------------------------------------------------------
// Eventos UI & WebSocket
// ---------------------------------------------------------------------------
function sendCmd(payload) {
  if (uiState.ws && uiState.ws.readyState === WebSocket.OPEN) {
    uiState.ws.send(JSON.stringify(payload));
  }
}

function syncUI() {
  dom.btnPause.textContent = uiState.paused ? 'Reanudar' : 'Pausar';
  dom.btnPause.classList.toggle('paused-on', uiState.paused);

  dom.btnEval.textContent = uiState.evalMode ? 'Solo Evaluar' : 'Entrenando';
  dom.btnEval.classList.toggle('eval-on', uiState.evalMode);

  document.querySelectorAll('#speed-group .seg-btn').forEach((b) => {
    b.classList.toggle('active', Number(b.dataset.speed) === uiState.speedMult);
  });
  document.querySelectorAll('#goal-group .seg-btn').forEach((b) => {
    b.classList.toggle('active', Number(b.dataset.goal) === Math.round(uiState.goalDist));
  });
  dom.btnLanes.classList.toggle('active', uiState.showAllRunners);
  dom.btnLanes.textContent = uiState.showAllRunners ? `Ver ${uiState.numEnvs} Corredores` : 'Solo Líder';
}

dom.btnPause.addEventListener('click', () => sendCmd({ action: 'toggle_pause' }));
dom.btnEval.addEventListener('click', () => sendCmd({ action: 'toggle_eval' }));
dom.btnReset.addEventListener('click', () => {
  uiState.lastGoalSeq = 0;
  dom.goalBanner.classList.add('hidden');
  dom.badgeGoal.classList.add('hidden');
  sendCmd({ action: 'reset_rl' });
});
dom.btnLanes.addEventListener('click', () => {
  uiState.showAllRunners = !uiState.showAllRunners;
  syncUI();
});
dom.btnFocusAuto.addEventListener('click', () => sendCmd({ action: 'set_focus', runner_idx: null }));
dom.btnSave.addEventListener('click', () => sendCmd({ action: 'save_model' }));
dom.btnLoad.addEventListener('click', () => sendCmd({ action: 'load_model' }));
dom.btnDismissGoal.addEventListener('click', () => dom.goalBanner.classList.add('hidden'));

dom.btnToggleLb.addEventListener('click', () => {
  const col = dom.leaderboard.classList.toggle('collapsed');
  dom.btnToggleLb.textContent = col ? '+' : '—';
});
dom.lbRows.addEventListener('click', (e) => {
  const row = e.target.closest('.lb-row');
  if (!row) return;
  const idx = Number(row.dataset.idx);
  sendCmd({ action: 'set_focus', runner_idx: idx });
  showToast(`Enfocando Corredor #${idx + 1}`);
});

document.querySelectorAll('#speed-group .seg-btn').forEach((b) => {
  b.addEventListener('click', () => sendCmd({ action: 'set_speed', value: Number(b.dataset.speed) }));
});
document.querySelectorAll('#goal-group .seg-btn').forEach((b) => {
  b.addEventListener('click', () => sendCmd({ action: 'set_goal_dist', value: Number(b.dataset.goal) }));
});
document.querySelectorAll('.cam-btn[data-cam]').forEach((b) => {
  b.addEventListener('click', () => setCameraMode(b.dataset.cam));
});

dom.btnToggleSidebar.addEventListener('click', () => {
  const collapsed = dom.sidebar.classList.toggle('collapsed');
  dom.btnToggleSidebar.textContent = collapsed ? '◀ Panel' : 'Panel ▸';
  setTimeout(resizeViewport, 220);
});

window.addEventListener('keydown', (e) => {
  if (e.code === 'Space') {
    e.preventDefault();
    sendCmd({ action: 'toggle_pause' });
  } else if (e.key === 'c' || e.key === 'C') {
    const order = ['chase', 'side', 'stadium', 'top'];
    setCameraMode(order[(order.indexOf(uiState.camMode) + 1) % order.length]);
  } else if (e.key === 'r' || e.key === 'R') {
    dom.btnReset.click();
  } else if (['1', '2', '3', '4', '5'].includes(e.key)) {
    const speeds = [1, 2, 5, 15, 40];
    sendCmd({ action: 'set_speed', value: speeds[Number(e.key) - 1] });
  }
});

async function bootstrap() {
  resizeViewport();
  const res = await fetch('/config.json', { cache: 'no-store' });
  const cfg = await res.json();
  uiState.numEnvs = cfg.num_envs;
  uiState.goalDist = cfg.goal_dist;
  uiState.trackLength = cfg.track_length || 200.0;
  uiState.trackHalfWidth = cfg.track_half_width || 1.80;
  uiState.obstacles = cfg.obstacles || [];
  buildStadium(uiState.trackHalfWidth, uiState.trackLength, uiState.obstacles);
  syncUI();

  const ws = new WebSocket(`ws://127.0.0.1:${cfg.ws_port}`);
  uiState.ws = ws;

  ws.onmessage = (evt) => {
    const msg = JSON.parse(evt.data);
    if (msg.type === 'init' || msg.type === 'ui_sync') {
      uiState.paused = msg.paused;
      uiState.speedMult = msg.speed_mult;
      uiState.evalMode = msg.eval_mode;
      uiState.goalDist = msg.goal_dist;
      dom.savedDot.classList.toggle('hidden', !msg.has_saved);
      syncUI();
    } else if (msg.type === 'toast') {
      showToast(msg.message, msg.tone);
    } else if (msg.type === 'state') {
      updateFromState(msg);
    }
  };

  ws.onclose = () => showToast('Conexión cerrada', 'warn');
}

let lastFrame = performance.now();
function animate(now) {
  requestAnimationFrame(animate);
  const dt = Math.min(0.05, (now - lastFrame) * 0.001);
  lastFrame = now;

  updateDynamicCamera(dt);
  renderer.render(scene, camera);

  uiState.fpsFrames++;
  if (now - uiState.fpsLastTime >= 750) {
    const fps = Math.round((uiState.fpsFrames * 1000) / (now - uiState.fpsLastTime));
    dom.fpsPill.textContent = `${fps} FPS`;
    uiState.fpsFrames = 0;
    uiState.fpsLastTime = now;
  }
}

bootstrap();
requestAnimationFrame(animate);
