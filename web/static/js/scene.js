import * as THREE from "three";

// ─── City grid layout ──────────────────────────────────────────────────────
// Buildings are deliberately scattered to feel like a real campus/city block.
// Wide roads run between them so there's clear breathing room.
const ZONE_LAYOUT = [
  { key: "waiting",          label: "Waiting Area",         color: 0xe55555, x:-10.0, z: -3.0, w: 2.4, d: 2.0, h: 1.0 },
  { key: "dropout",          label: "Dropout Exit",         color: 0xdc5454, x:-10.5, z:  8.0, w: 2.0, d: 1.6, h: 0.9 },
  { key: "training",         label: "Training Centre",      color: 0x3b82f6, x: -3.5, z: -9.0, w: 2.4, d: 2.0, h: 1.7 },
  { key: "coaching",         label: "Career Coaching",      color: 0xa855f7, x:  5.0, z: -7.0, w: 2.2, d: 1.8, h: 1.5 },
  { key: "interview",        label: "Job Interview Prep",   color: 0x22c55e, x: -2.5, z:  2.0, w: 2.4, d: 2.0, h: 1.6 },
  { key: "entrepreneurship", label: "Entrepreneurship Hub", color: 0xeab308, x:  6.0, z:  3.5, w: 2.6, d: 2.0, h: 1.9 },
  { key: "marketplace",      label: "Marketplace",          color: 0xf97316, x: -1.5, z: 10.0, w: 2.4, d: 1.8, h: 1.4 },
  { key: "employment",       label: "Employment Area",      color: 0x14b8a6, x:  7.0, z:-12.0, w: 2.2, d: 1.8, h: 1.2 },
];

const SHIRT_COLORS = [0x2ea878, 0xe88c40, 0x8470d2, 0x4894dc, 0x30a8a8];

function hexRgb(hex) {
  return [(hex >> 16) & 255, (hex >> 8) & 255, hex & 255];
}

function interventionZone(id) {
  return ({ 0:"waiting", 1:"training", 2:"coaching", 3:"interview",
            4:"employment", 5:"entrepreneurship", 6:"marketplace", 7:"waiting" })[id] ?? "waiting";
}

function candidateZone(candidate, idx, state) {
  if (candidate.dropout_status === 1) return "dropout";
  if (candidate.employment_status === 1) return "employment";
  if (candidate.business_status === 1) {
    return (state.last_candidate_id === idx && state.last_intervention_id === 6)
      ? "marketplace" : "entrepreneurship";
  }
  if (state.last_candidate_id === idx && state.last_intervention_id >= 0) {
    return interventionZone(state.last_intervention_id);
  }
  return "waiting";
}

// ─── Building sign (white card + accent stripe) ────────────────────────────
function makeSign(label, color) {
  const [r, g, b] = hexRgb(color);
  const c = document.createElement("canvas");
  c.width = 512; c.height = 96;
  const ctx = c.getContext("2d");

  // White card
  ctx.fillStyle = "#ffffff";
  const rr = 14;
  ctx.beginPath();
  ctx.moveTo(12 + rr, 8); ctx.arcTo(500, 8, 500, 88, rr);
  ctx.arcTo(500, 88, 12, 88, rr); ctx.arcTo(12, 88, 12, 8, rr);
  ctx.arcTo(12, 8, 500, 8, rr); ctx.closePath();
  ctx.fill();

  // Bottom accent stripe
  ctx.fillStyle = `rgba(${r},${g},${b},0.85)`;
  ctx.fillRect(12, 74, 488, 14);

  // Text
  let fs = 30;
  ctx.textAlign = "center"; ctx.textBaseline = "middle";
  while (fs > 14) {
    ctx.font = `800 ${fs}px Nunito,sans-serif`;
    if (ctx.measureText(label).width < 460) break;
    fs -= 2;
  }
  ctx.fillStyle = "#1c222a";
  ctx.fillText(label, 256, 38);

  const tex = new THREE.CanvasTexture(c);
  const mesh = new THREE.Mesh(
    new THREE.PlaneGeometry(2.0, 0.38),
    new THREE.MeshBasicMaterial({ map: tex, transparent: true, depthWrite: false, side: THREE.DoubleSide }),
  );
  mesh.renderOrder = 20;
  return mesh;
}

// ─── Building (glass walls + interior props) ───────────────────────────────
function makeBuilding(z) {
  const g = new THREE.Group();
  g.position.set(z.x, 0, z.z);
  const [r, gc, b] = hexRgb(z.color);

  // Concrete base
  const base = new THREE.Mesh(
    new THREE.BoxGeometry(z.w + 0.3, 0.12, z.d + 0.3),
    new THREE.MeshStandardMaterial({ color: 0xe2e8f0, roughness: 0.95 }),
  );
  base.position.set(0, 0.06, 0); g.add(base);

  // Opaque back + two side walls (only the camera-facing side is glass)
  const wallMat = new THREE.MeshStandardMaterial({ color: 0xf8fafc, roughness: 0.88 });
  const wallH = z.h;
  const wallY = 0.12 + wallH / 2;
  const thick = 0.08;

  const backW = new THREE.Mesh(new THREE.BoxGeometry(z.w, wallH, thick), wallMat.clone());
  backW.position.set(0, wallY, -z.d / 2); g.add(backW);
  const leftW = new THREE.Mesh(new THREE.BoxGeometry(thick, wallH, z.d), wallMat.clone());
  leftW.position.set(-z.w / 2, wallY, 0); g.add(leftW);
  const rightW = new THREE.Mesh(new THREE.BoxGeometry(thick, wallH, z.d), wallMat.clone());
  rightW.position.set(z.w / 2, wallY, 0); g.add(rightW);
  const roof = new THREE.Mesh(new THREE.BoxGeometry(z.w + 0.06, thick, z.d + 0.06),
    new THREE.MeshStandardMaterial({ color: z.color, roughness: 0.7 }));
  roof.position.set(0, 0.12 + wallH, 0); g.add(roof);

  // Front glass wall — very transparent so you see inside
  const glassMat = new THREE.MeshStandardMaterial({
    color: 0xdbeafe,
    roughness: 0.05,
    metalness: 0.1,
    transparent: true,
    opacity: 0.18,
    side: THREE.DoubleSide,
    depthWrite: false,
  });
  const frontGlass = new THREE.Mesh(new THREE.BoxGeometry(z.w, wallH, thick), glassMat);
  frontGlass.position.set(0, wallY, z.d / 2);
  frontGlass.renderOrder = 5;
  g.add(frontGlass);

  // Interior floor
  const iFloor = new THREE.Mesh(
    new THREE.PlaneGeometry(z.w - 0.2, z.d - 0.15),
    new THREE.MeshStandardMaterial({ color: 0xf1f5f9, roughness: 0.9 }),
  );
  iFloor.rotation.x = -Math.PI / 2;
  iFloor.position.set(0, 0.13, -0.02);
  g.add(iFloor);

  // Interior desk props
  const deskMat = new THREE.MeshStandardMaterial({ color: 0xc8d5e8, roughness: 0.7 });
  const legMat = new THREE.MeshStandardMaterial({ color: 0x94a3b8, roughness: 0.8 });

  function addDesk(dx, dz) {
    const deskH = 0.18;
    const top = new THREE.Mesh(new THREE.BoxGeometry(0.38, 0.04, 0.22), deskMat);
    top.position.set(dx, 0.13 + deskH, dz);
    g.add(top);
    [[0.15, 0.08], [-0.15, 0.08], [0.15, -0.08], [-0.15, -0.08]].forEach(([lx, lz]) => {
      const leg = new THREE.Mesh(new THREE.CylinderGeometry(0.015, 0.015, deskH, 6), legMat);
      leg.position.set(dx + lx, 0.13 + deskH / 2, dz + lz);
      g.add(leg);
    });
    // Monitor
    const mon = new THREE.Mesh(new THREE.BoxGeometry(0.16, 0.12, 0.02),
      new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.5 }));
    mon.position.set(dx - 0.05, 0.13 + deskH + 0.08, dz - 0.06);
    g.add(mon);
  }

  const offX = z.w * 0.22;
  const offZ = z.d * 0.18;
  addDesk(-offX, -offZ);
  addDesk(offX * 0.4, 0);
  if (z.w > 1.8) addDesk(-offX * 0.3, offZ * 0.5);

  // Chair (simple cylinder seat)
  const chairMat = new THREE.MeshStandardMaterial({ color: `#${(z.color).toString(16).padStart(6,"0")}`, roughness: 0.6 });
  [-offX, offX * 0.4].forEach((cx) => {
    const seat = new THREE.Mesh(new THREE.CylinderGeometry(0.1, 0.09, 0.04, 10), chairMat);
    seat.position.set(cx, 0.13 + 0.12, 0.06);
    g.add(seat);
  });

  // Colour accent stripe on base
  const accentRim = new THREE.Mesh(
    new THREE.BoxGeometry(z.w + 0.32, 0.06, z.d + 0.32),
    new THREE.MeshStandardMaterial({ color: z.color, roughness: 0.4 }),
  );
  accentRim.position.set(0, 0.14, 0);
  g.add(accentRim);

  // Building sign (floats above, billboarded)
  const sign = makeSign(z.label, z.color);
  sign.position.set(0, 0.12 + wallH + 0.34, 0);
  g.add(sign);

  g.userData = { glassMat, sign, color: z.color, accentRim };
  return g;
}

// ─── Tree ─────────────────────────────────────────────────────────────────
function makeTree(x, zv, scale = 1.0) {
  const g = new THREE.Group();
  const trunk = new THREE.Mesh(
    new THREE.CylinderGeometry(0.055 * scale, 0.08 * scale, 0.6 * scale, 8),
    new THREE.MeshStandardMaterial({ color: 0x5c3d1e, roughness: 0.9 }),
  );
  trunk.position.y = 0.3 * scale;
  trunk.castShadow = true;
  g.add(trunk);

  // Three layered spheres for a leafy look
  [[0, 0.78, 0, 0.42], [0.15, 0.65, 0.1, 0.32], [-0.1, 0.72, -0.12, 0.28]].forEach(([dx, dy, dz, r]) => {
    const leaf = new THREE.Mesh(
      new THREE.SphereGeometry(r * scale, 10, 10),
      new THREE.MeshStandardMaterial({ color: 0x3a7d44, roughness: 0.85 }),
    );
    leaf.position.set(dx * scale, dy * scale, dz * scale);
    leaf.castShadow = true;
    g.add(leaf);
  });
  g.position.set(x, 0, zv);
  return g;
}

// ─── Lamp post ────────────────────────────────────────────────────────────
function makeLamp(x, zv) {
  const g = new THREE.Group();
  const post = new THREE.Mesh(
    new THREE.CylinderGeometry(0.04, 0.05, 1.6, 8),
    new THREE.MeshStandardMaterial({ color: 0x64748b, roughness: 0.6, metalness: 0.5 }),
  );
  post.position.y = 0.8;
  post.castShadow = true;
  g.add(post);
  const arm = new THREE.Mesh(
    new THREE.CylinderGeometry(0.025, 0.025, 0.45, 6),
    new THREE.MeshStandardMaterial({ color: 0x64748b, roughness: 0.5, metalness: 0.6 }),
  );
  arm.rotation.z = Math.PI / 2;
  arm.position.set(0.2, 1.58, 0);
  g.add(arm);
  const bulb = new THREE.Mesh(
    new THREE.SphereGeometry(0.07, 8, 8),
    new THREE.MeshStandardMaterial({ color: 0xfffbeb, emissive: 0xfef3c7, emissiveIntensity: 0.6 }),
  );
  bulb.position.set(0.42, 1.56, 0);
  g.add(bulb);
  g.position.set(x, 0, zv);
  return g;
}

// ─── Parked car ───────────────────────────────────────────────────────────
const CAR_COLORS = [0xdc2626, 0x1d4ed8, 0x16a34a, 0xca8a04, 0x6d28d9, 0x475569];
let _carColorIdx = 0;
function makeCar(x, zv, ry = 0) {
  const col = CAR_COLORS[_carColorIdx % CAR_COLORS.length];
  _carColorIdx++;
  const g = new THREE.Group();
  // Body
  const body = new THREE.Mesh(
    new THREE.BoxGeometry(0.55, 0.22, 1.0),
    new THREE.MeshStandardMaterial({ color: col, roughness: 0.35, metalness: 0.45 }),
  );
  body.position.y = 0.19;
  body.castShadow = true;
  g.add(body);
  // Cabin
  const cabin = new THREE.Mesh(
    new THREE.BoxGeometry(0.44, 0.18, 0.58),
    new THREE.MeshStandardMaterial({ color: col, roughness: 0.3, metalness: 0.4 }),
  );
  cabin.position.set(0, 0.38, -0.06);
  g.add(cabin);
  // Windshield
  const glass = new THREE.Mesh(
    new THREE.BoxGeometry(0.42, 0.16, 0.04),
    new THREE.MeshStandardMaterial({ color: 0x93c5fd, roughness: 0.1, transparent: true, opacity: 0.7 }),
  );
  glass.position.set(0, 0.38, 0.23);
  g.add(glass);
  // Wheels
  const wheelMat = new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.8 });
  [[-0.3, 0.1, 0.35], [0.3, 0.1, 0.35], [-0.3, 0.1, -0.35], [0.3, 0.1, -0.35]].forEach(([wx, wy, wz]) => {
    const w = new THREE.Mesh(new THREE.CylinderGeometry(0.1, 0.1, 0.08, 10), wheelMat);
    w.rotation.z = Math.PI / 2;
    w.position.set(wx, wy, wz);
    g.add(w);
  });
  g.rotation.y = ry;
  g.position.set(x, 0, zv);
  return g;
}

// ─── Bench ────────────────────────────────────────────────────────────────
function makeBench(x, zv, ry = 0) {
  const g = new THREE.Group();
  const seatMat = new THREE.MeshStandardMaterial({ color: 0x92400e, roughness: 0.85 });
  const metalMat = new THREE.MeshStandardMaterial({ color: 0x475569, roughness: 0.6, metalness: 0.5 });
  const seat = new THREE.Mesh(new THREE.BoxGeometry(0.7, 0.04, 0.22), seatMat);
  seat.position.y = 0.22;
  g.add(seat);
  const back = new THREE.Mesh(new THREE.BoxGeometry(0.7, 0.2, 0.03), seatMat);
  back.position.set(0, 0.35, -0.09);
  g.add(back);
  [[-0.28, 0.11, 0], [0.28, 0.11, 0]].forEach(([lx, ly, lz]) => {
    const leg = new THREE.Mesh(new THREE.CylinderGeometry(0.025, 0.025, 0.22, 6), metalMat);
    leg.position.set(lx, ly, lz);
    g.add(leg);
  });
  g.rotation.y = ry;
  g.position.set(x, 0, zv);
  return g;
}

// ─── Bike ────────────────────────────────────────────────────────────────
function makeBike(x, zv, ry = 0) {
  const g = new THREE.Group();
  const frameMat = new THREE.MeshStandardMaterial({ color: 0xef4444, roughness: 0.5, metalness: 0.5 });
  const wheelMat = new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.8 });
  // Wheels (thin rings)
  [-0.28, 0.28].forEach((wz) => {
    const ring = new THREE.Mesh(new THREE.TorusGeometry(0.14, 0.025, 6, 16), wheelMat);
    ring.rotation.y = Math.PI / 2;
    ring.position.set(0, 0.15, wz);
    g.add(ring);
  });
  // Frame (simplified box)
  const frame = new THREE.Mesh(new THREE.BoxGeometry(0.04, 0.18, 0.58), frameMat);
  frame.position.set(0, 0.22, 0);
  frame.rotation.z = 0.18;
  g.add(frame);
  // Handlebars
  const bar = new THREE.Mesh(new THREE.BoxGeometry(0.25, 0.025, 0.025), frameMat);
  bar.position.set(0, 0.36, 0.26);
  g.add(bar);
  g.rotation.y = ry;
  g.position.set(x, 0, zv);
  return g;
}

// ─── Garden patch ─────────────────────────────────────────────────────────
function makeGarden(x, zv, w = 1.0, d = 0.8) {
  const g = new THREE.Group();
  const soil = new THREE.Mesh(
    new THREE.BoxGeometry(w, 0.06, d),
    new THREE.MeshStandardMaterial({ color: 0x78533e, roughness: 1.0 }),
  );
  soil.position.y = 0.03;
  g.add(soil);
  // A few flower spots
  for (let i = 0; i < 5; i++) {
    const fx = (Math.random() - 0.5) * (w * 0.7);
    const fz = (Math.random() - 0.5) * (d * 0.65);
    const stem = new THREE.Mesh(
      new THREE.CylinderGeometry(0.015, 0.015, 0.18, 5),
      new THREE.MeshStandardMaterial({ color: 0x4d7c0f, roughness: 0.8 }),
    );
    stem.position.set(fx, 0.15, fz);
    g.add(stem);
    const petal = new THREE.Mesh(
      new THREE.SphereGeometry(0.06, 6, 6),
      new THREE.MeshStandardMaterial({ color: [0xff6b6b, 0xffd93d, 0xff8c42, 0xa8e6cf][i % 4], roughness: 0.7 }),
    );
    petal.position.set(fx, 0.26, fz);
    g.add(petal);
  }
  g.position.set(x, 0, zv);
  return g;
}

// ─── Avatar ────────────────────────────────────────────────────────────────
function makeAvatar(id) {
  const group = new THREE.Group();
  group.userData.id = id;

  const shirt = new THREE.Mesh(
    new THREE.CapsuleGeometry(0.16, 0.26, 6, 10),
    new THREE.MeshStandardMaterial({ color: SHIRT_COLORS[id % SHIRT_COLORS.length], roughness: 0.45 }),
  );
  shirt.position.y = 0.4;
  shirt.castShadow = true;
  group.add(shirt);

  const head = new THREE.Mesh(
    new THREE.SphereGeometry(0.14, 16, 16),
    new THREE.MeshStandardMaterial({ color: 0xf5d0a9, roughness: 0.7 }),
  );
  head.position.y = 0.74;
  head.castShadow = true;
  group.add(head);

  // Selection ring
  const ring = new THREE.Mesh(
    new THREE.RingGeometry(0.24, 0.32, 32),
    new THREE.MeshBasicMaterial({ color: 0x3b82f6, transparent: true, opacity: 0, side: THREE.DoubleSide, depthWrite: false }),
  );
  ring.rotation.x = -Math.PI / 2;
  ring.position.y = 0.03;
  group.add(ring);
  group.userData.ring = ring;

  // Number badge floating above head
  const tc = document.createElement("canvas");
  tc.width = 128; tc.height = 128;
  const tctx = tc.getContext("2d");
  const bg = SHIRT_COLORS[id % SHIRT_COLORS.length];
  const [tr, tg, tb] = hexRgb(bg);
  tctx.clearRect(0, 0, 128, 128);
  tctx.fillStyle = "#ffffff";
  tctx.beginPath(); tctx.arc(64, 64, 50, 0, Math.PI * 2); tctx.fill();
  tctx.strokeStyle = `rgb(${tr},${tg},${tb})`; tctx.lineWidth = 8; tctx.stroke();
  tctx.fillStyle = `rgb(${tr},${tg},${tb})`;
  tctx.font = "800 56px Nunito,sans-serif";
  tctx.textAlign = "center"; tctx.textBaseline = "middle";
  tctx.fillText(String(id + 1), 64, 68);

  const tagTex = new THREE.CanvasTexture(tc);
  const badge = new THREE.Mesh(
    new THREE.PlaneGeometry(0.3, 0.3),
    new THREE.MeshBasicMaterial({ map: tagTex, transparent: true, depthTest: false, depthWrite: false }),
  );
  badge.position.set(0, 1.05, 0);
  badge.renderOrder = 30;
  group.add(badge);
  group.userData.backTag = badge;
  group.userData.target = new THREE.Vector3();
  group.userData.selected = false;
  return group;
}

// ─── Scene ────────────────────────────────────────────────────────────────
export function createScene(canvas) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false });
  renderer.setClearColor(0xe8ecf2, 1);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  if ("outputColorSpace" in renderer) renderer.outputColorSpace = THREE.SRGBColorSpace;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xdde6f4);
  scene.fog = new THREE.Fog(0xdde6f4, 40, 80);

  const camera = new THREE.PerspectiveCamera(44, 1, 0.1, 200);
  camera.position.set(18, 20, 22);
  camera.lookAt(-1.0, 0.0, 0.5);

  // Daylight
  scene.add(new THREE.HemisphereLight(0xffffff, 0xbfd3f0, 1.05));
  const sun = new THREE.DirectionalLight(0xfff9e8, 1.25);
  sun.position.set(7, 20, 6);
  sun.castShadow = true;
  sun.shadow.mapSize.set(1024, 1024);
  Object.assign(sun.shadow.camera, { near: 1, far: 80, left: -24, right: 24, top: 24, bottom: -24 });
  scene.add(sun);

  // ── Ground (concrete) ──
  const gnd = document.createElement("canvas");
  gnd.width = 512; gnd.height = 512;
  const gc2 = gnd.getContext("2d");
  gc2.fillStyle = "#dde3ec"; gc2.fillRect(0, 0, 512, 512);
  // speckle
  gc2.globalAlpha = 0.12;
  for (let i = 0; i < 300; i++) {
    const sx = Math.random() * 512, sy = Math.random() * 512;
    gc2.fillStyle = Math.random() > 0.5 ? "#c8d0de" : "#e8eef8";
    gc2.fillRect(sx, sy, 2 + Math.random() * 3, 2 + Math.random() * 3);
  }
  gc2.globalAlpha = 1;
  const gTex = new THREE.CanvasTexture(gnd);
  gTex.wrapS = gTex.wrapT = THREE.RepeatWrapping;
  gTex.repeat.set(6, 6);
  const floor = new THREE.Mesh(
    new THREE.PlaneGeometry(60, 60),
    new THREE.MeshStandardMaterial({ map: gTex, color: 0xdde3ec, roughness: 0.92 }),
  );
  floor.rotation.x = -Math.PI / 2;
  floor.receiveShadow = true;
  scene.add(floor);

  // ── Roads ──────────────────────────────────────────────────────────────
  const roadMat = new THREE.MeshStandardMaterial({ color: 0xb0bdd0, roughness: 0.95 });
  // Road markings canvas
  const rmC = document.createElement("canvas");
  rmC.width = 128; rmC.height = 512;
  const rmc = rmC.getContext("2d");
  rmc.fillStyle = "#aab5c8"; rmc.fillRect(0, 0, 128, 512);
  rmc.strokeStyle = "#e2e8f0"; rmc.lineWidth = 5; rmc.setLineDash([38, 28]);
  rmc.beginPath(); rmc.moveTo(64, 0); rmc.lineTo(64, 512); rmc.stroke();
  const rmTex = new THREE.CanvasTexture(rmC);
  rmTex.wrapS = rmTex.wrapT = THREE.RepeatWrapping; rmTex.repeat.set(1, 4);
  const roadLineMat = new THREE.MeshStandardMaterial({ map: rmTex, roughness: 0.95 });

  // Main spine road (N-S)
  const spineRoad = new THREE.Mesh(new THREE.BoxGeometry(1.8, 0.04, 38), roadLineMat);
  spineRoad.position.set(-0.2, 0.02, 0); spineRoad.receiveShadow = true; scene.add(spineRoad);

  // Cross roads (E-W)
  for (const cz of [-8.5, -2.5, 5.5, 11.0]) {
    const cr = new THREE.Mesh(new THREE.BoxGeometry(30, 0.04, 1.6), roadMat);
    cr.position.set(-0.5, 0.02, cz); cr.receiveShadow = true; scene.add(cr);
  }

  // Zebra crossing
  const zebMat = new THREE.MeshStandardMaterial({ color: 0xe0e7f0, roughness: 0.85 });
  for (let zi = 0; zi < 5; zi++) {
    const zs = new THREE.Mesh(new THREE.BoxGeometry(0.22, 0.05, 1.55), zebMat);
    zs.position.set(-1.4 + zi * 0.44, 0.025, -2.5); scene.add(zs);
  }

  // Sidewalks in front of every building
  const swMat = new THREE.MeshStandardMaterial({ color: 0xcdd5e0, roughness: 0.9 });
  function addSidewalk(x, z, w, d) {
    const sw = new THREE.Mesh(new THREE.BoxGeometry(w, 0.07, d), swMat);
    sw.position.set(x, 0.035, z); sw.receiveShadow = true; scene.add(sw);
  }
  for (const z of ZONE_LAYOUT) {
    addSidewalk(z.x, z.z + z.d / 2 + 0.4, z.w + 0.6, 0.5);
  }

  // ── Environment props ──────────────────────────────────────────────────
  // Lamp posts along spine road
  for (let lz = -14; lz <= 14; lz += 2.5) {
    scene.add(makeLamp(-1.4, lz));
    scene.add(makeLamp( 1.0, lz));
  }
  // Extra lamps at intersections
  [[-7, -8.5], [-7, 5.5], [6, -8.5], [6, 5.5], [-12, -2], [9, -2], [-12, 8], [9, 8]].forEach(
    ([x,z]) => scene.add(makeLamp(x, z)));

  // Parked cars (scattered wide)
  scene.add(makeCar(-12.5, -4.0, 0));    scene.add(makeCar(-12.5, -5.5, 0));
  scene.add(makeCar(-12.5,  7.0, 0));    scene.add(makeCar(-12.5,  8.5, 0));
  scene.add(makeCar(  9.0, -8.0, Math.PI/2)); scene.add(makeCar( 9.0, -7.0, Math.PI/2));
  scene.add(makeCar(  9.0,  4.0, Math.PI/2)); scene.add(makeCar( 9.0,  5.0, Math.PI/2));
  scene.add(makeCar( -1.0,-14.0, Math.PI));   scene.add(makeCar( 1.5,-14.0, Math.PI));
  scene.add(makeCar( -1.0, 13.5, 0));         scene.add(makeCar( 1.5, 13.5, 0));
  scene.add(makeCar(  0.2,  7.0, Math.PI*0.5));
  scene.add(makeCar( -0.6,-11.0, 0));
  scene.add(makeCar(  4.0, -3.0, 0.8));
  scene.add(makeCar( -6.0,  1.0, -0.5));

  // Bikes near buildings
  for (const z of ZONE_LAYOUT.slice(0, 5)) {
    scene.add(makeBike(z.x + z.w * 0.6, z.z - 0.3, 0.2 * (Math.random()-0.5)));
  }

  // Benches (near sidewalks)
  for (const z of ZONE_LAYOUT) {
    scene.add(makeBench(z.x - z.w * 0.5, z.z + z.d/2 + 0.6, 0));
  }

  // Garden patches at corners and midpoints
  [[-14,-10], [10,-12], [-14, 10], [10, 10], [-6,-12], [3,-14], [-5, 13], [8, 12],
   [-7, 3], [8, -1], [-4, 7], [3, 8]].forEach(
    ([x,z]) => scene.add(makeGarden(x, z, 1.2 + Math.random()*0.6, 0.9 + Math.random()*0.3)));

  // Central fountain
  (function addFountain() {
    const fg = new THREE.Group();
    const basin = new THREE.Mesh(new THREE.CylinderGeometry(0.9, 0.85, 0.18, 24),
      new THREE.MeshStandardMaterial({ color: 0xcdd5e0, roughness: 0.7 }));
    fg.add(basin);
    const water = new THREE.Mesh(new THREE.CylinderGeometry(0.78, 0.78, 0.06, 24),
      new THREE.MeshStandardMaterial({ color: 0x7ec8e3, roughness: 0.1, transparent: true, opacity: 0.7 }));
    water.position.y = 0.12; fg.add(water);
    const pillar = new THREE.Mesh(new THREE.CylinderGeometry(0.065, 0.065, 0.55, 10),
      new THREE.MeshStandardMaterial({ color: 0xb0bdd0, roughness: 0.5 }));
    pillar.position.y = 0.36; fg.add(pillar);
    const spray = new THREE.Mesh(new THREE.SphereGeometry(0.18, 10, 10),
      new THREE.MeshStandardMaterial({ color: 0xaadff0, roughness: 0.05, transparent: true, opacity: 0.45 }));
    spray.position.y = 0.72; fg.add(spray);
    fg.position.set(-0.2, 0.09, -0.5); scene.add(fg);
  })();

  // Bus stop shelter
  (function addBusStop() {
    const bg = new THREE.Group();
    const roof = new THREE.Mesh(new THREE.BoxGeometry(1.2, 0.05, 0.6),
      new THREE.MeshStandardMaterial({ color: 0x64748b, roughness: 0.5, metalness: 0.3 }));
    roof.position.set(0, 1.4, 0); bg.add(roof);
    [[0.55, 0.7], [-0.55, 0.7]].forEach(([px, py]) => {
      const post = new THREE.Mesh(new THREE.CylinderGeometry(0.035, 0.035, py * 2, 6),
        new THREE.MeshStandardMaterial({ color: 0x64748b, roughness: 0.5 }));
      post.position.set(px, py, 0); bg.add(post);
    });
    const back = new THREE.Mesh(new THREE.BoxGeometry(1.1, 1.2, 0.04),
      new THREE.MeshStandardMaterial({ color: 0x93c5fd, roughness: 0.1, transparent: true, opacity: 0.35 }));
    back.position.set(0, 0.8, -0.28); bg.add(back);
    bg.position.set(2.0, 0, 7.5); scene.add(bg);
  })();

  // Trees — spread across the wider campus
  const treePts = [
    [-13, -5, 1.1], [-13,  0, 1.0], [-13,  6, 1.2], [-13, 11, 1.0],
    [ 11, -5, 1.0], [ 11,  1, 0.9], [ 11,  7, 1.1], [ 11, 12, 0.9],
    [-7, -13, 0.9], [-2,-14, 1.0], [ 4, -14, 0.85],[ 8, -13, 0.9],
    [-8,  13, 1.0], [-2, 14, 1.1], [ 4,  14, 0.9], [ 9,  13, 0.85],
    [-6,  -1, 0.8], [ 2,   6, 0.9], [-8,  4, 1.0], [ 4,  -2, 0.8],
    [ 8,   1, 0.9], [-3, -6, 0.9], [-5,  9, 0.85], [ 6,  9, 0.9],
    [-9, -10, 1.0], [ 8,-10, 0.9], [-9, 12, 1.0],  [ 9, 10, 0.85],
    [ 0,  -5, 0.8], [-7,  7, 0.9], [ 3, 12, 1.0],  [-1, -11, 0.9],
  ];
  for (const [tx, tz, ts] of treePts) scene.add(makeTree(tx, tz, ts));

  // ── Buildings ──────────────────────────────────────────────────────────
  const zones = {};
  const buildings = {};
  for (const z of ZONE_LAYOUT) {
    const b = makeBuilding(z);
    scene.add(b);
    zones[z.key] = z;
    buildings[z.key] = b;
  }

  // ── Avatars ────────────────────────────────────────────────────────────
  const avatars = [];
  for (let i = 0; i < 5; i++) {
    const av = makeAvatar(i);
    av.position.set(-10.0, 0.14, -3.0);
    av.userData.target.copy(av.position);
    scene.add(av);
    avatars.push(av);
  }

  let activeZone = null;

  // ── Orbit / zoom / pan controls (no dependency) ─────────────────────
  const target = new THREE.Vector3(-1, 0, 0.5);   // look-at point
  let spherical = new THREE.Spherical().setFromCartesianCoords(
    camera.position.x - target.x, camera.position.y - target.y, camera.position.z - target.z);

  const minDist = 6, maxDist = 55;
  let isDragging = false, isPanning = false, prevX = 0, prevY = 0;

  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    spherical.radius = Math.min(maxDist, Math.max(minDist, spherical.radius + e.deltaY * 0.02));
  }, { passive: false });

  canvas.addEventListener("pointerdown", (e) => {
    if (e.button === 0) { isDragging = true; }
    if (e.button === 2 || (e.button === 0 && e.shiftKey)) { isPanning = true; }
    prevX = e.clientX; prevY = e.clientY;
  });
  window.addEventListener("pointermove", (e) => {
    const dx = e.clientX - prevX, dy = e.clientY - prevY;
    prevX = e.clientX; prevY = e.clientY;
    if (isDragging && !isPanning) {
      spherical.theta -= dx * 0.005;
      spherical.phi = Math.max(0.15, Math.min(Math.PI * 0.48, spherical.phi - dy * 0.005));
    }
    if (isPanning) {
      const right = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 0);
      const up = new THREE.Vector3(0, 1, 0);
      const panSpeed = spherical.radius * 0.002;
      target.addScaledVector(right, -dx * panSpeed);
      target.addScaledVector(up, dy * panSpeed);
      target.y = Math.max(0, target.y);
    }
  });
  window.addEventListener("pointerup", () => { isDragging = false; isPanning = false; });
  canvas.addEventListener("contextmenu", (e) => e.preventDefault());

  function updateCamera() {
    const pos = new THREE.Vector3().setFromSpherical(spherical).add(target);
    camera.position.lerp(pos, 0.12);
    camera.lookAt(target);
  }

  // ── Click on a building to zoom in ──────────────────────────────────
  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  let clickStart = 0;

  canvas.addEventListener("pointerdown", () => { clickStart = performance.now(); });
  canvas.addEventListener("pointerup", (e) => {
    if (performance.now() - clickStart > 300) return; // ignore drags
    const rect = canvas.getBoundingClientRect();
    pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(pointer, camera);

    for (const [key, b] of Object.entries(buildings)) {
      const hits = raycaster.intersectObject(b, true);
      if (hits.length > 0) {
        const z = zones[key];
        target.set(z.x, 0.5, z.z);
        spherical.radius = 8;
        break;
      }
    }
  });

  // "Reset view" on double-click
  canvas.addEventListener("dblclick", () => {
    target.set(-1, 0, 0.5);
    spherical.radius = 34;
    spherical.theta = Math.atan2(22, 18);
    spherical.phi = Math.atan2(Math.sqrt(18*18 + 22*22), 20);
  });

  // ────────────────────────────────────────────────────────────────────

  function resize() {
    const p = canvas.parentElement;
    const w = Math.max(p?.clientWidth || window.innerWidth || 800, 320);
    const h = Math.max(p?.clientHeight || window.innerHeight || 600, 420);
    renderer.setSize(w, h, false);
    canvas.style.width = "100%"; canvas.style.height = "100%";
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }

  function slotPosition(zoneKey, slotIndex) {
    const z = zones[zoneKey];
    if (!z) return new THREE.Vector3(0, 0.14, 0);
    const cols = 3;
    const col = slotIndex % cols;
    const row = Math.floor(slotIndex / cols);
    const x = z.x - z.w * 0.3 + col * 0.42;
    const zPos = z.z + z.d / 2 + 0.35 + row * 0.45;
    return new THREE.Vector3(x, 0.14, zPos);
  }

  function setState(state) {
    const buckets = {};
    for (const z of ZONE_LAYOUT) buckets[z.key] = [];
    state.candidates.forEach((c, idx) => buckets[candidateZone(c, idx, state)].push(idx));

    for (const [key, indices] of Object.entries(buckets)) {
      indices.forEach((idx, slot) => {
        const av = avatars[idx]; if (!av) return;
        av.userData.target.copy(slotPosition(key, slot));
        av.userData.selected = idx === state.last_candidate_id;
      });
    }

    const nextActive = state.last_intervention_id >= 0
      ? interventionZone(state.last_intervention_id) : null;
    if (nextActive !== activeZone) {
      if (activeZone && buildings[activeZone]) {
        const b = buildings[activeZone];
        b.userData.glassMat.opacity = 0.18;
        b.userData.accentRim.material.emissiveIntensity = 0;
        b.scale.set(1, 1, 1);
      }
      activeZone = nextActive;
      if (activeZone && buildings[activeZone]) {
        const b = buildings[activeZone];
        b.userData.glassMat.opacity = 0.28;
        b.userData.accentRim.material.emissive = new THREE.Color(b.userData.color);
        b.userData.accentRim.material.emissiveIntensity = 0.55;
        b.scale.set(1.02, 1.03, 1.02);
      }
    }
  }

  function tick() {
    updateCamera();
    for (const av of avatars) {
      av.position.lerp(av.userData.target, 0.08);
      const sel = av.userData.selected;
      av.scale.setScalar(sel ? 1 + Math.sin(performance.now() * 0.006) * 0.04 : 1);
      if (av.userData.ring) av.userData.ring.material.opacity = sel ? 0.55 + Math.sin(performance.now() * 0.008) * 0.2 : 0;
      if (av.userData.backTag) av.userData.backTag.quaternion.copy(camera.quaternion);
    }
    for (const b of Object.values(buildings)) {
      if (b.userData.sign) b.userData.sign.quaternion.copy(camera.quaternion);
    }
    renderer.render(scene, camera);
    requestAnimationFrame(tick);
  }

  window.addEventListener("resize", resize);
  requestAnimationFrame(() => { resize(); tick(); });

  return { setState, zones: ZONE_LAYOUT, resize };
}
