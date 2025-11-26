/* 
  Wildfire Intelligence Console — WebGL App
  ------------------------------------------------------
  High-level overview:
  - Three.js scene with full-screen renderer + OrbitControls.
  - Procedural heightmap (simplex noise) -> terrain mesh + "satellite-like" texture.
  - Instanced trees for performance (thousands of trees).
  - Cellular automata fire model on a grid: 0=unburned, 1=burning, 2=burned.
  - Spread probability influenced by wind, slope, and vegetation (NDVI-like greenness).
  - Tabs: Free Play (click ignite), Start @ Point, Auto Sim.
  - 2D mini-map renders current fire state and risk predictions.
  - Target smooth 60fps rendering with fixed-step simulation (~10 Hz) for stability.

  Notes:
  - Kept dependencies minimal: Three.js + simplex-noise.
  - Everything runs client-side for portability and zero server CPU/GPU requirements.
  - Works on integrated GPUs as well; performance scales with grid size and tree count.
*/

import { createNoise2D } from "https://unpkg.com/simplex-noise@4.0.1/dist/esm/simplex-noise.min.js";

// ---------- CONFIG ---------- //
const GRID = 256;                 // simulation grid resolution (NxN)
const WORLD_SIZE = 1000;          // meters (scene scale for visuals)
const TREE_COUNT = 3500;          // number of instanced trees (tune for performance)
const SIM_HZ = 10;                // physics update rate (CA steps/sec)
const TERRAIN_OCTAVES = 4;        // terrain richness
const TERRAIN_SCALE = 0.0023;     // terrain noise frequency
const TREE_SEED = 1337;           // deterministic seeds for repeatability
const TERRAIN_SEED = 4242;

// ---------- DOM ---------- //
const canvas = document.getElementById('gl');
const minimap = document.getElementById('minimap');
const ctx2d = minimap.getContext('2d', { alpha: false });

// Controls
const btnToggle = document.getElementById('btn-toggle');
const btnReset = document.getElementById('btn-reset');
const btnPredict = document.getElementById('btn-predict');
const btnHotspot = document.getElementById('btn-hotspot');
const btnRegen = document.getElementById('btn-regenerate');
const windDirEl = document.getElementById('windDir');
const windSpeedEl = document.getElementById('windSpeed');
const vegDensityEl = document.getElementById('vegDensity');
const spxEl = document.getElementById('spx');
const spyEl = document.getElementById('spy');
const btnStartPoint = document.getElementById('btn-startpoint');
const btnArmClick = document.getElementById('btn-armclick');
const autoRateEl = document.getElementById('autoRate');
const slopeFactorEl = document.getElementById('slopeFactor');
const btnAuto = document.getElementById('btn-auto');
const statsEl = document.getElementById('stats');

const tabButtons = document.querySelectorAll('.tab-btn');
const tabs = document.querySelectorAll('.tab');

let armClickStart = false;
let autoMode = false;

// ---------- THREE.JS SCENE ---------- //
let renderer, scene, camera, controls;
let terrainMesh, treeMesh;
let raycaster = new THREE.Raycaster();
let mouse = new THREE.Vector2(0, 0);

// Terrain data arrays
let heightmap, greenness, slopeMap;

// Fire CA arrays (typed for perf)
let fire, nextFire;  // 0 unburned, 1 burning, 2 burned

// Timing control
let running = true;
let accum = 0;
let lastTime = performance.now();

// Random helpers (seeded)
function mulberry32(seed) {
  return function() {
    seed |= 0; seed = seed + 0x6D2B79F5 | 0;
    let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  };
}
const rngTerrain = mulberry32(TERRAIN_SEED);
const rngTrees = mulberry32(TREE_SEED);

// Create noises per-octave
const noise2D = createNoise2D(() => rngTerrain());

// Init
init();
resetWorld();
animate();

// ---------- INIT FUNCTIONS ---------- //
function init(){
  renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(canvas.clientWidth, canvas.clientHeight, false);
  renderer.setClearColor(0x000000);

  scene = new THREE.Scene();
  scene.background = new THREE.Color(0x000000);

  camera = new THREE.PerspectiveCamera(55, 1, 0.1, 5000);
  camera.position.set(-800, 800, 800);

  controls = new THREE.OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.target.set(0, 0, 0);

  // Lights
  const hemi = new THREE.HemisphereLight(0xffffff, 0x202020, 0.7);
  scene.add(hemi);

  const dir = new THREE.DirectionalLight(0xffffff, 0.9);
  dir.position.set(400, 700, 300);
  scene.add(dir);

  // Terrain mesh placeholder
  const geom = new THREE.PlaneGeometry(WORLD_SIZE, WORLD_SIZE, GRID-1, GRID-1);
  geom.rotateX(-Math.PI / 2);
  const mat = new THREE.MeshStandardMaterial({ color: 0x335544, wireframe: false });
  terrainMesh = new THREE.Mesh(geom, mat);
  terrainMesh.receiveShadow = false;
  scene.add(terrainMesh);

  // Trees (instanced)
  treeMesh = buildInstancedTrees(TREE_COUNT);
  scene.add(treeMesh);

  // Events
  window.addEventListener('resize', onResize);
  renderer.domElement.addEventListener('pointerdown', onPointerDown);

  // Tabs
  tabButtons.forEach(btn => btn.addEventListener('click', () => {
    tabButtons.forEach(b => b.classList.remove('active'));
    tabs.forEach(t => t.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById(btn.dataset.tab).classList.add('active');
  }));

  // Buttons
  btnToggle.addEventListener('click', () => running = !running);
  btnReset.addEventListener('click', () => resetFire());
  btnPredict.addEventListener('click', () => drawRiskToMinimap());
  btnHotspot.addEventListener('click', () => addRandomHotspot());
  btnRegen.addEventListener('click', () => resetWorld());

  btnStartPoint.addEventListener('click', () => {
    const x = clamp01(parseFloat(spxEl.value));
    const y = clamp01(parseFloat(spyEl.value));
    igniteAtNormalized(x, y);
  });
  btnArmClick.addEventListener('click', () => { armClickStart = true; });

  btnAuto.addEventListener('click', () => { autoMode = !autoMode; });

  // Initial layout sizing
  onResize();
}

function buildInstancedTrees(count){
  // Simple low-poly tree: cylinder trunk + cone canopy
  const trunkGeom = new THREE.CylinderGeometry(0.7, 0.9, 10, 6);
  const canopyGeom = new THREE.ConeGeometry(5, 16, 8);

  trunkGeom.translate(0, 5, 0);
  canopyGeom.translate(0, 18, 0);

  const trunkMat = new THREE.MeshStandardMaterial({ color: 0x3d2b1f, roughness: 0.9, metalness: 0.0 });
  const leafMat = new THREE.MeshStandardMaterial({ color: 0x1d4d2b, roughness: 1.0, metalness: 0.0 });

  const group = new THREE.Group();
  group.userData.isTreeGroup = true;

  const trunkInst = new THREE.InstancedMesh(trunkGeom, trunkMat, count);
  const leafInst  = new THREE.InstancedMesh(canopyGeom, leafMat, count);

  trunkInst.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  leafInst.instanceMatrix.setUsage(THREE.DynamicDrawUsage);

  group.add(trunkInst);
  group.add(leafInst);
  return group;
}

// ---------- WORLD GEN ---------- //
function resetWorld(){
  // Generate heightmap & greenness (NDVI-ish) & slope
  heightmap = new Float32Array(GRID * GRID);
  greenness = new Float32Array(GRID * GRID);
  slopeMap  = new Float32Array(GRID * GRID);

  proceduralTerrain(heightmap, greenness);
  computeSlope(heightmap, slopeMap);

  // Update terrain mesh geometry vertices
  updateTerrainGeometry();

  // Place trees in plausible spots (not too steep, moderate altitude)
  scatterTrees();

  // Reset fire grid
  resetFire();

  // Draw initial risk onto minimap (looks like a satellite/NDVI layer)
  drawBaseToMinimap();
}

function proceduralTerrain(hm, green){
  // Multi-octave simplex noise for elevation; “greenness” tied to lower slopes + mid elevations
  for(let y=0; y<GRID; y++){
    for(let x=0; x<GRID; x++){
      let nx = x * TERRAIN_SCALE;
      let ny = y * TERRAIN_SCALE;

      // Fractal noise for height
      let e = 0;
      let amp = 1, freq = 1;
      for(let o=0; o<TERRAIN_OCTAVES; o++){
        e += noise2D(nx*freq, ny*freq) * amp;
        amp *= 0.5;
        freq *= 2.0;
      }
      e = (e * 0.5 + 0.5);      // normalize ~[0,1]
      e = Math.pow(e, 1.35);    // bias to create valleys & peaks
      hm[y*GRID + x] = e;

      // Greenness (NDVI-ish synthetic): lush in mid-elevations
      let g = Math.exp(-Math.pow((e - 0.45)*3.0, 2.0));  // bell around 0.45
      green[y*GRID + x] = g;
    }
  }
}

function computeSlope(hm, slope){
  // Central difference slope magnitude
  const s = GRID;
  for(let y=0; y<GRID; y++){
    for(let x=0; x<GRID; x++){
      const xm = Math.max(0, x-1), xp = Math.min(GRID-1, x+1);
      const ym = Math.max(0, y-1), yp = Math.min(GRID-1, y+1);
      const dzdx = (hm[y*s + xp] - hm[y*s + xm]) * 0.5;
      const dzdy = (hm[yp*s + x] - hm[ym*s + x]) * 0.5;
      slope[y*s + x] = Math.sqrt(dzdx*dzdx + dzdy*dzdy);
    }
  }
}

function updateTerrainGeometry(){
  const geom = terrainMesh.geometry;
  const pos = geom.attributes.position;
  const s = GRID;

  // Elevation to meters
  for(let y=0; y<GRID; y++){
    for(let x=0; x<GRID; x++){
      const i = y*s + x;
      const vi = (y*s + x) * 3;
      const h = heightmap[i];
      pos.array[vi+1] = h * 180;  // scale height
    }
  }
  pos.needsUpdate = true;
  geom.computeVertexNormals();

  // Apply a generated “satellite-like” texture
  terrainMesh.material.map = generateSatelliteTexture();
  terrainMesh.material.map.needsUpdate = true;
  terrainMesh.material.roughness = 0.95;
  terrainMesh.material.metalness = 0.0;
}

function generateSatelliteTexture(){
  // Paint a canvas using greenness + height to look like a Google-Earth-ish composite
  const c = document.createElement('canvas');
  c.width = GRID; c.height = GRID;
  const g = c.getContext('2d');
  const img = g.createImageData(GRID, GRID);
  for(let y=0; y<GRID; y++){
    for(let x=0; x<GRID; x++){
      const i = y*GRID + x;
      const ndvi = greenness[i];     // 0..1
      const h = heightmap[i];

      // Terrain palette: blend soil/grass/rock/snow
      const soil = [115, 93, 72];
      const grass= [60, 100, 60];
      const rock = [120, 120, 120];
      const snow = [235, 240, 245];

      // Base: mix soil & grass by NDVI
      let r = lerp(soil[0], grass[0], ndvi);
      let gch= lerp(soil[1], grass[1], ndvi);
      let b = lerp(soil[2], grass[2], ndvi);

      // Elevation tint: rock above ~0.68, snow above ~0.85
      if(h > 0.85){
        [r, gch, b] = mixColor([r,gch,b], snow, (h-0.85)/0.15);
      } else if(h > 0.68){
        [r, gch, b] = mixColor([r,gch,b], rock, (h-0.68)/0.17);
      }

      const bi = i*4;
      img.data[bi+0] = r;
      img.data[bi+1] = gch;
      img.data[bi+2] = b;
      img.data[bi+3] = 255;
    }
  }
  g.putImageData(img, 0, 0);

  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearMipMapLinearFilter;
  return tex;
}

function scatterTrees(){
  const group = treeMesh;
  const trunk = group.children[0];
  const leaves= group.children[1];
  const dummy = new THREE.Object3D();

  const half = WORLD_SIZE*0.5;
  let placed = 0; let iter = 0;
  while(placed < trunk.count && iter < trunk.count*5){
    iter++;
    const u = rngTrees()*2-1;
    const v = rngTrees()*2-1;
    const x = u * half;
    const z = v * half;

    // Convert world x/z to grid
    const gx = Math.floor(( (x+half)/WORLD_SIZE ) * (GRID-1));
    const gy = Math.floor(( (z+half)/WORLD_SIZE ) * (GRID-1));
    const i = gy*GRID + gx;

    // Accept if slope is moderate and greenness high enough (i.e., vegetated flats)
    if(slopeMap[i] < 0.25 && greenness[i] > 0.35){
      const y = heightmap[i] * 180;

      // Random size variations
      const s = 0.7 + rngTrees()*0.7;
      dummy.position.set(x, y, z);
      dummy.rotation.y = rngTrees()*Math.PI*2;
      dummy.scale.setScalar(s);
      dummy.updateMatrix();

      trunk.setMatrixAt(placed, dummy.matrix);
      leaves.setMatrixAt(placed, dummy.matrix);
      placed++;
    }
  }
  trunk.instanceMatrix.needsUpdate = true;
  leaves.instanceMatrix.needsUpdate = true;
}

// ---------- FIRE SIM ---------- //
function resetFire(){
  fire = new Uint8Array(GRID * GRID);
  nextFire = new Uint8Array(GRID * GRID);
  drawBaseToMinimap();
}

function igniteAtNormalized(nx, ny){
  const x = Math.floor(nx * (GRID-1));
  const y = Math.floor(ny * (GRID-1));
  igniteCell(x, y);
}

function igniteCell(x, y){
  if(x<0||y<0||x>=GRID||y>=GRID) return;
  const i = y*GRID + x;
  if(fire[i] === 0) fire[i] = 1;
}

function addRandomHotspot(){
  for(let tries=0; tries<20; tries++){
    const x = (Math.random()*GRID)|0;
    const y = (Math.random()*GRID)|0;
    const i = y*GRID + x;
    // Prefer greener spots (more fuel)
    if(greenness[i] > 0.35 && fire[i] === 0){
      fire[i] = 1;
      break;
    }
  }
}

function simStep(dt){
  // Fixed-time CA update (independent of render dt)
  const windDir = deg2rad(parseFloat(windDirEl.value));
  const windSpeed = parseFloat(windSpeedEl.value) / 100; // 0..1
  const vegFactor = parseFloat(vegDensityEl.value) / 100;
  const slopeFactor = parseFloat(slopeFactorEl.value) / 100;

  for(let y=0; y<GRID; y++){
    for(let x=0; x<GRID; x++){
      const i = y*GRID + x;
      const state = fire[i];
      if(state === 0){
        // unburned -> ignition probability from neighbors
        let pIgnite = 0;

        // 8-neighborhood
        for(let dy=-1; dy<=1; dy++){
          for(let dx=-1; dx<=1; dx++){
            if(dx===0 && dy===0) continue;
            const nx = x+dx, ny = y+dy;
            if(nx<0||ny<0||nx>=GRID||ny>=GRID) continue;
            const ni = ny*GRID + nx;
            if(fire[ni] === 1){
              // Spread contribution
              const base = 0.04; // raw flammability
              const g = greenness[i];  // more fuel -> higher p
              const s = slopeMap[i];   // steeper -> more spread (configurable)
              const windBoost = windInfluence(dx, dy, windDir) * windSpeed;
              const slopeBoost = s * slopeFactor;
              const local = base * (0.3 + 0.7*vegFactor*g) * (1.0 + windBoost + slopeBoost);
              pIgnite += local;
            }
          }
        }
        // Clamp and roll
        pIgnite = Math.min(pIgnite, 0.8);
        if(Math.random() < pIgnite) nextFire[i] = 1; else nextFire[i] = 0;
      } else if(state === 1){
        // burning -> becomes burned
        nextFire[i] = 2;
      } else {
        // burned remains burned
        nextFire[i] = 2;
      }
    }
  }

  // swap
  const tmp = fire; fire = nextFire; nextFire = tmp;

  // Auto mode random hotspots
  if(autoMode){
    const rate = parseFloat(autoRateEl.value); // per minute
    const perStep = rate / 60 / SIM_HZ; // expected hotspots this step
    // Poisson-ish: spawn with probability perStep; may spawn multiple if large
    if(Math.random() < perStep) addRandomHotspot();
  }
}

// ---------- RENDER LOOP ---------- //
function animate(){
  requestAnimationFrame(animate);
  const now = performance.now();
  const dt = (now - lastTime) / 1000;
  lastTime = now;

  // step physics at fixed rate
  if(running){
    accum += dt;
    const step = 1.0 / SIM_HZ;
    while(accum >= step){
      simStep(step);
      accum -= step;
    }
  }

  // Update controls and render
  controls.update();
  renderer.setSize(canvas.clientWidth, canvas.clientHeight, false);
  renderer.render(scene, camera);

  // Draw minimap fire overlay
  drawFireToMinimap();

  // Stats panel
  statsEl.textContent =
    `FPS: ~${Math.round(1000/Math.max(1, (now - lastTime)))} | ` +
    `Running: ${running ? "Yes" : "No"} | ` +
    `Auto: ${autoMode ? "On" : "Off"} | ` +
    `Wind: ${windDirEl.value}°, ${windSpeedEl.value}% | ` +
    `Trees: ${TREE_COUNT}`;
}

// ---------- INPUT ---------- //
function onResize(){
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h, false);
}

function onPointerDown(e){
  // Tab: FreePlay click ignites; “Arm Click-Start” in StartPoint also ignites once and disarms
  const rect = renderer.domElement.getBoundingClientRect();
  const x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
  const y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
  mouse.set(x, y);

  raycaster.setFromCamera(mouse, camera);
  const hits = raycaster.intersectObject(terrainMesh, false);
  if(hits.length){
    const p = hits[0].point; // world coords on terrain
    const nx = (p.x + WORLD_SIZE/2) / WORLD_SIZE;
    const ny = (p.z + WORLD_SIZE/2) / WORLD_SIZE;
    igniteAtNormalized(nx, ny);
    if(armClickStart) armClickStart = false;
  }
}

// ---------- MINIMAP ---------- //
function drawBaseToMinimap(){
  // Base layer: satellite-like (from terrain/greenness), drawn once
  minimap.width = 240; minimap.height = 240;
  const s = minimap.width;
  const img = ctx2d.createImageData(s, s);
  for(let y=0; y<s; y++){
    for(let x=0; x<s; x++){
      const gx = Math.floor(x / s * (GRID-1));
      const gy = Math.floor(y / s * (GRID-1));
      const i = gy*GRID + gx;

      const ndvi = greenness[i];
      const h = heightmap[i];
      const soil = [35, 31, 28];
      const grass= [36, 68, 36];
      const rock = [70, 70, 70];
      const snow = [220, 224, 230];

      let r = lerp(soil[0], grass[0], ndvi);
      let g = lerp(soil[1], grass[1], ndvi);
      let b = lerp(soil[2], grass[2], ndvi);

      if(h > 0.85){
        [r,g,b] = mixColor([r,g,b], snow, (h-0.85)/0.15);
      } else if(h > 0.68){
        [r,g,b] = mixColor([r,g,b], rock, (h-0.68)/0.17);
      }

      const bi = (y*s + x)*4;
      img.data[bi+0] = r; img.data[bi+1] = g; img.data[bi+2] = b; img.data[bi+3] = 255;
    }
  }
  ctx2d.putImageData(img, 0, 0);
}

function drawRiskToMinimap(){
  // Draw NDVI-style risk overlay (semi-transparent reds)
  const s = minimap.width;
  ctx2d.globalAlpha = 0.7;
  const img = ctx2d.getImageData(0,0,s,s);
  for(let y=0; y<s; y++){
    for(let x=0; x<s; x++){
      const gx = Math.floor(x / s * (GRID-1));
      const gy = Math.floor(y / s * (GRID-1));
      const i = gy*GRID + gx;

      // Risk proxy: greenness (fuel) + slope (spread) boosted by wind speed
      const risk = clamp01(0.6*greenness[i] + 0.4*slopeMap[i]) * (0.5 + 0.5*(parseFloat(windSpeedEl.value)/100));
      if(risk > 0.35){
        const bi = (y*s + x)*4;
        // Blend-ish: push towards red
        img.data[bi+0] = 180 + Math.min(75, Math.floor(risk*200));
        img.data[bi+1] = Math.max(0, img.data[bi+1] - Math.floor(risk*140));
        img.data[bi+2] = Math.max(0, img.data[bi+2] - Math.floor(risk*140));
      }
    }
  }
  ctx2d.putImageData(img, 0, 0);
  ctx2d.globalAlpha = 1.0;
}

function drawFireToMinimap(){
  // Overlay burning (yellow/orange) and burned (dark) cells
  const s = minimap.width;
  const img = ctx2d.getImageData(0,0,s,s);

  for(let y=0; y<s; y++){
    for(let x=0; x<s; x++){
      const gx = Math.floor(x / s * (GRID-1));
      const gy = Math.floor(y / s * (GRID-1));
      const i = gy*GRID + gx;

      const bi = (y*s + x)*4;
      if(fire[i] === 1){
        // Burning -> bright
        img.data[bi+0] = 255;
        img.data[bi+1] = 200;
        img.data[bi+2] = 50;
        img.data[bi+3] = 255;
      } else if(fire[i] === 2){
        // Burned -> darken
        img.data[bi+0] = (img.data[bi+0]*0.4)|0;
        img.data[bi+1] = (img.data[bi+1]*0.4)|0;
        img.data[bi+2] = (img.data[bi+2]*0.4)|0;
        img.data[bi+3] = 255;
      }
    }
  }
  ctx2d.putImageData(img, 0, 0);
}

// ---------- UTIL ---------- //
function deg2rad(d){ return d*Math.PI/180; }
function clamp01(x){ return Math.max(0, Math.min(1, x)); }
function lerp(a,b,t){ return a + (b-a)*t; }
function mixColor(a, b, t){ return [ Math.round(lerp(a[0], b[0], t)), Math.round(lerp(a[1], b[1], t)), Math.round(lerp(a[2], b[2], t)) ]; }

function windInfluence(dx, dy, windDir){
  // Returns [-1, +1]: alignment of neighbor vector with wind direction
  const ang = Math.atan2(dy, dx);          // neighbor direction
  let d = Math.cos(ang - windDir);         // alignment
  return Math.max(0, d);                    // favor downwind only
}

// Done!
