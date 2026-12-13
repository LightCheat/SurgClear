import * as T from 'three';
import { RoomEnvironment } from '/room.js';
import { anatomy } from './anatomy.js';
import { GLTFLoader } from '/loaders/GLTFLoader.js';

export function createViewer() {
  const $ = (id) => document.getElementById(id),
    holder = $('scene');
  const scene = new T.Scene(),
    cam = new T.PerspectiveCamera(32, 1, 0.05, 150);
  const renderer = new T.WebGLRenderer({ alpha: true, antialias: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.toneMapping = T.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.01;
  const gen = new T.PMREMGenerator(renderer);
  const room = new RoomEnvironment();
  scene.environment = gen.fromScene(room, 0.036).texture;
  scene.environmentIntensity = 0.77;
  room.dispose();
  gen.dispose();
  function light(x, y, z, c, p) {
    const l = new T.DirectionalLight(c, p);
    l.position.set(x, y, z);
    scene.add(l);
  }
  light(-4, 7, 3, 0xfff4e5, 2.15);
  light(4, 3, -4, 0xe9eeff, 2.75);
  light(2, 1, 4, 0xe2ecff, 0.8);
  const sample = anatomy();
  let model = sample;
  scene.add(model);
  const lines = document.createElement('canvas');
  lines.width = lines.height = 2048;
  const pen = lines.getContext('2d');
  for (let i = 0; i < 2048; i += 64) {
    pen.fillStyle = i === 1024 ? '#ffffff50' : '#ffffff32';
    pen.fillRect(i, 0, 1, 2048);
    pen.fillRect(0, i, 2048, 1);
  }
  const mask = pen.createRadialGradient(1024, 1024, 180, 1024, 1024, 900);
  mask.addColorStop(0, 'black');
  mask.addColorStop(1, 'transparent');
  pen.globalCompositeOperation = 'destination-in';
  pen.fillStyle = mask;
  pen.fillRect(0, 0, 2048, 2048);
  const pattern = new T.CanvasTexture(lines);
  pattern.anisotropy = 8;
  const grid = new T.Mesh(
    new T.PlaneGeometry(21, 21),
    new T.MeshBasicMaterial({ map: pattern, transparent: true, depthWrite: false, toneMapped: false }),
  );
  grid.rotation.x = -Math.PI / 2;
  grid.position.y = -2.4;
  grid.renderOrder = -2;
  scene.add(grid);
  const c = document.createElement('canvas');
  c.width = c.height = 512;
  const ctx = c.getContext('2d'),
    g = ctx.createRadialGradient(256, 256, 1, 256, 256, 256);
  g.addColorStop(0, '#000f');
  g.addColorStop(0.48, '#000a');
  g.addColorStop(1, '#0000');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 512, 512);
  const shadow = new T.Mesh(
    new T.PlaneGeometry(7.9, 5),
    new T.MeshBasicMaterial({ transparent: true, map: new T.CanvasTexture(c), depthWrite: false }),
  );
  shadow.rotation.x = -Math.PI / 2;
  shadow.position.set(0.14, -2.38, -0.11);
  scene.add(shadow);
  const canvas = renderer.domElement;
  let yaw, pitch, zoom;
  function reset() {
    yaw = model === sample ? 0.1 : 0.22;
    pitch = model === sample ? 0.11 : 0.16;
    zoom = 1;
  }
  reset();
  function draw() {
    if (!holder.clientWidth) return;
    const dist = Math.max(11.95, 11.6 / cam.aspect) / zoom;
    cam.position
      .set(Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), Math.cos(yaw) * Math.cos(pitch))
      .multiplyScalar(dist);
    cam.lookAt(0, -0.15, 0);
    renderer.render(scene, cam);
    if (model === sample && $('tag').classList.contains('active')) {
      const w = holder.clientWidth,
        h = holder.clientHeight;
      const labels = [
        ['肾实质', -1.4, 0.78, 0.72, -1, -1, '#ecaaa1'],
        ['肾动脉', 1.51, 0.88, 0.5, 1, -1, '#ff857d'],
        ['肾静脉', 1.61, 0.2, 0.83, 1, 1, '#79bef9'],
        ['输尿管', 0.87, -1.39, 0.2, 1, 1, '#f2cf97'],
      ];
      $('labels').innerHTML = labels
        .map(([name, x, y, z, side, up, color]) => {
          const v = new T.Vector3(x, y, z).project(cam);
          const a = ((1 + v.x) * w) / 2,
            b = ((1 - v.y) * h) / 2;
          const end = side > 0 ? w * 0.91 : w * 0.09,
            level = b + up * h * 0.064;
          const mid = a + side * Math.min(w * 0.06, Math.abs(end - a) * 0.5);
          return `<path d="M${a} ${b} L${mid} ${level} H${end}" stroke="${color}" stroke-opacity=".85" fill="none"/><circle cx="${a}" cy="${b}" r="4" stroke="#fff" fill="${color}"/><text x="${end}" y="${level - 10}" text-anchor="${side > 0 ? 'end' : 'start'}" fill="#ddedf5">${name}</text>`;
        })
        .join('');
    } else $('labels').replaceChildren();
    const axes = [
      ['X', '#f46668', 1, 0, 0],
      ['Y', '#94ce58', 0, 0, -1],
      ['Z', '#5c9bf6', 0, 1, 0],
    ];
    $('axis').innerHTML = axes
      .map(([label, color, x, y, z]) => {
        const v = new T.Vector3(x, y, z).applyQuaternion(cam.quaternion.clone().invert());
        const u = v.x * 33,
          w = -v.y * 33;
        return `<path d="M0 0 L${u} ${w}" stroke="${color}" stroke-width="2"/><circle cx="${u}" cy="${w}" r="9" fill="${color}"/><text x="${u}" y="${w + 4}" text-anchor="middle" font-size="11" font-weight="700" fill="#151619">${label}</text>`;
      })
      .join('');
  }
  function resize() {
    const w = holder.clientWidth,
      h = holder.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    cam.aspect = w / h;
    cam.updateProjectionMatrix();
    draw();
  }
  function scale(factor) {
    zoom = T.MathUtils.clamp(zoom * factor, 0.52, 1.83);
    draw();
  }
  let last;
  canvas.onpointerdown = (e) => {
    canvas.setPointerCapture(e.pointerId);
    last = e;
  };
  canvas.onpointermove = (e) => {
    if (!last || !canvas.hasPointerCapture(e.pointerId)) return;
    yaw -= (e.clientX - last.clientX) * 0.008;
    pitch = T.MathUtils.clamp(pitch + (e.clientY - last.clientY) * 0.008, -1.38, 1.38);
    grid.visible = shadow.visible = pitch >= 0;
    $('tag').classList.remove('active');
    last = e;
    draw();
  };
  canvas.onwheel = (e) => {
    e.preventDefault();
    scale(Math.exp(-e.deltaY * 0.001));
  };
  $('in').onclick = () => scale(1.15);
  $('out').onclick = () => scale(1 / 1.15);
  $('reset').onclick = () => {
    reset();
    grid.visible = shadow.visible = true;
    draw();
  };
  function style(wire) {
    $('wire').classList.toggle('active', wire);
    $('solid').classList.toggle('active', !wire);
    model.traverse((o) => {
      if (!o.isMesh) return;
      o.userData.original ??= o.material;
      if (wire) {
        o.userData.wire ??= new T.MeshBasicMaterial({
          wireframe: true,
          color: 0x4fdcd1,
          transparent: true,
          opacity: 0.36,
        });
        o.material = o.userData.wire;
      } else o.material = o.userData.original;
    });
    draw();
  }
  $('wire').onclick = () => style(true);
  $('solid').onclick = () => style(false);
  resize();
  holder.replaceChildren(canvas);
  new ResizeObserver(resize).observe(holder);
  $('tag').onclick = () => {
    const on = $('tag').classList.toggle('active');
    if (on) reset();
    draw();
  };
  function replace(next) {
    if (model !== sample) {
      model.traverse((o) => {
        if (!o.isMesh) return;
        o.geometry.dispose();
        const m = o.userData.original || o.material;
        m.map?.dispose();
        m.dispose();
        o.userData.wire?.dispose();
      });
    }
    scene.remove(model);
    model = next;
    scene.add(next);
    renderer.toneMappingExposure = model === sample ? 1.01 : 0.71;
    $('tag').hidden = model !== sample;
    $('tag').classList.toggle('active', model === sample);
    grid.visible = shadow.visible = true;
    reset();
    style(false);
    resize();
  }
  async function load(url) {
    const obj = (await new GLTFLoader().loadAsync(url)).scene;
    let textured = false;
    obj.traverse((child) => {
      if (child.material?.map) textured = true;
    });
    if (!textured) throw Error('未加载纹理');
    const bounds = new T.Box3().setFromObject(obj);
    const size = bounds.getSize(new T.Vector3());
    const scale = 4.35 / Math.max(size.x, size.y, size.z);
    obj.scale.setScalar(scale);
    obj.position.copy(bounds.getCenter(new T.Vector3())).multiplyScalar(-scale);
    replace(obj);
  }
  return { resize, load, example: () => replace(sample) };
}
