import * as T from 'three';

// Synthetic teaching illustration. No patient scan or measurement is encoded here.
function surface() {
  const canvas = document.createElement('canvas');
  const w = (canvas.width = 1024),
    h = (canvas.height = 512);
  const ctx = canvas.getContext('2d');
  let seed = 1209;
  const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const field = new Float32Array(w * h);
  for (let n = 6; n <= 384; n *= 2) {
    const grid = Float32Array.from({ length: n * n * 2 }, () => random() - 0.5);
    const smooth = (t) => t * t * (3 - 2 * t);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const u = (x * n) / h,
          v = (y * n) / h,
          i = Math.floor(u),
          j = Math.floor(v);
        const f = smooth(u - i),
          g = smooth(v - j);
        const row = (k) =>
          grid[k % (2 * n * n)] * (1 - f) +
          grid[(k - (k % (2 * n)) + ((k + 1) % (2 * n))) % (2 * n * n)] * f;
        field[x + y * w] +=
          (row(j * 2 * n + i) * (1 - g) + row((j + 1) * 2 * n + i) * g) * (16 / Math.pow(n / 6, 0.18));
      }
  }
  const data = ctx.createImageData(w, h);
  for (let i = 0; i < w * h; i++) {
    const v = field[i] + (random() - 0.5) * 10;
    data.data.set([166 + v * 1.4, 55 + v, 55 + v * 0.85, 255], 4 * i);
  }
  ctx.putImageData(data, 0, 0);
  function branch(x, y, angle, len, width, level) {
    ctx.beginPath();
    ctx.moveTo(x, y);
    for (let step = 0; step < 9; step++) {
      angle += 0.5 * (random() - 0.5);
      x += (Math.cos(angle) * len) / 9;
      y += (Math.sin(angle) * len) / 9;
      ctx.lineTo(x, y);
    }
    ctx.lineWidth = width;
    ctx.stroke();
    if (level > 0)
      for (const delta of [-0.4, 0.45])
        branch(x, y, angle + delta, len * (0.55 + 0.29 * random()), width * 0.67, level - 1);
  }
  ctx.lineCap = 'round';
  for (let i = 0; i < 97; i++) {
    ctx.strokeStyle = i % 2 ? '#570a1f55' : '#fdb29840';
    branch(random() * w, random() * h, random() * 6.28, 12 + random() * 35, 1 + random(), 3);
  }
  const map = new T.CanvasTexture(canvas);
  map.colorSpace = T.SRGBColorSpace;
  map.wrapS = T.RepeatWrapping;
  return map;
}

export function anatomy() {
  const root = new T.Group();
  function mesh(geo, mat) {
    const obj = new T.Mesh(geo, mat);
    root.add(obj);
    return obj;
  }
  const tissue = new T.SphereGeometry(1, 144, 112);
  const pos = tissue.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i),
      y = pos.getY(i),
      z = pos.getZ(i);
    const vein = Math.exp(-((y - 0.055) ** 2 / 0.088)) * Math.pow(Math.max(0, x), 2);
    const bump =
      1 + 0.018 * Math.sin(y * 12 + x * 3) * Math.cos(z * 6) + 0.009 * Math.sin(9 * z + 3 * x - y * 16);
    pos.setXYZ(
      i,
      1.285 * x * bump + 0.43 * y * y - 0.58 * vein - 0.7,
      1.85 * y * bump + 0.14 + 0.135 * x,
      0.98 * z * bump * (1 - 0.42 * vein),
    );
  }
  tissue.computeVertexNormals();
  const map = surface();
  mesh(
    tissue,
    new T.MeshPhysicalMaterial({
      map,
      bumpMap: map,
      bumpScale: 0.065,
      roughness: 0.48,
      clearcoat: 0.22,
      clearcoatRoughness: 0.36,
    }),
  );
  const mat = (color) =>
    new T.MeshPhysicalMaterial({ color, roughness: 0.46, clearcoat: 0.14, clearcoatRoughness: 0.4 });
  const artery = mat(0xd73b36),
    vein = mat(0x3b81c2),
    pelvis = mat(0xffcf98);
  // Variable-radius tubes with a small visible wall and recessed lumen.
  function tube(points, radii, material, cut = false) {
    const path = new T.CatmullRomCurve3(points.map((v) => new T.Vector3(...v)));
    const steps = 52,
      sides = 24,
      basis = path.computeFrenetFrames(steps, false);
    const vertices = [],
      indices = [];
    for (let i = 0; i <= steps; i++) {
      const t = i / steps,
        c = path.getPointAt(t);
      const v = t * (radii.length - 1),
        a = Math.min(Math.floor(v), radii.length - 2);
      const r = T.MathUtils.lerp(radii[a], radii[a + 1], v - a) * (1 + 0.02 * Math.sin(t * 17));
      for (let j = 0; j < sides; j++) {
        const u = (j * Math.PI * 2) / sides;
        vertices.push(
          ...c
            .clone()
            .addScaledVector(basis.normals[i], r * Math.cos(u))
            .addScaledVector(basis.binormals[i], r * Math.sin(u))
            .toArray(),
        );
        if (i) {
          const k = (i - 1) * sides + j,
            l = (i - 1) * sides + ((j + 1) % sides);
          indices.push(k, l, l + sides, k, l + sides, k + sides);
        }
      }
    }
    const geo = new T.BufferGeometry();
    geo.setAttribute('position', new T.Float32BufferAttribute(vertices, 3));
    geo.setIndex(indices);
    geo.computeVertexNormals();
    mesh(geo, material);
    if (cut) {
      const radius = radii.at(-1) * 0.981;
      const normal = path.getTangentAt(1),
        end = path.getPointAt(1);
      const inside = material.color.clone().multiplyScalar(0.13);
      for (const [geo, paint] of [
        [new T.RingGeometry(radius * 0.74, radius, 36), material],
        [new T.CircleGeometry(radius * 0.75, 36), new T.MeshBasicMaterial({ color: inside })],
      ]) {
        const cap = mesh(geo, paint);
        cap.position.copy(end);
        cap.lookAt(end.clone().add(normal));
      }
    }
  }
  tube(
    [
      [-0.45, 0.33, -0.15],
      [0.29, 0.12, -0.13],
      [0.61, -0.38, -0.03],
      [0.74, -0.95, 0.1],
      [0.95, -1.55, 0.1],
      [1.06, -2.09, 0.38],
    ],
    [0.34, 0.29, 0.155, 0.106, 0.102, 0.1],
    pelvis,
    true,
  );
  tube(
    [
      [-0.18, -0.65, -0.08],
      [0.27, -0.39, -0.02],
      [0.45, -0.21, -0.04],
    ],
    [0.105, 0.17, 0.195],
    pelvis,
  );
  tube(
    [
      [-0.37, 0.92, -0.02],
      [0.19, 0.57, 0.055],
      [0.44, 0.32, 0.18],
    ],
    [0.09, 0.145, 0.2],
    pelvis,
  );
  tube(
    [
      [-0.17, 0.62, 0.03],
      [0.31, 0.54, 0.22],
      [0.92, 0.68, 0.19],
      [1.49, 0.83, 0.38],
      [2.04, 0.89, 0.89],
    ],
    [0.092, 0.142, 0.158, 0.154, 0.155],
    artery,
    true,
  );
  tube(
    [
      [-0.15, 1.02, 0.21],
      [0.28, 0.83, 0.24],
      [0.58, 0.63, 0.2],
    ],
    [0.06, 0.088, 0.107],
    artery,
  );
  tube(
    [
      [-0.36, -0.52, 0.04],
      [0.27, -0.03, 0.24],
      [0.57, 0.44, 0.19],
      [0.91, 0.685, 0.19],
    ],
    [0.064, 0.085, 0.108, 0.12],
    artery,
  );
  tube(
    [
      [-0.25, 0.32, 0.25],
      [0.31, 0.267, 0.42],
      [0.99, 0.19, 0.51],
      [1.49, 0.22, 0.69],
      [1.951, 0.24, 1.1],
    ],
    [0.135, 0.198, 0.194, 0.198, 0.205],
    vein,
    true,
  );
  tube(
    [
      [-0.09, -0.62, 0.27],
      [0.34, -0.15, 0.37],
      [0.68, 0.217, 0.49],
    ],
    [0.072, 0.104, 0.15],
    vein,
  );
  tube(
    [
      [-0.18, 0.88, 0.4],
      [0.24, 0.48, 0.43],
      [0.51, 0.25, 0.46],
    ],
    [0.063, 0.091, 0.151],
    vein,
  );
  return root;
}
