import { createServer, get } from 'node:http';
import { once } from 'node:events';
import { readdir, readFile, stat, mkdir } from 'node:fs/promises';
import { createReadStream } from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { join, extname } from 'node:path';
import { openModel } from './desktop.js';
import { buildStage, buildModel, products, previewFrames } from './reconstruct.js';
import { createPlanner, PlanError } from '../agent/agent.mjs';
import { createAccount } from './auth.js';
import { Invalid, saveProject } from './projects.js';
import { compose, imports, sourceFile, uuid } from './archives.js';
import { types, extension } from './public/formats.js';

const base = fileURLToPath(new URL('.', import.meta.url));
const resources = new Map([
  ['/three.js', 'node_modules/three/build/three.module.js'],
  ['/three.core.js', 'node_modules/three/build/three.core.js'],
  ...['loaders/GLTFLoader.js', 'utils/BufferGeometryUtils.js', 'utils/SkeletonUtils.js'].map((name) => [
    '/' + name,
    'node_modules/three/examples/jsm/' + name,
  ]),
  ['/room.js', 'node_modules/three/examples/jsm/environments/RoomEnvironment.js'],
  ['/icons.js', 'node_modules/lucide/dist/umd/lucide.min.js'],
  ...[
    'index.html',
    'style.css',
    'app.js',
    'planner.js',
    'review.js',
    'library.js',
    'viewer.js',
    'anatomy.js',
    'formats.js',
    'chatgpt.svg',
    'logo.svg',
    'inter-latin.woff2',
    'sample.webp',
  ].map((s) => ['/' + s, 'public/' + s]),
]);
const mime = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript',
  '.css': 'text/css',
  '.svg': 'image/svg+xml',
  '.woff2': 'font/woff2',
  '.webp': 'image/webp',
};
function json(res, data, code = 200) {
  res.writeHead(code, { 'Content-Type': 'application/json; charset=utf-8' }).end(JSON.stringify(data));
}
async function media(req, res, path, type) {
  const { size } = await stat(path);
  const range = req.headers.range?.match(/^bytes=(\d+)-(\d*)$/);
  const start = range ? +range[1] : 0;
  const end = range?.[2] ? Math.min(+range[2], size - 1) : size - 1;
  if (start > end) return res.writeHead(416, { 'Content-Range': 'bytes */' + size }).end();
  if (range) res.setHeader('Content-Range', `bytes ${start}-${end}/${size}`);
  res.writeHead(range ? 206 : 200, {
    'Content-Type': type,
    'Content-Length': end - start + 1,
    'Accept-Ranges': 'bytes',
  });
  const stream = createReadStream(path, { start, end });
  res.on('close', () => stream.destroy());
  stream.on('error', () => res.destroy()).pipe(res);
}

export async function studio(data = join(base, '.local'), account = createAccount(join(data, 'auth'))) {
  const root = join(data, 'projects');
  const assets = data === join(base, '.local') ? join(base, '../assets') : join(data, 'assets');
  const staged = join(data, 'staged');
  const storage = { assets, staged, projects: root };
  const planner = createPlanner(account, undefined, (data, signal, reviewing) =>
    previewFrames(storage, data, signal, reviewing),
  );
  await mkdir(staged, { recursive: true, mode: 0o700 });
  await mkdir(assets, { recursive: true, mode: 0o700 });
  await mkdir(root, { recursive: true, mode: 0o700 });
  const server = createServer(async (req, res) => {
    res.setHeader('X-Content-Type-Options', 'nosniff');
    res.setHeader('Referrer-Policy', 'no-referrer');
    res.setHeader('Cross-Origin-Resource-Policy', 'same-origin');
    res.setHeader('Cache-Control', 'no-store');
    res.setHeader(
      'Content-Security-Policy',
      "default-src 'self'; script-src 'self' 'sha256-m/9kWKyoGAyqE52X31MckypkLd4wkgBIoDWdoPSZ2To='; connect-src 'self' blob:; img-src 'self' blob: data:; media-src 'self' blob:; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
    );
    try {
      const host = '127.0.0.1:' + server.address().port;
      const origin = 'http://' + host;
      const { method, headers } = req;
      const url = new URL(req.url, origin);
      const p = url.pathname;
      if (
        headers.host !== host ||
        url.origin !== origin ||
        (headers.origin && headers.origin !== origin) ||
        (method !== 'GET' && headers.origin !== origin) ||
        (p.startsWith('/api/') && headers['x-studio'] !== 'intake') ||
        (p.startsWith('/media/') && headers['sec-fetch-site'] !== 'same-origin')
      )
        return json(res, { error: '仅限本机工作台访问' }, 403);
      if (method === 'GET') {
        const progressId = p.slice('/api/progress/'.length);
        if (p.startsWith('/api/progress/') && uuid.test(progressId))
          return json(res, { stage: buildStage(progressId) });
        if (p === '/api/account') return json(res, await account.state());
        if (p === '/api/imports') return json(res, await imports(storage));
        const batch = p.match(/^\/media\/imports\/([^/]+\/[^/]+)\/(\d+)$/);
        if (batch) {
          const { file, path } = await sourceFile(storage, batch[1], Number(batch[2]));
          return await media(req, res, path, file.type);
        }
        if (p === '/api/projects') {
          const ids = (await readdir(root)).filter((id) => uuid.test(id));
          const all = await Promise.all(
            ids.map(async (id) => JSON.parse(await readFile(join(root, id, 'project.json'), 'utf8'))),
          );
          return json(
            res,
            all.sort((a, b) => b.created.localeCompare(a.created)),
          );
        }
        const [, section, id, file, extra] = p.split('/');
        if (
          section === 'media' &&
          !extra &&
          uuid.test(id) &&
          file &&
          uuid.test(file.split('.')[0]) &&
          file.split('.').length === 2 &&
          extension(file)
        )
          return await media(req, res, join(root, id, file), types[extension(file)]);
        if (
          section === 'models' &&
          uuid.test(id) &&
          uuid.test(file) &&
          products.has(extra) &&
          p.split('/').length === 5 &&
          headers['sec-fetch-site'] === 'same-origin'
        ) {
          if (url.searchParams.has('download') || extra === 'tissue.blend') {
            res.setHeader('Content-Disposition', 'attachment; filename="' + extra + '"');
          }
          return await media(req, res, join(root, id, file, extra), products.get(extra));
        }
        const path = resources.get(p === '/' ? '/index.html' : p);
        if (path) {
          const buf = await readFile(join(base, path));
          return res.writeHead(200, { 'Content-Type': mime[extname(path)] }).end(buf);
        }
      }
      if (method === 'POST') {
        if (p === '/api/imports') return json(res, await saveProject(req, staged, true), 201);
        const composing =
          p === '/api/projects' && headers['content-type']?.startsWith('application/json');
        if (composing || p.startsWith('/api/agent/')) {
          const chunks = [];
          let length = 0;
          for await (const chunk of req) {
            length += chunk.length;
            if (length > 8192) throw new Invalid('请求过长');
            chunks.push(chunk);
          }
          let body;
          try {
            body = JSON.parse(Buffer.concat(chunks).toString('utf8'));
          } catch {
            throw new Invalid('请求格式错误');
          }
          if (composing) return json(res, await compose(storage, body), 201);
          const abort = new AbortController();
          res.once('close', () => abort.abort());
          return json(res, await planner.route(p.slice('/api/agent/'.length), body, abort.signal));
        }
        const open = p.match(/^\/api\/blender\/([^/]+)\/([^/]+)$/);
        if (open && uuid.test(open[1]) && uuid.test(open[2]))
          return json(res, await openModel(root, open[1], open[2]));
        const projectId = p.slice('/api/reconstruct/'.length);
        if (p.startsWith('/api/reconstruct/') && uuid.test(projectId))
          return json(res, await buildModel(storage, projectId, req, planner), 201);
        if (p === '/api/projects') return json(res, await saveProject(req, root), 201);
        if (p === '/api/login') {
          let body = '';
          for await (const chunk of req) {
            body += chunk;
            if (body.length > 1024) throw new Invalid('无效的登录请求');
          }
          return json(res, await account.start(JSON.parse(body || '{}')));
        }
        if (p === '/api/logout') return json(res, await account.disconnect());
        if (p === '/api/cancel') {
          await account.cancel();
          return json(res, {});
        }
      }
      json(res, { error: '找不到资源' }, 404);
    } catch (e) {
      if (e instanceof Invalid || e instanceof PlanError || e instanceof SyntaxError)
        json(res, { error: e.message, archive: e.archive }, 400);
      else if (e.code === 'ENOENT') json(res, { error: '文件不存在' }, 404);
      else json(res, { error: '本地服务出错，请检查目录权限和剩余空间' }, 500);
    }
  });
  return server;
}

// The original launcher has no health endpoint. Compare only the public entry
// page so an existing instance can keep its uploads and sign-in session running.
async function isStudioRunning(port) {
  const expected = await readFile(join(base, 'public/index.html'));
  try {
    const options = {
      hostname: '127.0.0.1',
      port,
      path: '/',
      agent: false,
      signal: AbortSignal.timeout(2000),
    };
    const response = await new Promise((resolve, reject) => {
      get(options, resolve).on('error', reject);
    });
    if (response.statusCode !== 200) {
      response.destroy();
      return false;
    }
    let offset = 0;
    for await (const chunk of response) {
      if (!chunk.equals(expected.subarray(offset, offset + chunk.length))) return false;
      offset += chunk.length;
    }
    return offset === expected.length;
  } catch {
    return false;
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  process.umask(0o077);
  const server = await studio();
  const port = Number(process.env.PORT || 4173);
  try {
    server.listen(port, '127.0.0.1');
    await once(server, 'listening');
    console.log('Surgical-RUA  http://127.0.0.1:' + server.address().port);
  } catch (error) {
    if (error.code === 'EADDRINUSE' && (await isStudioRunning(port))) {
      console.log(`Surgical-RUA 工作台已在运行，请直接打开 http://127.0.0.1:${port}/`);
    } else if (error.code === 'EADDRINUSE') {
      console.error(
        `端口 ${port} 已被占用，无法确认是当前工作台。请在 Surgical-RUA 根目录运行以下命令自动选择空闲端口。\nPORT=0 ./model-studio/intake/start.sh`,
      );
      process.exitCode = 1;
    } else {
      console.error('工作台启动失败，' + error.message);
      process.exitCode = 1;
    }
  }
}
