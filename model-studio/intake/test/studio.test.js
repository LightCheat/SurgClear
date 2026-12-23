import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm, readdir, stat, mkdir, writeFile } from 'node:fs/promises';
import { once } from 'node:events';
import { archiveGeneration } from '../archives.js';
import { studio } from '../server.js';
import { createAccount } from '../auth.js';

async function setup(t) {
  const dir = await mkdtemp(new URL('../.test-', import.meta.url));
  const account = createAccount(dir, {
    id: 'test',
    isAvailable: () => true,
    encrypt() {
      throw Error('No persisted test credentials');
    },
    decrypt() {
      throw Error('No credentials');
    },
  });
  const server = await studio(dir, account);
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  const origin = 'http://127.0.0.1:' + server.address().port;
  t.after(async () => {
    await account.cancel();
    server.close();
    await rm(dir, { recursive: true, force: true });
  });
  const request = (path, body, headers = {}) =>
    fetch(origin + path, {
      method: body ? 'POST' : 'GET',
      body,
      headers: { origin, 'X-Studio': 'intake', ...headers },
    });
  return { dir, request };
}

test('authorization uses the official endpoint, PKCE, unique state and a rejecting loopback listener', async (t) => {
  const { request } = await setup(t);
  const start = async () => {
    const r = await (await request('/api/login', '{}')).json();
    assert.ok(r.url, r.error);
    return new URL(r.url);
  };
  const url = await start(),
    q = url.searchParams;
  assert.equal(url.origin, 'https://auth.openai.com');
  assert.equal(q.get('agent_name_hint'), 'Surgical-RUA');
  assert.equal(q.get('client_id'), 'dynamic_agent_client');
  assert.equal(q.get('code_challenge_method'), 'S256');
  for (const key of ['state', 'nonce', 'code_challenge', 'ext_agent_host_id']) assert.ok(q.get(key));
  assert.ok(q.get('scope').includes('chatgpt.tokens.use.direct'));
  const callback = new URL(q.get('redirect_uri'));
  assert.equal(callback.hostname, '127.0.0.1');
  callback.searchParams.set('state', 'invalid');
  assert.equal((await fetch(callback)).status, 400);
  await request('/api/cancel', '{}');

  const state = await (await request('/api/account')).json();
  assert.equal(state.connected, false);
  assert.equal(state.sharing, false);
  assert.equal(state.pending, false);
  const next = await start();
  assert.notEqual(q.get('state'), next.searchParams.get('state'));
  assert.equal(q.get('ext_agent_host_id'), next.searchParams.get('ext_agent_host_id'));
  await request('/api/cancel', '{}');
});
test('local project upload, Chinese filename, range playback and access checks', async (t) => {
  const { request } = await setup(t);
  const data = new FormData(),
    image = await readFile(new URL('../public/sample.webp', import.meta.url));
  data.append('media', new Blob([image]), '相机.webp');
  data.append('prompt', ' 保留镜头 ');
  const res = await request('/api/projects', data);
  assert.equal(res.status, 201);
  const [p] = await (await request('/api/projects')).json();
  assert.equal(p.prompt, '保留镜头');
  assert.equal(p.files[0].name, '相机.webp');
  const url = '/media/' + p.id + '/' + p.files[0].path;
  assert.equal((await request(url)).status, 403);
  const part = await request(url, null, { 'Sec-Fetch-Site': 'same-origin', range: 'bytes=0-31' });
  assert.equal(part.status, 206);
  assert.deepEqual(Buffer.from(await part.arrayBuffer()), image.subarray(0, 32));
  assert.equal((await request('/api/projects', null, { origin: 'https://example.org' })).status, 403);
  assert.equal((await request('/.local/auth/chatgpt-auth.json')).status, 404);
});
test('invalid uploads are rejected without partial projects', async (t) => {
  const { request, dir } = await setup(t);
  for (const filename of ['fake.png', 'code.js']) {
    const form = new FormData();
    form.append('media', new Blob(['not an image']), filename);
    assert.equal((await request('/api/projects', form)).status, 400);
  }
  assert.deepEqual(await readdir(dir + '/projects'), []);
});

test('staged imports become a single generation archive at click time with reusable media', async (t) => {
  const { dir, request } = await setup(t);
  const image = await readFile(new URL('../public/sample.webp', import.meta.url));
  const video = Buffer.from('1a45dfa34282847765626d', 'hex');
  const upload = async () => {
    const form = new FormData();
    form.append('media', new Blob([image]), '镜头.webp');
    form.append('media', new Blob([video]), '环绕.webm');
    form.append('media', new Blob([image]), '镜头.webp');
    const response = await request('/api/imports', form);
    assert.equal(response.status, 201);
    return response.json();
  };
  const [batch, other] = await Promise.all([upload(), upload()]);
  assert.notEqual(batch.id, other.id);
  assert.deepEqual(await readdir(dir + '/assets'), []);
  const folder = dir + '/' + batch.id;
  assert.equal((await stat(folder)).mode & 0o777, 0o700);
  assert.deepEqual(JSON.parse(await readFile(folder + '/manifest.json', 'utf8')), batch);
  assert.equal((await stat(folder + '/' + batch.files[0].path)).mode & 0o777, 0o600);
  assert.equal((await (await request('/api/imports')).json()).length, 2);
  assert.deepEqual(await (await request('/api/projects')).json(), []);
  const url = '/media/imports/' + batch.id + '/1';
  assert.equal((await request(url)).status, 403);
  const range = await request(url, null, { 'Sec-Fetch-Site': 'same-origin', range: 'bytes=0-5' });
  assert.equal(range.status, 206);
  assert.deepEqual(Buffer.from(await range.arrayBuffer()), video.subarray(0, 6));
  const compose = (sources) =>
    request('/api/projects', JSON.stringify({ prompt: ' 组织 ', sources }), {
      'Content-Type': 'application/json',
    });
  for (const source of [
    { id: '../../', index: 0 },
    { id: batch.id, index: -1 },
    { id: batch.id, index: 9 },
  ]) {
    assert.equal((await compose([{ id: batch.id, index: 0 }, source])).status, 400);
  }
  assert.deepEqual(await readdir(dir + '/projects'), []);
  const result = await compose([
    { id: batch.id, index: 1 },
    { id: other.id, index: 0 },
    { id: batch.id, index: 2 },
  ]);
  assert.equal(result.status, 201);
  const project = await result.json();
  assert.equal(project.prompt, '组织');
  assert.deepEqual(await readdir(dir + '/assets'), []);
  const storage = { projects: dir + '/projects', staged: dir + '/staged', assets: dir + '/assets' };
  const click = '2026-12-12T16:00:01.032Z';
  await assert.rejects(archiveGeneration(storage, project, 0, '../bad'));
  const snapshot = await archiveGeneration(storage, project, 0, click);
  assert.match(snapshot.id, /^2026-12-13\/00-00-01-032-[a-f0-9]{12}$/);
  const output = storage.assets + '/' + snapshot.id;
  assert.deepEqual(
    snapshot.files.map((f) => f.path),
    ['videos/01-环绕.webm', 'images/02-镜头.webp', 'images/03-镜头.webp'],
  );
  assert.deepEqual(await readFile(output + '/videos/01-环绕.webm'), video);
  assert.deepEqual(await readFile(output + '/images/02-镜头.webp'), image);
  assert.deepEqual(JSON.parse(await readFile(output + '/manifest.json', 'utf8')), snapshot);
  const another = await archiveGeneration(storage, project, 1, click);
  assert.notEqual(another.id, snapshot.id);
  assert.equal(
    (
      await compose([
        { id: another.id, index: 0 },
        { id: snapshot.id, index: 1 },
      ])
    ).status,
    201,
  );
  const playback = await request('/media/imports/' + snapshot.id + '/0', null, {
    'Sec-Fetch-Site': 'same-origin',
    range: 'bytes=1-3',
  });
  assert.equal(playback.status, 206);
  assert.deepEqual(Buffer.from(await playback.arrayBuffer()), video.subarray(1, 4));
  await rm(folder, { recursive: true });
  assert.deepEqual(await readFile(dir + '/projects/' + project.id + '/' + project.files[0].path), video);
  assert.equal((await compose([{ id: project.id, index: 0 }])).status, 201);
});

test('an invalid file leaves no partially archived batch', async (t) => {
  const { dir, request } = await setup(t);
  const form = new FormData();
  form.append(
    'media',
    new Blob([await readFile(new URL('../public/sample.webp', import.meta.url))]),
    '图.webp',
  );
  form.append('media', new Blob(['invalid']), '损坏.mp4');
  assert.equal((await request('/api/imports', form)).status, 400);
  assert.deepEqual(await readdir(dir + '/staged'), []);
  assert.deepEqual(await readdir(dir + '/assets'), []);
});

test('legacy imports remain readable and can be combined with staged files', async (t) => {
  const { dir, request } = await setup(t);
  const image = await readFile(new URL('../public/sample.webp', import.meta.url));
  const id = '2026-12-12/21-05-20-450-abcdef012345';
  const folder = dir + '/assets/' + id;
  const legacy = {
    id,
    created: '2026-12-12T13:05:20.450Z',
    prompt: '',
    files: [{ name: '旧照片.webp', type: 'image/webp', path: '01-旧照片.webp', size: image.length }],
  };
  await mkdir(folder, { recursive: true });
  await writeFile(folder + '/manifest.json', JSON.stringify(legacy));
  await writeFile(folder + '/01-旧照片.webp', image);
  const form = new FormData();
  form.append('media', new Blob([image]), '新照片.webp');
  const fresh = await (await request('/api/imports', form)).json();
  assert.ok((await (await request('/api/imports')).json()).some((record) => record.id === id));
  const stored = await request(
    '/api/projects',
    JSON.stringify({
      prompt: '',
      sources: [
        { id, index: 0 },
        { id: fresh.id, index: 0 },
      ],
    }),
    { 'Content-Type': 'application/json' },
  );
  assert.equal(stored.status, 201);
  const project = await stored.json();
  assert.deepEqual(
    project.files.map((f) => f.name),
    ['旧照片.webp', '新照片.webp'],
  );
  assert.deepEqual(await readFile(folder + '/01-旧照片.webp'), image);
});

test('failed planning preserves the clicked generation and reports its location', async (t) => {
  const { dir, request } = await setup(t);
  const form = new FormData();
  form.append(
    'media',
    new Blob([await readFile(new URL('../public/sample.webp', import.meta.url))]),
    '测试.webp',
  );
  const project = await (await request('/api/projects', form)).json();
  const clickedAt = '2026-12-13T00:12:34.567Z';
  const res = await request(
    '/api/reconstruct/' + project.id,
    JSON.stringify({ source: 0, mode: 'auto', previewId: 'stale', clickedAt }),
  );
  assert.equal(res.status, 400);
  const result = await res.json();
  assert.match(result.archive, /^2026-12-13\/08-12-34-567-/);
  const folder = dir + '/assets/' + result.archive;
  assert.deepEqual(await readdir(folder + '/videos'), []);
  assert.deepEqual(await readdir(folder + '/images'), ['01-测试.webp']);
  assert.equal((await (await request('/api/projects')).json())[0].archive, result.archive);
});
