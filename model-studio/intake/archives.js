import { randomUUID } from 'node:crypto';
import { constants } from 'node:fs';
import {
  copyFile,
  link,
  lstat,
  mkdir,
  readFile,
  readdir,
  rename,
  rm,
  writeFile,
} from 'node:fs/promises';
import { join } from 'node:path';
import { extension, types, maxCount, maxBytes, maxTotal } from './public/formats.js';

export class Invalid extends Error {}
export const uuid = /^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/;
const dayPattern = /^\d{4}-\d{2}-\d{2}$/;
const batchPattern = /^\d{2}-\d{2}-\d{2}-\d{3}-[a-f0-9]{12}$/;
const localClock = new Intl.DateTimeFormat('sv-SE', {
  timeZone: 'Asia/Shanghai',
  year: 'numeric',
  month: '2-digit',
  day: '2-digit',
  hour: '2-digit',
  minute: '2-digit',
  second: '2-digit',
  hourCycle: 'h23',
});

function batchId(created, key) {
  if (
    typeof created !== 'string' ||
    !Number.isFinite(Date.parse(created)) ||
    created.length !== 24 ||
    new Date(created).toISOString() !== created
  )
    throw new Invalid('生成时间格式错误');
  const [day, clock] = localClock.format(new Date(created)).split(' ');
  return day + '/' + clock.replaceAll(':', '-') + '-' + created.slice(20, 23) + '-' + key.slice(-12);
}

function archiveName(name, index, grouped) {
  const stem = name.slice(0, name.lastIndexOf('.')).replace(/[\p{Cc}\p{Cf}<>:"/\\|?*]/gu, '_');
  const folder = grouped ? (types[extension(name)].startsWith('image/') ? 'images/' : 'videos/') : '';
  return (
    folder +
    String(index + 1).padStart(2, '0') +
    '-' +
    [...stem].slice(0, 60).join('') +
    '.' +
    extension(name)
  );
}

// Only completed imports, projects and generation snapshots appear in the library.
export async function store(root, kind, populate, created = new Date().toISOString()) {
  const key = randomUUID();
  const id = kind === 'generation' ? batchId(created, key) : kind === 'staged' ? 'staged/' + key : key;
  const record = { id, created, kind, files: [] };
  if (kind === 'project') record.prompt = '';
  const dir = join(root, '.pending-' + key);
  await mkdir(dir, { mode: 0o700 });
  try {
    await populate(record, dir);
    const manifest = kind === 'project' ? 'project.json' : 'manifest.json';
    await writeFile(join(dir, manifest), JSON.stringify(record, null, 2), { mode: 0o600 });
    if (kind === 'generation')
      await mkdir(join(root, id.split('/')[0]), { recursive: true, mode: 0o700 });
    await rename(dir, join(root, kind === 'staged' ? key : id));
    return record;
  } catch (error) {
    await rm(dir, { recursive: true, force: true });
    throw error;
  }
}

async function folders(root, pattern) {
  const entries = await readdir(root, { withFileTypes: true });
  return entries.filter((e) => e.isDirectory() && pattern.test(e.name)).map((e) => e.name);
}

export async function imports({ assets, staged }) {
  const batches = [];
  async function read(dir, id) {
    try {
      const batch = JSON.parse(await readFile(join(dir, 'manifest.json'), 'utf8'));
      if (batch.id === id && Array.isArray(batch.files) && batch.files.length) batches.push(batch);
    } catch (e) {
      if (e.code !== 'ENOENT' && !(e instanceof SyntaxError)) throw e;
    }
  }
  for (const day of await folders(assets, dayPattern)) {
    for (const key of await folders(join(assets, day), batchPattern)) {
      await read(join(assets, day, key), day + '/' + key);
    }
  }
  for (const key of await folders(staged, uuid)) await read(join(staged, key), 'staged/' + key);
  return batches.sort((a, b) => b.created.localeCompare(a.created));
}

// Resolve an ordinal in a trusted manifest. No arbitrary file path comes from the browser.
export async function sourceFile({ projects, assets, staged }, id, index) {
  if (typeof id !== 'string' || !Number.isInteger(index) || index < 0 || index >= maxCount)
    throw new Invalid('无效的影像编号');
  const parts = id.split('/');
  const project = uuid.test(id);
  const draft = parts.length === 2 && parts[0] === 'staged' && uuid.test(parts[1]);
  let dir;
  if (project) dir = join(projects, id);
  else if (draft) dir = join(staged, parts[1]);
  else if (parts.length === 2 && dayPattern.test(parts[0]) && batchPattern.test(parts[1]))
    dir = join(assets, id);
  else throw new Invalid('无效的导入记录');
  const record = JSON.parse(
    await readFile(join(dir, project ? 'project.json' : 'manifest.json'), 'utf8'),
  );
  const file = record.files?.[index];
  const ext = extension(file?.name || '');
  if (record.id !== id || !ext || types[ext] !== file.type || typeof file.path !== 'string')
    throw new Invalid('影像记录无效');
  if (project || draft) {
    if (!file.path.endsWith('.' + ext) || !uuid.test(file.path.slice(0, -ext.length - 1)))
      throw new Invalid('影像路径无效');
  } else if (file.path !== archiveName(file.name, index, record.kind === 'generation'))
    throw new Invalid('归档路径无效');
  const path = join(dir, file.path);
  const info = await lstat(path);
  if (!info.isFile() || info.size !== file.size || !info.size || info.size > maxBytes)
    throw new Invalid('本地影像已更改，请重新导入');
  return { file, path, ext, draft };
}

const clone = (src, dst) => copyFile(src, dst, constants.COPYFILE_FICLONE | constants.COPYFILE_EXCL);

export async function compose(storage, body) {
  const { prompt, sources } = body || {};
  if (
    typeof prompt !== 'string' ||
    prompt.length > 500 ||
    !Array.isArray(sources) ||
    !sources.length ||
    sources.length > maxCount
  )
    throw new Invalid('请检查建模要求和影像数量');
  return store(storage.projects, 'project', async (project, dir) => {
    project.prompt = prompt.trim();
    let total = 0;
    for (const source of sources) {
      const { id, index } = source || {};
      const { file, path, ext, draft } = await sourceFile(storage, id, index);
      total += file.size;
      if (total > maxTotal) throw new Invalid('素材总大小不能超过 1 GB');
      const target = randomUUID() + '.' + ext;
      const dst = join(dir, target);
      // Private staged files are immutable. Shared links avoid a third copy of large videos.
      if (draft)
        await link(path, dst).catch((err) => {
          if (!['EXDEV', 'EPERM', 'ENOTSUP', 'EMLINK'].includes(err.code)) throw err;
          return clone(path, dst);
        });
      else await clone(path, dst);
      project.files.push({
        name: file.name,
        type: file.type,
        size: file.size,
        path: target,
        origin: file.origin || id + '/' + index,
      });
    }
  });
}

export async function archiveGeneration(storage, project, source, clickedAt) {
  return store(
    storage.assets,
    'generation',
    async (batch, dir) => {
      batch.projectId = project.id;
      batch.source = source;
      for (const folder of ['images', 'videos']) await mkdir(join(dir, folder), { mode: 0o700 });
      for (const index of project.files.keys()) {
        const { file, path } = await sourceFile(storage, project.id, index);
        const target = archiveName(file.name, index, true);
        await clone(path, join(dir, target));
        batch.files.push({
          name: file.name,
          type: file.type,
          size: file.size,
          path: target,
          origin: file.origin || project.id + '/' + index,
        });
      }
    },
    clickedAt,
  );
}
