import busboy from 'busboy';
import { randomUUID } from 'node:crypto';
import { createWriteStream } from 'node:fs';
import { open } from 'node:fs/promises';
import { store, Invalid } from './archives.js';
import { join } from 'node:path';
import { pipeline } from 'node:stream/promises';
import { extension, types, maxCount, maxBytes, maxTotal } from './public/formats.js';

export { Invalid };

function matches(b, type) {
  const hex = b.toString('hex');
  const tag = b.toString('ascii', 4, 8);
  switch (type) {
    case 'image/png':
      return hex.startsWith('89504e470d0a1a0a');
    case 'image/jpeg':
      return hex.startsWith('ffd8ff');
    case 'image/webp':
      return b.toString('ascii', 0, 4) === 'RIFF' && b.toString('ascii', 8, 12) === 'WEBP';
    case 'video/webm':
      return hex.startsWith('1a45dfa3') && b.includes('webm');
    case 'video/mp4':
      return tag === 'ftyp' && /^(iso.|mp4.|avc1|M4V |dash|MSNV)/.test(b.toString('ascii', 8, 12));
    case 'video/quicktime':
      return ['ftyp', 'moov', 'wide', 'mdat'].includes(tag);
  }
}

export async function saveProject(request, root, staged = false) {
  if (+request.headers['content-length'] > maxTotal + 1024 ** 2)
    throw new Invalid('素材总大小不能超过 1 GB');
  let parser;
  try {
    parser = busboy({
      headers: request.headers,
      defParamCharset: 'utf8',
      limits: { files: maxCount, fields: 1, fieldSize: 2048, fileSize: maxBytes + 1 },
    });
  } catch {
    throw new Invalid('请提交图片或视频');
  }
  return store(root, staged ? 'staged' : 'project', async (project, dir) => {
    let failure = '',
      total = 0;
    const tasks = [];
    parser.on('filesLimit', () => (failure = '最多上传 20 个文件'));
    parser.on('fieldsLimit', () => (failure = '提交的字段过多'));
    parser.on('field', (field, value, info) => {
      if (staged || field !== 'prompt' || info.valueTruncated || value.length > 500)
        failure = '请检查建模要求，最多 500 字';
      project.prompt = value.trim();
    });
    parser.on('file', (field, stream, { filename: name }) => {
      const ext = extension(name || '');
      if (failure || field !== 'media' || !ext || name.length > 255) {
        failure ||= '不支持该文件格式';
        stream.resume();
        return;
      }
      const file = { name, type: types[ext], path: randomUUID() + '.' + ext, size: 0 };
      project.files.push(file);
      const path = join(dir, file.path);
      stream.on('data', (chunk) => {
        total += chunk.length;
        file.size += chunk.length;
        if (total > maxTotal || file.size > maxBytes) {
          failure = '单个文件最多 500 MB，合计最多 1 GB';
          parser.destroy(new Invalid(failure));
        }
      });
      tasks.push(
        pipeline(stream, createWriteStream(path, { flags: 'wx', mode: 0o600 }))
          .then(async () => {
            const fd = await open(path);
            try {
              const head = Buffer.alloc(128);
              await fd.read(head);
              if (!matches(head, file.type)) failure = '文件内容与格式不符，请检查“' + file.name + '”';
            } finally {
              await fd.close();
            }
          })
          .catch(() => {
            failure ||= '文件写入失败，请检查磁盘空间';
          }),
      );
    });
    try {
      await pipeline(request, parser).catch(() => {
        throw new Invalid(failure || '文件传输中断');
      });
    } finally {
      await Promise.allSettled(tasks);
    }
    if (failure || !project.files.length) throw new Invalid(failure || '请先选择素材');
  });
}
