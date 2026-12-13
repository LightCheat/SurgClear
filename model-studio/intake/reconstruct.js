import { execFile } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { access, mkdir, readFile, rename, rm, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import { launchDesktop } from './desktop.js';
import { PlanError } from '../agent/agent.mjs';
import { Invalid, archiveGeneration, uuid } from './archives.js';

const runtime = fileURLToPath(new URL('../reconstruction/', import.meta.url));
let busy = false;
const progress = new Map();
export const buildStage = (id) => progress.get(id) || null;
export const products = new Map([
  ['tissue.glb', 'model/gltf-binary'],
  ['tissue.blend', 'application/octet-stream'],
  ['texture.png', 'image/png'],
  ['depth.png', 'image/png'],
  ['mask.png', 'image/png'],
  ['sources.png', 'image/png'],
  ['before.jpg', 'image/jpeg'],
  ['result.json', 'application/json'],
  ['reference.jpg', 'image/jpeg'],
  ['views.jpg', 'image/jpeg'],
]);

export async function previewFrames(storage, { projectId, source, modelId, region }, signal, reviewing) {
  if (typeof projectId !== 'string' || !uuid.test(projectId) || !Number.isInteger(source) || source < 0)
    throw new PlanError('请先保存项目并选择主影像。');
  const dir = join(storage.projects, projectId);
  const project = JSON.parse(await readFile(join(dir, 'project.json'), 'utf8'));
  if (project.id !== projectId || !project.files[source]) throw new PlanError('主影像已变化。');
  if (reviewing) {
    const model = project.model;
    if (
      typeof modelId !== 'string' ||
      !uuid.test(modelId) ||
      model?.id !== modelId ||
      !model.sculpt ||
      model.source !== source ||
      model.mode !== region
    )
      throw new PlanError('当前模型已变化或没有渲染图，请重新打开项目。');
    const frames = await Promise.all(
      ['reference.jpg', 'views.jpg'].map(async (file) => {
        const bytes = await readFile(join(dir, modelId, file));
        return {
          index: source,
          frame: model.frame,
          url: 'data:image/jpeg;base64,' + bytes.toString('base64'),
        };
      }),
    );
    return { project, source, frames };
  }
  try {
    const { stdout } = await promisify(execFile)(
      join(runtime, '.runtime/bin/python'),
      [join(runtime, 'preview.py'), dir, String(source)],
      {
        signal,
        timeout: 90000,
        maxBuffer: 10 * 1024 * 1024,
        env: { PATH: '/usr/bin:/bin', OPENBLAS_NUM_THREADS: '2' },
      },
    );
    const frames = JSON.parse(stdout);
    if (!frames.length) throw new Error();
    return { project, source, frames };
  } catch {
    throw new PlanError('无法提取清晰预览，请检查本地建模环境、文件格式或选择其他主影像。');
  }
}

export async function buildModel(storage, projectId, request, planner) {
  const dir = join(storage.projects, projectId);
  if (busy) throw new Invalid('本机正在生成模型，请等待当前任务完成');
  let body = '';
  for await (const chunk of request) {
    body += chunk;
    if (body.length > 512) throw new Invalid('参数过长');
  }
  const {
    source,
    mode,
    ticket,
    previewId,
    clickedAt,
    parentId,
    launchBlender = false,
  } = JSON.parse(body) || {};
  const project = JSON.parse(await readFile(join(dir, 'project.json'), 'utf8'));
  if (
    project.id !== projectId ||
    typeof launchBlender !== 'boolean' ||
    !Number.isInteger(source) ||
    !project.files[source] ||
    !['auto', 'full'].includes(mode)
  )
    throw new Invalid('请选择有效的影像和建模范围');
  if (busy) throw new Invalid('请等待当前建模任务完成');
  busy = true;
  progress.set(projectId, 'archive');
  const python = join(runtime, '.runtime/bin/python');
  const id = randomUUID(),
    output = join(dir, id),
    temp = join(dir, '.model-' + id);
  let batch;
  try {
    if (parentId !== undefined) {
      if (
        typeof parentId !== 'string' ||
        !ticket ||
        project.model?.id !== parentId ||
        !project.model.archive
      )
        throw new Invalid('该模型已更新，请重新打开项目。');
      batch = { id: project.model.archive };
    } else {
      batch = await archiveGeneration(storage, project, source, clickedAt);
      project.archive = batch.id;
      await writeFile(temp, JSON.stringify(project, null, 2), { mode: 0o600 });
      await rename(temp, join(dir, 'project.json'));
    }
    await Promise.all([
      access(python),
      access(join(runtime, 'weights/depth.onnx')),
      access(join(runtime, 'weights/tools.onnx')),
    ]).catch(() => {
      throw new Invalid('建模环境未就绪，请运行 model-studio/reconstruction/setup.sh');
    });
    const plan = await planner.forBuild(project, source, mode, ticket, previewId);
    if (plan.parentId !== parentId) throw new PlanError('修正方案与当前版本不一致。');
    await mkdir(output, { mode: 0o700 });
    await writeFile(join(output, 'plan.json'), JSON.stringify(plan, null, 2), { mode: 0o600 });
    let desktop;
    if (launchBlender) {
      progress.set(projectId, 'launch');
      desktop = await launchDesktop(output, { action: 'build', source, mode }, (stage) =>
        progress.set(projectId, stage),
      );
    } else
      await promisify(execFile)(python, [join(runtime, 'build.py'), dir, output, String(source), mode], {
        cwd: runtime,
        timeout: 240000,
        killSignal: 'SIGKILL',
        maxBuffer: 1024 * 1024,
        env: {
          PATH: '/usr/bin:/bin',
          HOME: process.env.HOME,
          OPENBLAS_NUM_THREADS: '2',
          OMP_NUM_THREADS: '4',
          BLENDER_USER_CONFIG: join(runtime, '.runtime', 'config'),
          PYTHONNOUSERSITE: '1',
        },
      });
    await Promise.all([...products.keys()].map((name) => access(join(output, name))));
    const result = {
      ...JSON.parse(await readFile(join(output, 'result.json'), 'utf8')),
      id,
      desktop,
      archive: batch.id,
    };
    await writeFile(temp, JSON.stringify({ ...project, archive: batch.id, model: result }, null, 2), {
      mode: 0o600,
    });
    await rename(temp, join(dir, 'project.json'));
    return result;
  } catch (e) {
    const hasScene =
      launchBlender &&
      (await access(join(output, 'tissue.blend')).then(
        () => true,
        () => false,
      ));
    if (!hasScene) await rm(output, { recursive: true, force: true });
    await rm(temp, { force: true });
    let error = e;
    if (!(e instanceof Invalid || e instanceof PlanError)) {
      const reason = e.stdout?.match(/INPUT_ERROR ([^\n]+)/)?.[1];
      if (e.code === 'ENOSPC') error = new Invalid('磁盘空间不足，无法保存生成素材或模型');
      else if (!batch) error = new Invalid('归档失败，请检查项目文件、目录权限和剩余空间');
      else if (e.killed) error = new Invalid('处理超时，请缩短视频或减少影像数量');
      else {
        if (!reason) console.error('建模子进程失败', e.code, e.stderr?.split('\n').slice(-3).join(' '));
        error = new Invalid(reason || '建模失败，请确认建模环境和影像格式，尝试更换主视图');
      }
    }
    if (batch) error.archive = batch.id;
    throw error;
  } finally {
    progress.delete(projectId);
    busy = false;
  }
}
