import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { lstat, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';
import { Invalid } from './archives.js';

const runtime = fileURLToPath(new URL('../reconstruction/', import.meta.url));
const installed = join(homedir(), '.local/bin/blender');
const launching = new Set();

export async function openModel(root, project, id) {
  const output = join(root, project, id);
  const file = await lstat(join(output, 'tissue.blend')).catch(() => null);
  if (!file?.isFile()) throw new Invalid('找不到该项目的 Blender 工程');
  return launchDesktop(output, { action: 'open' });
}

export async function launchDesktop(output, config, onStage = () => {}) {
  if (!process.env.DISPLAY && !process.env.WAYLAND_DISPLAY)
    throw new Invalid('工作台未连接桌面，请从 Ubuntu 图形终端启动服务，或取消勾选启动 Blender。');
  if (launching.has(output)) throw new Invalid('该工程正在启动 Blender。');
  launching.add(output);
  let job;
  try {
    job = await mkdtemp(join(output, '.desktop-'));
    await writeFile(join(job, 'request.json'), JSON.stringify({ ...config, output }), { mode: 0o600 });
    const binary =
      process.env.SURGICAL_RUA_BLENDER ||
      process.env.SURGCLEAR_BLENDER ||
      (existsSync(installed) ? installed : 'blender');
    const args = [
      '--factory-startup',
      '--disable-autoexec',
      ...(config.action === 'open' ? [join(output, 'tissue.blend')] : []),
      '--python-exit-code',
      '1',
      '--python',
      join(runtime, 'desktop.py'),
      '--',
      job,
    ];
    // Give the editor its own user scope so a service restart won't close the user's work.
    const scope = process.env.DBUS_SESSION_BUS_ADDRESS && existsSync('/usr/bin/systemd-run');
    const env = { OPENBLAS_NUM_THREADS: '2', OMP_NUM_THREADS: '4', PYTHONNOUSERSITE: '1' };
    for (const key of [
      'DISPLAY',
      'WAYLAND_DISPLAY',
      'XAUTHORITY',
      'DBUS_SESSION_BUS_ADDRESS',
      'XDG_RUNTIME_DIR',
      'XDG_SESSION_TYPE',
      'HOME',
      'USER',
      'PATH',
      'LANG',
      'LC_ALL',
      'XDG_DATA_DIRS',
      'XDG_CONFIG_HOME',
    ])
      if (process.env[key]) env[key] = process.env[key];
    const child = spawn(
      scope ? '/usr/bin/systemd-run' : binary,
      scope ? ['--user', '--scope', '--quiet', binary, ...args] : args,
      { cwd: runtime, detached: true, stdio: 'ignore', env },
    );
    let ended = false;
    child.once('error', () => {
      ended = true;
    });
    child.once('exit', () => {
      ended = true;
    });
    child.unref();
    let stage;
    const deadline = Date.now() + 240000;
    while (Date.now() < deadline) {
      const state = await readFile(join(job, 'state.json'), 'utf8').catch((e) => {
        if (e.code !== 'ENOENT') throw e;
      });
      if (state) {
        const next = JSON.parse(state);
        if (next.stage === 'error') throw new Invalid(next.error);
        if (next.stage === 'ready') return { opened: true, version: next.version };
        if (next.stage !== stage) {
          stage = next.stage;
          onStage(stage);
        }
      }
      if (ended)
        throw new Invalid(
          stage
            ? 'Blender 窗口已提前关闭，建模未完成。'
            : 'Blender 未能启动，请检查桌面会话及 Blender 4.5 LTS 安装路径。',
        );
      await delay(200);
    }
    throw new Invalid('等待 Blender 超时，请检查桌面窗口。');
  } finally {
    launching.delete(output);
    if (job) await rm(job, { recursive: true, force: true });
  }
}
