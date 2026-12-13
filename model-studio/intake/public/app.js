import { setupReview, shapeLabel } from './review.js';
import { mediaLibrary } from './library.js';
import { setupPlanner, renderReport } from './planner.js';
import { extension, types, maxCount, maxTotal, maxBytes, sizeLabel } from './formats.js';
const $ = (id) => document.getElementById(id);
const show = (id, visible) => ($(id).hidden = !visible);
const icons = () => window.lucide.createIcons();
const dialog = $('dialog'),
  content = $('content'),
  drop = $('drop'),
  prompt = $('prompt');
let items = [],
  selected = 0,
  saved = false,
  saving = false,
  viewer;
let current,
  building = false,
  loaded = null;
let account = {},
  mode = '',
  waiting = false;
icons();
import('./viewer.js')
  .then((m) => {
    viewer = m.createViewer();
  })
  .catch(() => {
    show('tools', false);
    show('axis', false);
    show('hint', false);
  });
function status(text = '', ok = false) {
  $('status').textContent = text;
  $('status').classList.toggle('ok', ok);
}
function modal(title, type = 'info') {
  mode = type;
  dialog.classList.toggle('library', type === 'imports');
  dialog.classList.toggle('fusionDialog', type === 'fusion');
  dialog.querySelector('h2').textContent = title;
  content.replaceChildren();
  if (!dialog.open) dialog.showModal();
}
function add(tag, text, cls = '') {
  const el = document.createElement(tag);
  el.textContent = text;
  el.className = cls;
  content.append(el);
  return el;
}
function button(text, fn, cls = 'secondary') {
  const el = add('button', text, cls);
  el.onclick = fn;
  return el;
}
$('close').onclick = () => dialog.close();
dialog.addEventListener('click', (e) => {
  const r = dialog.getBoundingClientRect();
  if (
    e.target === dialog &&
    (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom)
  )
    dialog.close();
});
$('help').onclick = () => {
  modal('使用指南');
  add('strong', '使用 ChatGPT 登录');
  add(
    'p',
    '点击右上角的 Continue with ChatGPT，在 OpenAI 官方页面完成登录。符合条件的账号可以另行授权使用订阅。本地建模无需登录。',
  );
  add('strong', '准备脱敏影像');
  add(
    'p',
    '导入同一组织的清晰照片或视频，先去除患者信息。点击缩略图选择主影像，视频会自动选帧。支持 20 个文件，每个不超过 500 MB，总计不超过 1 GB。',
  );
  add('strong', '生成带纹理的表面');
  add(
    'p',
    '多图默认联合建模。选择一张作为对齐参考，程序会逐张排除器械，用其他视角可见的组织补回被遮挡的颜色、深度和网格。缺少可靠对应关系时留空。结果中可查看每张图的贡献与来源图。如需单独处理，请在要求中写“仅主图”。自动前景适合透明或背景均一的素材。背景复杂时可在原图或已暂停的视频帧上点击“勾画组织”，沿轮廓选点，使用选区后再生成。',
  );
  add(
    'p',
    '默认由 ChatGPT 分析画面。点击“生成组织模型”，核对画面并确认发送后，工作台会根据返回的方案启动本机 Blender，在窗口中生成模型。点击“模型与推理设置”可手动查看并选用方案。选择“本地规则”可离线生成，取消“自动启动”可在后台生成。',
  );
  add('p', '背面为示意造型，没有真实厚度、尺寸或内部解剖信息。仅供研究可视化，不能用于诊断或手术规划。');
  add('strong', '三视图与修正');
  add(
    'p',
    '导出后点击三视图可在本机调整造型，或核对参考图和渲染后让 ChatGPT 复核。每次发送仅允许一轮修正，可对比上一版。完整视野没有独立轮廓，需要圆润造型时请先勾画。',
  );
  add('strong', '自动保存影像');
  add(
    'p',
    '新影像自动暂存在本机，可从“历史素材”跨批勾选。点击“生成组织模型”后，当前列表中的全部影像按点击时的北京时间统一写入 model-studio/assets，图片放入 images，视频放入 videos。移除缩略图不会删除已有文件。',
  );
  add('strong', '保存本地项目');
  add(
    'p',
    '无须登录即可预览、保存和重新打开项目。文件保存在本机 .local/projects 目录，同一系统用户下的所有连接共用。生成时会自动保存项目，修改影像或备注后再生成会另存副本。',
  );
};
async function api(path, data, signal) {
  const r = await fetch('/api/' + path, {
    signal,
    method: data ? 'POST' : 'GET',
    headers: {
      'X-Studio': 'intake',
      ...(data && !(data instanceof FormData) && { 'Content-Type': 'application/json' }),
    },
    body: data instanceof FormData ? data : data ? JSON.stringify(data) : undefined,
  });
  const result = await r.json();
  if (!r.ok || (path === 'login' && result.error))
    throw Object.assign(Error(result.error || '本地服务请求失败'), { archive: result.archive });
  return result;
}
function usage() {
  const link = add('a', '在 ChatGPT 中管理用量');
  link.href = account.usage;
  link.target = '_blank';
  link.rel = 'noopener noreferrer';
}
function update(s) {
  account = s;
  $('account').querySelector('span').textContent = s.connected
    ? s.name
    : s.pending
      ? '等待授权…'
      : 'Continue with ChatGPT';
  $('account').title = s.connected ? '管理 ChatGPT 账号' : '使用 ChatGPT 登录';
}
function showAccount() {
  modal('ChatGPT 账号', 'account');
  if (account.error) add('p', account.error);
  if (account.connected) {
    add('strong', account.name);
    add(
      'p',
      account.sharing
        ? '已授权使用 ChatGPT 订阅。发送规划请求会使用额度，本地建模不消耗额度。'
        : '已登录，尚未授权使用 ChatGPT 订阅。',
    );
    usage();
    if (!account.sharing) button('授权使用订阅', () => login({ reconsent: true }));
    button('退出当前账号', async (e) => {
      e.target.disabled = true;
      try {
        update(await api('logout', {}));
        showAccount();
      } catch {
        add('p', '退出失败，请重试。');
      }
    });
  } else add('p', '在 OpenAI 官方页面登录。符合条件的用户可以选择授权使用 ChatGPT 订阅。');
  for (const p of account.profiles || []) {
    if (!account.connected || p.id !== account.active)
      button('登录 ' + p.name, () => login({ profileId: p.id }));
  }
  if (account.profiles?.length) button('添加其他 ChatGPT 账号', () => login({ newProfile: true }));
  else button('Continue with ChatGPT', () => login({}), 'chat');
}
async function poll() {
  if (waiting) return;
  waiting = true;
  let retry;
  try {
    while (true) {
      await new Promise((r) => setTimeout(r, 900));
      update(await api('account'));
      if (!account.pending) break;
      if (account.retryUrl && account.retryUrl !== retry) {
        retry = account.retryUrl;
        pending();
      }
    }
    if (account.error) {
      showAccount();
      return;
    }
    if (account.connected && account.sharing && !localStorage.getItem('welcome-' + account.active)) {
      localStorage.setItem('welcome-' + account.active, '1');
      modal('已授权使用 ChatGPT 订阅');
      add('p', '今后符合条件的 AI 请求会使用你的 ChatGPT 订阅额度或可用点数。本地建模不会消耗额度。');
      usage();
      button('知道了', () => dialog.close(), 'primary');
    } else if (mode === 'waiting' && dialog.open) {
      if (account.connected) showAccount();
      else dialog.close();
    }
  } catch {
    if (dialog.open) add('p', '无法读取登录状态，请检查本地服务。');
  } finally {
    waiting = false;
  }
}
function pending() {
  modal('等待 ChatGPT 授权', 'waiting');
  add('p', '请在 OpenAI 官方页面完成登录，授权后回到此窗口。你可以关闭本提示继续整理素材。');
  if (account.retryUrl) {
    const link = add('a', '授权码已过期，重新打开 OpenAI 授权页');
    link.target = '_blank';
    link.rel = 'noreferrer';
    link.href = account.retryUrl;
  }
  button('取消登录', async () => {
    await api('cancel', {});
    dialog.close();
  });
}
async function login(options) {
  const tab = window.open('about:blank', '_blank');
  if (tab) {
    tab.opener = null;
    tab.document.body.textContent = '正在连接 OpenAI…';
  }
  pending();
  try {
    const { url } = await api('login', options);
    if (!url) {
      tab?.close();
      dialog.close();
      return;
    }
    if (new URL(url).origin !== 'https://auth.openai.com') throw Error('登录未启动');
    account.pending = true;
    if (tab && !tab.closed) tab.location.replace(url);
    else {
      const link = add('a', '打开 OpenAI 授权页');
      link.target = '_blank';
      link.rel = 'noreferrer';
      link.href = url;
    }
    poll();
  } catch (e) {
    tab?.close();
    modal('无法启动登录');
    add('p', e.message);
    button('重试', () => login(options));
  }
}
$('account').onclick = () => {
  if (account.pending || waiting) pending();
  else if (account.connected || account.profiles?.length || account.error) showAccount();
  else login({});
};
api('account')
  .then((s) => {
    update(s);
    if (s.pending) poll();
  })
  .catch(() => status('无法连接本地服务，请重新启动工作台。'));

function changed() {
  current = null;
  archiveStatus();
  loaded = null;
  show('result', false);
  if (items.length && !$('scene').hidden) select(selected);
  $('build').querySelector('span').textContent = '生成组织模型';
  saved = false;
  status();
  $('save').disabled = saving;
  $('save').querySelector('span').textContent = '保存';
  show('clear', !!items.length || !!prompt.value);
}
function count() {
  $('length').textContent = prompt.value.length + ' / 500';
}
prompt.oninput = () => {
  count();
  changed();
};
function select(index) {
  selected = index;
  const item = items[index];
  $('preview').replaceChildren();
  show('preview', !!item);
  show('mediaTools', !!item);
  for (const id of ['scene', 'hint', 'tools', 'axis']) show(id, !item && (id === 'scene' || viewer));
  $('vtitle').textContent = item?.name || '肾脏与血管';
  $('badge').textContent = item ? sizeLabel(item.size) : '解剖示意';
  if (!item) {
    viewer?.example();
    loaded = null;
    return;
  }
  const el = document.createElement(item.type.startsWith('image') ? 'img' : 'video');
  el.controls = true;
  el.playsInline = true;
  el.alt = item.name;
  el.onerror = () => {
    if (el.isConnected) $('preview').textContent = '浏览器无法预览此文件，请检查文件内容或视频编码。';
  };
  el.src = item.url;
  $('preview').append(el);
  $('mediaTools').querySelector('span').textContent = index + 1 + ' / ' + items.length;
  for (const id of ['prev', 'next']) show(id, items.length > 1);
  [...$('thumbs').children].forEach((tile, i) => tile.classList.toggle('selected', i === index));
}
function render() {
  archiveStatus();
  $('count').textContent = items.length + ' / 20';
  show('thumbs', items.length);
  show('trySample', !items.length);
  show('clear', items.length || prompt.value);
  drop.classList.toggle('small', !!items.length);
  drop.querySelector('.choose').lastChild.textContent = items.length ? '继续添加' : '选择文件';
  $('thumbs').replaceChildren();
  items.forEach((item, i) => {
    const tile = document.createElement('div');
    tile.className = 'tile';
    const btn = document.createElement('button');
    btn.title = '影像 ' + (i + 1) + ' · ' + item.name;
    btn.ariaLabel = '预览 ' + item.name;
    const video = item.type.startsWith('video');
    const el = document.createElement(video ? 'video' : 'img');
    el.src = item.url;
    el.muted = true;
    el.preload = 'metadata';
    el.alt = item.name;
    btn.append(el);
    btn.onclick = () => select(i);
    tile.append(btn);
    if (video)
      tile.insertAdjacentHTML('beforeend', '<span class="play"><i data-lucide="play"></i></span>');
    const del = document.createElement('button');
    del.className = 'remove';
    del.ariaLabel = '移除 ' + item.name;
    del.innerHTML = '<i data-lucide="x"></i>';
    del.onclick = () => {
      if (item.file) URL.revokeObjectURL(item.url);
      items.splice(i, 1);
      selected = Math.max(0, Math.min(items.length - 1, selected - Number(i < selected)));
      changed();
      render();
    };
    tile.append(del);
    $('thumbs').append(tile);
  });
  icons();
  select(selected);
}
let pendingImports = 0;
function archiveStatus() {
  const failed = items.filter((item) => item.error);
  const folder = current?.archive;
  const action = $('archiveAction');
  $('archiveState').classList.toggle('error', !!failed.length);
  show('archiveAction', false);
  let message = '导入后自动暂存，生成时统一归档。请先脱敏';
  if (failed.length) {
    message = failed.length + ' 个文件未保存 · ' + failed[0].error;
    action.textContent = '重试';
    action.onclick = () => {
      status();
      stage(failed);
    };
    show('archiveAction', !saving);
  } else if (pendingImports) {
    message = '正在自动暂存影像，请勿关闭页面…';
  } else if (folder) {
    message = '本次生成已归档 ' + items.length + ' 项影像';
    action.textContent = '查看路径';
    action.onclick = () => {
      modal('本次生成素材');
      add('strong', 'model-studio/assets/' + folder + '/');
      for (const [type, name] of [
        ['image/', 'images'],
        ['video/', 'videos'],
      ]) {
        const files = items.filter((item) => item.type.startsWith(type));
        add('strong', name + '/ · ' + files.length + ' 项');
        if (files.length) add('p', files.map((item) => item.name).join('、'));
      }
    };
    show('archiveAction', true);
  } else if (items.length)
    message = (saved ? '项目已保存' : '影像已在本机') + '，生成时将统一归档 ' + items.length + ' 项';
  $('archiveText').textContent = message;
}

function stage(batch) {
  const data = new FormData();
  for (const item of batch) {
    item.error = '';
    data.append('media', item.file, item.name);
  }
  pendingImports++;
  const upload = api('imports', data)
    .then((record) => {
      batch.forEach((item, index) => {
        item.source = { id: record.id, index };
        item.origin = record.id + '/' + index;
        item.batchSize = batch.length;
      });
    })
    .catch((error) => {
      for (const item of batch) item.error = error.message || '连接中断，请重试';
    })
    .finally(() => {
      pendingImports--;
      for (const item of batch) item.upload = null;
      archiveStatus();
    });
  for (const item of batch) item.upload = upload;
  archiveStatus();
}

function accept(files) {
  if (building || saving || !files.length) return;
  let total = items.reduce((n, f) => n + f.size, 0),
    before = items.length;
  const errors = new Set();
  for (const file of files) {
    const type = types[extension(file.name)];
    if (!type || !file.size) errors.add('不支持该格式或文件为空');
    else if (items.length >= maxCount) errors.add('最多 20 个文件');
    else if (file.size > maxBytes || total + file.size > maxTotal)
      errors.add('单个文件最多 500 MB，合计最多 1 GB');
    else if (
      items.some(
        (i) =>
          i.name === file.name && i.size === file.size && i.file?.lastModified === file.lastModified,
      )
    )
      errors.add('已跳过重复文件');
    else {
      items.push({ file, name: file.name, type, size: file.size, url: URL.createObjectURL(file) });
      total += file.size;
    }
  }
  if (items.length > before) {
    stage(items.slice(before));
    selected = before;
    changed();
    render();
  }
  if (errors.size) status([...errors].join('，'));
}
drop.onclick = () => $('picker').click();
$('picker').onchange = (e) => {
  accept(e.target.files);
  e.target.value = '';
};
document.addEventListener('dragover', (e) => {
  e.preventDefault();
  drop.classList.add('over');
});
document.addEventListener('dragleave', (e) => {
  if (!e.relatedTarget) drop.classList.remove('over');
});
document.addEventListener('drop', (e) => {
  e.preventDefault();
  drop.classList.remove('over');
  if (!dialog.open && !$('trace').open && !$('planner').open && !$('reviewDialog').open)
    accept(e.dataTransfer.files);
});
$('prev').onclick = () => select((selected + items.length - 1) % items.length);
$('next').onclick = () => select((selected + 1) % items.length);
$('expand').onclick = async () => {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await $('viewport').requestFullscreen();
  } catch {
    status('此浏览器不支持全屏显示');
  }
};
document.onfullscreenchange = () => {
  $('expand').title = document.fullscreenElement ? '退出全屏' : '全屏预览';
};
function unsaved() {
  if (saved) return false;
  const batch = items[0]?.source?.id;
  return (
    prompt.value ||
    items.some(
      (item, i) =>
        !batch ||
        item.source?.id !== batch ||
        item.source.index !== i ||
        item.batchSize !== items.length,
    )
  );
}
function replace(project) {
  if (unsaved() && !confirm('放弃尚未保存的项目内容？已保存的本地影像会保留。')) return;
  items.forEach((i) => {
    if (i.file) URL.revokeObjectURL(i.url);
  });
  items =
    project?.files.map((f, index) => ({
      ...f,
      source: { id: project.id, index },
      url: '/media/' + project.id + '/' + f.path,
    })) || [];
  prompt.value = project?.prompt || '';
  selected = 0;
  count();
  changed();
  render();
  dialog.close();
  $('region').value = project?.model?.mode || 'auto';
  if (project) {
    done(project);
    if (project.model) {
      select(project.model.source);
      displayResult();
    }
  }
}
function done(project) {
  current = project;
  // Use the saved copy for later edits even if the original batch is removed.
  items.forEach((item, index) => {
    item.source = { id: project.id, index };
  });
  saved = true;
  archiveStatus();
  $('save').querySelector('span').textContent = '已保存';
  $('save').disabled = true;
  status('可在“本地项目”中重新打开。', true);
}
$('clear').onclick = () => replace();
$('library').onclick = openLibrary;
async function openLibrary() {
  modal('历史素材', 'imports');
  const loading = add('p', '正在读取本机影像…');
  try {
    const records = await api('imports');
    if (!loading.isConnected || !dialog.open) return;
    loading.remove();
    mediaLibrary(content, records, items, (chosen) => {
      if (!items.length) selected = 0;
      items.push(...chosen);
      changed();
      render();
      dialog.close();
    });
  } catch {
    if (mode === 'imports') add('p', '无法加载历史素材');
  } finally {
    loading.remove();
  }
}
dialog.addEventListener('close', () => {
  if (mode === 'imports' && !dialog.open) content.replaceChildren();
});
$('history').onclick = async () => {
  modal('本地项目', 'projects');
  button('历史素材', openLibrary);
  add('p', '点击项目重新打开，也可以从历史素材中选择影像。');
  try {
    const projects = await api('projects');
    if (mode !== 'projects') return;
    if (!projects.length) add('p', '还没有项目。选择素材后点击“保存”即可。');
    for (const p of projects) {
      const btn = button('', () => replace(p), 'secondary record project');
      const title = document.createElement('strong');
      title.textContent = p.files[0].name;
      const sub = document.createElement('small');
      sub.textContent =
        new Date(p.created).toLocaleString('zh-CN', { timeZone: 'Asia/Shanghai' }) +
        ' · ' +
        p.files.length +
        ' 个文件' +
        (p.model ? ' · 已建模' : '');
      btn.append(title, sub);
    }
  } catch {
    if (mode === 'projects') add('p', '无法加载本地项目');
  }
};
async function save() {
  if (!items.length) {
    status('请先选择图片或视频');
    drop.focus();
    return;
  }
  if (saved || saving) return;
  saving = true;
  status();
  $('thumbs').inert = true;
  const disable = (flag) => {
    for (const id of [
      'save',
      'history',
      'library',
      'clear',
      'drop',
      'prompt',
      'region',
      'agent',
      'pipeline',
      'launchBlender',
      'build',
      'prev',
      'next',
      'outline',
    ])
      $(id).disabled = flag;
  };
  disable(true);
  const label = $('save').querySelector('span');
  label.textContent = '保存中';
  try {
    archiveStatus();
    await Promise.all(items.map((item) => item.upload));
    if (items.some((item) => !item.source)) throw Error('请先重试保存影像，或移除未能保存的文件。');
    const project = await api('projects', {
      prompt: prompt.value,
      sources: items.map((item) => item.source),
    });
    done(project);
  } catch (e) {
    status(e.message);
    label.textContent = '重新保存';
  } finally {
    saving = false;
    archiveStatus();
    disable(false);
    $('save').disabled = saved;
    $('thumbs').inert = false;
  }
}
$('save').onclick = save;
function resultPath() {
  return '/models/' + current.id + '/' + current.model.id + '/';
}
function displayResult() {
  const r = current.model;
  show('result', true);
  $('build').querySelector('span').textContent = '重新生成';
  $('summary').textContent =
    '主影像 ' +
    (r.source + 1) +
    (r.frame === null ? '' : ' · 第 ' + (r.frame + 1) + ' 帧') +
    ' · ' +
    r.region +
    ' · ' +
    r.used +
    ' / ' +
    r.inspected +
    ' 帧参与建模 · ' +
    r.faces.toLocaleString() +
    ' 个面。' +
    (r.sculpt ? shapeLabel(r) + '，背面为示意造型。' : '深度为估算，背面为人工封底。');
  const f = r.fusion;
  show('fusionInfo', !!f && (r.inspected > 1 || items.length > 1));
  if (f)
    $('fusionInfo').querySelector('span').textContent =
      (!f.enabled
        ? '仅使用参考画面'
        : r.used === 1
          ? '未找到可融合的画面'
          : f.recovered
            ? '多图补回 ' + f.recovered.toLocaleString() + ' 像素'
            : '已融合相对深度') + ' · 查看来源';
  show('reviewModel', !!r.sculpt);
  if (r.sculpt) $('reviewModel').querySelector('img').src = resultPath() + 'views.jpg';
  renderReport(r);
  if (r.plan?.critique) $('report').open = true;
  $('files').replaceChildren();
  for (const [file, label] of [
    ['tissue.blend', '下载 .blend'],
    ['tissue.glb', 'GLB'],
    ['texture.png', '纹理'],
    ['depth.png', '深度图'],
    ...(r.exclusion ? [['mask.png', '选区掩膜']] : []),
    ...(r.fusion?.enabled ? [['sources.png', '纹理来源图']] : []),
    ['result.json', '参数'],
    ...(r.sculpt ? [['views.jpg', '三视图']] : []),
  ]) {
    const a = document.createElement('a');
    a.href = resultPath() + file + '?download';
    a.download = file;
    a.textContent = label;
    $('files').append(a);
  }
}
$('fusionInfo').onclick = () => {
  const { fusion: f, source, frame } = current.model;
  modal('多图融合来源', 'fusion');
  const name = (i, k) => '影像 ' + (i + 1) + (k === null ? '' : ' · 第 ' + (k + 1) + ' 帧');
  add(
    'p',
    name(source, frame) +
      ' 为参考坐标。' +
      (!f.enabled
        ? '已使用单画面方案。'
        : f.recoverable
          ? '候选遮挡区域中补回 ' +
            f.recovered.toLocaleString() +
            ' / ' +
            f.recoverable.toLocaleString() +
            ' 像素（' +
            ((100 * f.recovered) / f.recoverable).toFixed(1) +
            '%）。'
          : '参考选区内未发现需要补回的遮挡。'),
  );
  const pair = add('div', '', 'fusionPair');
  for (const [file, label] of [
    ['before.jpg', '补回前'],
    ['reference.jpg', '融合后'],
    ['sources.png', '纹理来源'],
  ]) {
    const img = document.createElement('img');
    img.src = resultPath() + file;
    img.alt = label;
    const box = document.createElement('figure');
    const caption = document.createElement('figcaption');
    caption.textContent = label;
    box.append(img, caption);
    pair.append(box);
  }
  add(
    'p',
    '灰色为参考画面，彩色为其他画面补回的纹理，黑色不参与建模。像素数按参考图分辨率统计，不能代表精度。',
  );
  for (const v of f.candidates) {
    const contribution = [];
    if (v.pixels) contribution.push('补回 ' + v.pixels.toLocaleString() + ' 像素');
    if (v.depth) contribution.push('参与深度融合');
    const row = add(
      'p',
      name(v.index, v.frame) + ' · ' + (v.reason || contribution.join('，')),
      'sourceRow',
    );
    if (v.color) {
      const swatch = document.createElement('span');
      swatch.style.backgroundColor = v.color;
      row.prepend(swatch);
    }
  }
  add('p', '形变或器械遮挡可能造成错位，请检查边缘与接缝。');
};
function lock(value) {
  building = value;
  for (const id of [
    'history',
    'library',
    'clear',
    'drop',
    'prompt',
    'region',
    'agent',
    'pipeline',
    'launchBlender',
    'openBlender',
    'fusionInfo',
    'build',
    'prev',
    'next',
    'viewModel',
    'reviewModel',
    'outline',
  ])
    $(id).disabled = value;
  $('thumbs').inert = value;
  $('busy').textContent = '正在加载三维预览…';
  show('busy', value);
}
async function previewModel() {
  if (!viewer) {
    status('此浏览器无法显示三维预览，仍可下载模型。');
    return;
  }
  const url = resultPath() + 'tissue.glb';
  if (loaded !== url) {
    await viewer.load(url);
    loaded = url;
  }
  $('preview').replaceChildren();
  for (const id of ['preview', 'mediaTools']) show(id, false);
  for (const id of ['scene', 'hint', 'tools', 'axis']) show(id, true);
  $('vtitle').textContent = '组织表面';
  $('badge').textContent = '估算模型';
  viewer.resize();
  status('点击缩略图可切回原始影像。', true);
}
$('viewModel').onclick = async () => {
  lock(true);
  try {
    await previewModel();
  } catch {
    status('预览失败，可下载模型在 Blender 中查看。');
  } finally {
    lock(false);
  }
};
$('openBlender').onclick = async () => {
  if (!current?.model || building) return;
  lock(true);
  $('busy').textContent = '正在打开 Blender 工程…';
  try {
    const { version } = await api('blender/' + current.id + '/' + current.model.id, {});
    status('工程已在 Blender ' + version + ' 中打开。', true);
  } catch (e) {
    status(e.message);
  } finally {
    lock(false);
  }
};
const stages = {
  archive: '正在归档本次影像…',
  launch: '正在启动 Blender 桌面窗口…',
  starting: 'Blender 已启动，正在准备场景…',
  filter: '正在排除器械、遮挡和设备界面…',
  fusion: '正在对齐各个视角，检查可补回的遮挡区域…',
  depth: '正在估算组织表面并融合相对深度…',
  mesh: '正在创建组织表面网格…',
  material: '正在应用纹理和形态调整…',
  render: '正在渲染并检查三视图…',
  export: '正在保存 Blender 工程和 GLB…',
};
function trackDesktop(projectId) {
  let stopped = false;
  async function pollStage() {
    try {
      const { stage } = await api('progress/' + projectId);
      if (!stopped && stages[stage]) $('busy').textContent = stages[stage];
    } catch {}
    if (!stopped) setTimeout(pollStage, 300);
  }
  pollStage();
  return () => {
    stopped = true;
  };
}
async function build(plan = {}, parent = null) {
  const clickedAt = new Date().toISOString();
  if (!saved) await save();
  if (!current || building) return;
  lock(true);
  status();
  const launchBlender = $('launchBlender').checked;
  $('busy').textContent = launchBlender ? stages.archive : '正在后台建模、渲染并检查三视图…';
  const stop = launchBlender ? trackDesktop(current.id) : () => {};
  try {
    const result = await api('reconstruct/' + current.id, {
      launchBlender,
      clickedAt,
      source: parent?.source ?? selected,
      mode: parent?.mode ?? $('region').value,
      parentId: parent?.id,
      ...plan,
    });
    stop();
    $('busy').textContent = '正在加载三维预览…';
    if (parent) {
      selected = parent.source;
      $('region').value = parent.mode;
      select(selected);
    }
    current.model = result;
    current.archive = result.archive;
    archiveStatus();
    displayResult();
    try {
      await previewModel();
      if (result.desktop?.opened)
        status('已在 Blender ' + result.desktop.version + ' 中完成建模，窗口已保留，可继续编辑。', true);
    } catch {
      status('模型已生成，无法预览时可下载到 Blender 中查看。');
    }
  } catch (e) {
    if (e.archive) {
      current.archive = e.archive;
      archiveStatus();
    }
    status(e.message);
  } finally {
    stop();
    lock(false);
  }
}
$('pipeline').onchange = () => {
  $('pipelineNote').textContent =
    $('pipeline').value === 'vision' ? '确认画面后发送给 ChatGPT · 仅供研究' : '仅本机处理 · 仅供研究';
};
$('build').onclick = () => {
  if (!items.length) return save();
  if ($('pipeline').value === 'local') return build();
  if (!account.connected || !account.sharing) return showAccount();
  return openPlanner(new Date().toISOString());
};
setupReview({ api, build, project: () => current, account: () => account, showAccount });
const openPlanner = setupPlanner({
  api,
  build,
  showAccount,
  async projectForVision() {
    if (!saved) await save();
    if (!current) throw Error($('status').textContent || '请先保存项目');
    return { projectId: current.id, source: selected };
  },
  context() {
    if (!items.length) return null;
    const images = items.filter((item) => item.type.startsWith('image/')).length;
    return {
      request: prompt.value,
      primary: items[selected].type.split('/')[0],
      region: $('region').value,
      images,
      videos: items.length - images,
    };
  },
  account: () => account,
});
window.onbeforeunload = (e) => {
  if (building || saving || pendingImports || unsaved()) {
    e.preventDefault();
    e.returnValue = true;
  }
};

// The user can isolate an ambiguous foreground, including a paused video frame.
// Only the masked canvas is added to the project. The source remains unchanged.
$('trySample').onclick = async () => {
  try {
    const response = await fetch('/sample.webp');
    if (!response.ok) throw Error();
    accept([new File([await response.blob()], '肾脏示意.webp', { type: 'image/webp' })]);
  } catch {
    status('示例影像加载失败');
  }
};
const trace = $('trace'),
  polygon = $('polygon'),
  pen = polygon.getContext('2d');
let points = [],
  snapshot;
function path() {
  pen.beginPath();
  points.forEach(([x, y]) => pen.lineTo(x, y));
  if (points.length > 2) pen.closePath();
}
function drawOutline() {
  pen.clearRect(0, 0, polygon.width, polygon.height);
  pen.drawImage(snapshot, 0, 0);
  $('apply').disabled = points.length < 3;
  $('undo').disabled = !points.length;
  const scale = polygon.width / polygon.getBoundingClientRect().width;
  path();
  pen.lineWidth = 2 * scale;
  pen.strokeStyle = '#48ffdb';
  pen.fillStyle = '#48ffdb25';
  pen.stroke();
  pen.fill();
  for (const [x, y] of points) {
    pen.beginPath();
    pen.arc(x, y, 3.4 * scale, 0, Math.PI * 2);
    pen.fillStyle = '#fff';
    pen.fill();
    pen.stroke();
  }
}
$('outline').onclick = () => {
  if (items.length >= maxCount) {
    status('请至少留出一个影像位置用于勾画结果');
    return;
  }
  const el = $('preview').firstElementChild;
  const w = el?.videoWidth || el?.naturalWidth,
    h = el?.videoHeight || el?.naturalHeight;
  if (!w || !h) {
    status('请等画面加载完成后再勾画');
    return;
  }
  el.pause?.();
  snapshot = document.createElement('canvas');
  const ratio = Math.min(1, 2048 / Math.max(w, h));
  polygon.width = snapshot.width = Math.max(1, Math.round(w * ratio));
  polygon.height = snapshot.height = Math.max(1, Math.round(h * ratio));
  snapshot.getContext('2d').drawImage(el, 0, 0, polygon.width, polygon.height);
  points = [];
  trace.showModal();
  drawOutline();
};
polygon.onclick = (e) => {
  const r = polygon.getBoundingClientRect();
  points.push([
    ((e.clientX - r.left) * polygon.width) / r.width,
    ((e.clientY - r.top) * polygon.height) / r.height,
  ]);
  drawOutline();
};
$('undo').onclick = () => {
  points.pop();
  drawOutline();
};
$('discard').onclick = () => trace.close();
trace.onclose = () => {
  snapshot = null;
  points = [];
};
$('apply').onclick = () => {
  pen.clearRect(0, 0, polygon.width, polygon.height);
  pen.save();
  path();
  pen.clip();
  pen.drawImage(snapshot, 0, 0);
  pen.restore();
  const name = '组织选区-' + (selected + 1) + '.png';
  polygon.toBlob((blob) => {
    if (!blob) {
      status('选区导出失败');
      return;
    }
    $('region').value = 'auto';
    accept([new File([blob], name, { type: 'image/png' })]);
  });
  trace.close();
};
