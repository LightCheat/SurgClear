import { maxCount, maxTotal, sizeLabel } from './formats.js';

function element(parent, tag, label = '', cls = '') {
  const el = document.createElement(tag);
  el.className = cls;
  el.textContent = label;
  parent.append(el);
  return el;
}

function groupsFor(records) {
  const groups = new Map();
  const archived = new Set(
    records.filter((r) => r.kind === 'generation').flatMap((r) => r.files.map((f) => f.origin)),
  );
  for (const record of records) {
    const { id, kind, files } = record;
    const date = new Date(record.created).toLocaleString('zh-CN', {
      timeZone: 'Asia/Shanghai',
      hour12: false,
    });
    const [day, time] = date.split(' ');
    const generated = kind === 'generation';
    const title = generated
      ? '生成记录 · ' + date
      : (kind === 'staged' ? '已暂存 · ' : '早期导入 · ') + day;
    const key = generated ? id : title;
    files.forEach((file, index) => {
      const origin = file.origin || id + '/' + index;
      if (kind === 'staged' && archived.has(origin)) return;
      if (!groups.has(key)) groups.set(key, { title, files: [] });
      groups
        .get(key)
        .files.push({
          ...file,
          origin,
          time,
          source: { id, index },
          batchSize: files.length,
          url: '/media/imports/' + id + '/' + index,
        });
    });
  }
  return [...groups.values()];
}

export function mediaLibrary(container, records, items, append) {
  const groups = groupsFor(records);
  const existing = new Set(items.map((item) => item.origin));
  const selected = new Map();
  const initialSize = items.reduce((sum, file) => sum + file.size, 0);
  const filters = element(container, 'div', '', 'mediaFilters');
  const list = element(container, 'div', '', 'mediaList');
  // Avoid starting every historical video when the library opens.
  const lazyVideos = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue;
        const video = entry.target;
        video.src = video.dataset.url;
        lazyVideos.unobserve(video);
      }
    },
    { root: list, rootMargin: '200px' },
  );
  container.closest('dialog').addEventListener('close', () => lazyVideos.disconnect(), { once: true });
  const footer = element(container, 'div', '', 'mediaFooter');
  const message = element(footer, 'span');
  message.role = 'status';
  const confirm = element(footer, 'button', '添加所选', 'primary');
  confirm.onclick = () => append([...selected.values()]);

  function sync() {
    const count = selected.size;
    const total = [...selected.values()].reduce((sum, file) => sum + file.size, initialSize);
    const error =
      items.length + count > maxCount
        ? '添加后将超过 20 个文件'
        : total > maxTotal
          ? '添加后将超过 1 GB'
          : '';
    message.textContent =
      error || (count ? '已选 ' + count + ' 项 · 合计 ' + sizeLabel(total) : '可跨组选择，保留当前影像');
    message.classList.toggle('warning', !!error);
    confirm.disabled = !count || !!error;
    for (const box of list.querySelectorAll('input'))
      box.checked = existing.has(box.value) || selected.has(box.value);
    for (const toggle of list.querySelectorAll('.selectGroup')) toggle.refresh();
  }
  function render(type) {
    lazyVideos.disconnect();
    list.replaceChildren();
    for (const tab of filters.children) tab.setAttribute('aria-pressed', tab.value === type);
    for (const group of groups) {
      const files = group.files.filter((file) => file.type.startsWith(type));
      if (!files.length) continue;
      const section = element(list, 'section');
      const header = element(section, 'div', '', 'heading');
      element(header, 'strong', group.title);
      const available = files.filter((file) => !existing.has(file.origin));
      const toggle = element(header, 'button', '', 'selectGroup');
      const all = () => available.every((f) => selected.has(f.origin));
      toggle.refresh = () => {
        toggle.disabled = !available.length;
        toggle.textContent = !available.length ? '已添加' : all() ? '取消全选' : '全选本组';
      };
      toggle.onclick = () => {
        const remove = all();
        for (const file of available) {
          if (remove) selected.delete(file.origin);
          else selected.set(file.origin, file);
        }
        sync();
      };
      const grid = element(section, 'div', '', 'mediaGrid');
      for (const file of files) {
        const label = element(grid, 'label');
        label.title = file.name;
        const video = file.type.startsWith('video/');
        const preview = element(label, video ? 'video' : 'img');
        if (video) {
          preview.muted = true;
          preview.preload = 'metadata';
          preview.playsInline = true;
          preview.dataset.url = file.url;
          lazyVideos.observe(preview);
        } else {
          preview.loading = 'lazy';
          preview.alt = '';
          preview.src = file.url;
        }
        const box = element(label, 'input');
        box.type = 'checkbox';
        box.value = file.origin;
        box.disabled = existing.has(file.origin);
        box.ariaLabel = file.name;
        box.onchange = () => {
          if (box.checked) selected.set(file.origin, file);
          else selected.delete(file.origin);
          sync();
        };
        element(label, 'span', file.name);
        element(label, 'small', (box.disabled ? '已添加' : video ? '视频' : '图片') + ' · ' + file.time);
      }
    }
    if (!list.children.length) element(list, 'p', '暂无匹配的影像。');
    list.scrollTop = 0;
    sync();
  }

  for (const [label, type] of [
    ['全部', ''],
    ['图片', 'image/'],
    ['视频', 'video/'],
  ]) {
    const tab = element(filters, 'button', label);
    tab.value = type;
    tab.onclick = () => render(type);
  }
  render('');
}
