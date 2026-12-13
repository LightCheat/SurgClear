import { effortLabel } from './planner.js';

const $ = (id) => document.getElementById(id);
export function shapeLabel(model) {
  return { rounded: '圆润示意体', sheet: '随形薄片', surface: '表面封底' }[model.sculpt.shape];
}

export function setupReview({ api, build, project, account, showAccount }) {
  const dialog = $('reviewDialog');
  const model = $('reviewChoice'),
    effort = $('reviewEffort'),
    consent = $('reviewConsent');
  const status = (message) => {
    $('reviewStatus').textContent = message;
  };
  const close = () => dialog.close();
  $('closeReview').onclick = close;
  $('reviewModel').onclick = async () => {
    const { id: projectId, model: parent } = project();
    const { source, mode: region, id: modelId, plan, sculpt } = parent;
    const { active: profile, connected, sharing } = account();
    const controller = new AbortController();
    const signal = controller.signal;
    dialog.onclose = () => {
      controller.abort();
      for (const name of ['reviewSource', 'reviewViews', 'previousViews'])
        $(name).removeAttribute('src');
      $('reviewRequest').textContent = '';
    };
    const call = (name, data) => api('agent/' + name, data, signal);
    $('reviewBody').hidden = true;
    $('reviewCloud').hidden = true;
    $('retryReview').hidden = true;
    $('reviewTitle').textContent = '三视图与模型修正 · 第 ' + ((plan.round || 0) + 1) + ' 版';
    $('reviewInfo').textContent =
      shapeLabel(parent) +
      ' · 侧视宽度约为正面最长边的 ' +
      Math.round(100 * sculpt.sideRatio) +
      '%。背面和比例均为视觉示意。';
    $('reviewComment').textContent = plan.critique || '';
    $('reviewComment').hidden = !plan.critique;
    $('previousPanel').hidden = !plan.parentId;
    $('previousPanel').open = false;
    if (plan.parentId) {
      const previous = '/models/' + projectId + '/' + plan.parentId + '/';
      $('previousViews').src = previous + 'views.jpg';
      $('previousBlend').href = previous + 'tissue.blend?download';
    }
    $('reviewRequest').parentElement.open = false;
    consent.checked = false;
    let busy = false;
    function lock(value) {
      busy = value;
      for (const id of ['applyLocal', 'editTool', 'reviewChoice', 'reviewConsent', 'retryReview'])
        $(id).disabled = value;
      effort.disabled = value || effort.options.length < 2;
      $('sendReview').disabled = value || !consent.checked;
    }
    status('正在读取本机渲染…');
    dialog.showModal();
    dialog.scrollTop = 0;
    let preview;
    try {
      preview = await call('review', { projectId, modelId, source, region });
      if (signal.aborted) return;
      $('reviewSource').src = preview.frames[0].url;
      $('reviewViews').src = preview.frames[1].url;
      $('reviewRequest').textContent = preview.instructions + '\n\n' + preview.input;
      $('reviewBody').hidden = false;
      lock(false);
      status('');
    } catch (e) {
      if (!signal.aborted) status(e.message);
      return;
    }

    async function revise(cloud) {
      if (busy || (cloud && !consent.checked)) return;
      lock(true);
      status(cloud ? '正在对照参考图检查三视图…' : '正在准备本机调整…');
      try {
        const previewId = preview.previewId;
        const result = cloud
          ? await call('plan', {
              context: {
                request: project().prompt,
                primary: project().files[source].type.split('/')[0],
                region,
                images: project().files.filter((f) => f.type.startsWith('image/')).length,
                videos: project().files.filter((f) => f.type.startsWith('video/')).length,
              },
              model: model.value,
              effort: effort.value || undefined,
              profile,
              previewId,
              consent: true,
              imageConsent: true,
            })
          : await call('adjust', { previewId, tool: $('editTool').value });
        if (signal.aborted) return;
        if (result.accepted) {
          status('保留当前版本。' + result.comment);
          return;
        }
        close();
        await build({ ticket: result.ticket, previewId }, parent);
      } catch (e) {
        if (!signal.aborted) status(e.message);
      } finally {
        consent.checked = false;
        if (!signal.aborted) lock(false);
      }
    }
    $('applyLocal').onclick = () => revise(false);
    $('sendReview').onclick = () => revise(true);
    consent.onchange = () => lock(busy);
    const retry = $('retryReview');
    if (!connected || !sharing) {
      retry.hidden = false;
      retry.textContent = '登录或授权 ChatGPT';
      retry.onclick = () => {
        close();
        showAccount();
      };
      return;
    }
    retry.textContent = '重新读取可用模型';
    retry.onclick = async () => {
      retry.hidden = true;
      status('正在读取可用模型…');
      try {
        const options = (await call('models', { profile })).models.filter((m) => m.supportsImages);
        if (signal.aborted || busy) return;
        if (!options.length) throw Error('账号暂无可用的视觉模型。');
        let pref = {};
        try {
          pref = JSON.parse(localStorage.getItem('surgclear-model-' + profile)) || {};
        } catch {}
        model.replaceChildren(...options.map((m) => new Option(m.displayName, m.slug)));
        const previous = plan.model || pref.model;
        if (options.some((m) => m.slug === previous)) model.value = previous;
        model.onchange = () => {
          const m = options.find((m) => m.slug === model.value);
          const levels = m.efforts || [];
          effort.replaceChildren(
            new Option('模型默认', ''),
            ...levels.map((level) => new Option(effortLabel(level), level)),
          );
          const old = m.slug === plan.model ? plan.effort : pref.efforts?.[m.slug];
          if (levels.includes(old)) effort.value = old;
          consent.checked = false;
          lock(false);
        };
        model.onchange();
        $('reviewCloud').hidden = false;
        status('');
      } catch (e) {
        if (!signal.aborted) {
          retry.hidden = false;
          status(e.message);
        }
      }
    };
    await retry.onclick();
  };
}
