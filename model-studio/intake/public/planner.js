const $ = (id) => document.getElementById(id);
const effortNames = {
  none: '无',
  minimal: '最低',
  low: '低',
  medium: '中',
  high: '高',
  xhigh: '更高',
  max: '最大',
  ultra: '超高',
  persistent: '持续',
  default: '模型默认',
};
export const effortLabel = (level) =>
  Object.hasOwn(effortNames, level) ? effortNames[level] + ' (' + level + ')' : level;
const originLabel = (plan) =>
  plan.provider === 'chatgpt'
    ? (plan.parentId ? '视觉复核' : plan.vision ? '视觉规划' : '文字规划') +
      ' · ChatGPT · ' +
      plan.model +
      ' · ' +
      effortLabel(plan.effort || 'default')
    : '本地规则';
function visionNotes(container, vision) {
  if (!vision) return;
  line(
    container,
    '已分析 ' +
      vision.count +
      ' 张画面，对齐参考为第 ' +
      vision.anchor +
      ' 张' +
      (vision.frame === null ? '。' : '（视频帧索引 ' + vision.frame + '）。'),
  );
  line(container, vision.observation);
  if (vision.outline?.length) line(container, '视觉方案提供了主体轮廓，完整视野和手工选区优先。');
  if (vision.exclusions?.length)
    line(container, 'ChatGPT 标注了 ' + vision.exclusions.length + ' 个非组织区域。');
}
function line(container, text) {
  const p = document.createElement('p');
  p.textContent = text;
  container.append(p);
}
export function renderReport(result) {
  const { plan, quality } = result;
  $('report').hidden = !plan;
  $('report').open = false;
  if (!plan) return;
  const text = $('reportText');
  text.replaceChildren();
  line(text, originLabel(plan) + ' · 工作流 ' + plan.version);
  if (!plan.parentId) visionNotes(text, plan.vision);
  line(text, plan.labels.join(' · '));
  if (plan.critique) line(text, '上轮复核 · ' + plan.critique);
  if (result.exclusion) {
    const { removedPixels, inputPixels } = result.exclusion;
    line(
      text,
      removedPixels
        ? '过滤与补回后，原选区的 ' +
            ((100 * removedPixels) / inputPixels).toFixed(1) +
            '% 已排除。白色掩膜区域为保留部分。'
        : '未检测到需额外排除的区域，请核对主参考图。',
    );
  }
  if (result.sculpt) {
    const s = result.sculpt;
    line(
      text,
      'Blender 三视图检查 · 渲染 ' +
        s.renders +
        ' 次 · ' +
        (s.scaleCorrection !== 1
          ? '前后方向缩放至 ' + Math.round(s.scaleCorrection * 100) + '%'
          : '保留初始比例'),
    );
  }
  const labels = {
    closed: '封闭网格',
    positiveVolume: '网格朝向',
    uv: 'UV',
    packedTexture: '内嵌贴图',
    linkedMaterial: '材质连接',
  };
  if (quality) {
    const keys = Object.keys(labels).filter((key) => quality.checks[key]);
    line(text, '已通过 ' + keys.map((key) => labels[key]).join('、') + ' 检查。');
    for (const warning of quality.warnings) line(text, warning);
    $('report').open = quality.warnings.length > 0;
  }
  for (const note of plan.review) line(text, note);
}

export function setupPlanner({ api, context, account, showAccount, build, projectForVision }) {
  const dialog = $('planner');
  const model = $('modelChoice'),
    effort = $('effortChoice'),
    mode = $('inputMode');
  const gallery = $('visionGallery'),
    consent = $('imageConsent');
  const show = (id, visible) => ($(id).hidden = !visible);
  const status = (text) => {
    $('planStatus').textContent = text;
  };
  let controller;
  $('endPlan').onclick = () => dialog.close();
  dialog.onclose = () => {
    controller?.abort();
    gallery.replaceChildren();
    consent.checked = false;
  };
  $('agent').onclick = () => openPlanner();
  return openPlanner;
  async function openPlanner(clickedAt) {
    const automatic = Boolean(clickedAt);
    const desktop = $('launchBlender').checked;
    const destination = desktop ? '启动 Blender 建模' : '在后台建模';
    $('planTitle').textContent = automatic ? '确认发送给 ChatGPT 的画面' : '智能体建模方案';
    mode.closest('label').hidden = automatic;

    controller = new AbortController();
    gallery.replaceChildren();
    consent.checked = false;
    const { signal } = controller;
    const input = context();
    const call = (name, body) => api('agent/' + name, body, signal);
    const { connected, sharing, active: profile } = account();
    const prefKey = 'surgclear-model-' + profile;
    let preferences = {};
    try {
      preferences = JSON.parse(localStorage.getItem(prefKey)) || {};
    } catch {}
    let local,
      visual,
      ticket,
      models = [],
      busy = false;
    const selected = () => models.find((m) => m.slug === model.value);
    const vision = () => mode.value === 'vision';
    const remember = () => {
      preferences = {
        model: model.value,
        efforts: { ...preferences.efforts, [model.value]: effort.value },
      };
      try {
        localStorage.setItem(prefKey, JSON.stringify(preferences));
      } catch {}
    };
    function lock(value) {
      busy = value;
      for (const id of [
        'executePlan',
        'loadModels',
        'modelChoice',
        'inputMode',
        'prepareVision',
        'imageConsent',
      ])
        $(id).disabled = value;
      effort.disabled = value || effort.options.length <= 1;
      $('sendPlan').disabled = value || !selected() || (vision() && (!visual || !consent.checked));
    }
    function messages(preview) {
      $('instructions').textContent = preview.instructions;
      $('userInput').textContent = preview.input;
      show('messages', true);
    }
    function showPlan(plan) {
      $('planOrigin').textContent = originLabel(plan) + ' · 工作流 ' + plan.version;
      $('planParams').replaceChildren();
      for (const label of plan.labels) {
        const item = document.createElement('span');
        item.textContent = label;
        $('planParams').append(item);
      }
      $('planReview').replaceChildren();
      visionNotes($('planReview'), plan.vision);
      for (const note of plan.review) line($('planReview'), note);
      show('planCard', true);
      show('executePlan', !!input);
      $('executePlan').textContent =
        plan.provider === 'chatgpt' ? '采用 ChatGPT 方案并生成' : '采用本地方案并生成';
    }
    function updateInput() {
      consent.checked = false;
      status('');
      show('visionControls', vision());
      show('consentRow', vision() && !!visual);
      show('sendPlan', !vision() || !!visual);
      messages(vision() && visual ? visual : local);
      $('sendNotice').textContent =
        '发送时会向 OpenAI 提交提示词、建模要求、影像类型、数量及范围' +
        (vision() ? '和预览中的图片，不发送原视频或音频。' : '，不包含影像。') +
        '会使用订阅额度。';
      $('sendPlan').textContent = automatic
        ? '发送 ' + (visual?.frames.length || 0) + ' 张画面，分析后' + destination
        : vision()
          ? '发送 ' + (visual?.frames.length || 0) + ' 张画面并规划'
          : '发送文字并规划';
      lock(busy);
    }
    function updateModel() {
      const choice = selected();
      const levels = choice.efforts || [];
      effort.replaceChildren(
        new Option(
          '模型默认' + (choice.defaultEffort ? ' · ' + effortLabel(choice.defaultEffort) : ''),
          '',
        ),
        ...levels.map((level) => new Option(effortLabel(level), level)),
      );
      const preferred = preferences.efforts?.[model.value];
      if (levels.includes(preferred)) effort.value = preferred;
      $('effortHint').textContent = levels.length
        ? '推理强度越高，等待时间和订阅用量可能越多。'
        : '此模型未提供可选推理档位，将使用模型默认设置。';
      mode.options[0].disabled = !choice.supportsImages;
      mode.value = choice.supportsImages ? 'vision' : 'text';
      updateInput();
    }
    lock(false);
    status('正在读取本地工作流…');
    for (const id of ['messages', 'planCard', 'cloud', 'cloudControls', 'cloudInput']) show(id, false);
    $('messages').open = false;
    $('prepareVision').textContent = '在本机提取预览';
    $('planIntro').textContent = automatic
      ? '请核对画面和建模要求。确认发送后，ChatGPT 会分析影像、选择参考帧并制定方案，随后自动' +
        destination +
        '。'
      : input
        ? '用 ChatGPT 分析画面并制定方案，确认后由本机 Blender 执行。也可直接采用下方本地规则。'
        : '可以预选模型和推理强度。导入影像后再分析画面。';
    dialog.showModal();
    dialog.scrollTop = 0;
    try {
      local = await call(
        'preview',
        input || {
          request: $('prompt').value,
          primary: 'image',
          images: 1,
          videos: 0,
          region: $('region').value,
        },
      );
      if (signal.aborted) return;
      if (!automatic) showPlan(local.local);
      messages(local);
      status('');
    } catch (e) {
      if (!signal.aborted) status(e.message);
      return;
    }
    $('executePlan').onclick = () => {
      if (JSON.stringify(input) !== JSON.stringify(context()))
        return status('影像或要求已改变，请重新打开方案。');
      dialog.close();
      build({ ticket, previewId: ticket && vision() ? visual.previewId : local.previewId });
    };
    show('cloud', true);
    show('loadModels', true);
    $('accountInfo').textContent =
      connected && sharing ? '正在读取可用模型，不发送项目内容。' : '请先登录并授权使用 ChatGPT 订阅。';
    $('loadModels').textContent = connected && sharing ? '重新读取可用模型' : '登录或管理授权';
    model.onchange = () => {
      updateModel();
      remember();
    };
    effort.onchange = remember;
    mode.onchange = updateInput;
    consent.onchange = () => lock(busy);
    $('loadModels').onclick = async () => {
      if (!connected || !sharing) {
        dialog.close();
        showAccount();
        return;
      }
      show('loadModels', false);
      status('');
      try {
        const result = await call('models', { profile });
        if (signal.aborted) return;
        models = automatic ? result.models.filter((m) => m.supportsImages) : result.models;
        if (automatic && !models.length) throw Error('当前账号没有支持图片的模型，无法进行视觉建模。');
        if (!models.length) throw Error('该账号暂时没有可用模型。');
        model.replaceChildren(...models.map((m) => new Option(m.displayName, m.slug)));
        if (models.some((m) => m.slug === preferences.model)) model.value = preferences.model;
        updateModel();
        $('accountInfo').textContent = '模型和强度选择会在本机按账号记住。';
        show('cloudControls', true);
        show('cloudInput', !!input);
        if (automatic) await $('prepareVision').onclick();
      } catch (e) {
        if (!signal.aborted) {
          $('accountInfo').textContent = '模型列表暂不可用。';
          show('loadModels', true);
          status(e.message);
        }
      }
    };
    $('prepareVision').onclick = async () => {
      visual = undefined;
      gallery.replaceChildren();
      updateInput();
      lock(true);
      status('正在本机提取画面，尚未发送给 ChatGPT…');
      try {
        const project = await projectForVision();
        if (signal.aborted) return;
        visual = await call('vision', { ...project, region: input.region });
        if (signal.aborted) return;
        gallery.replaceChildren();
        visual.frames.forEach(({ url, index, frame }, i) => {
          const fig = document.createElement('figure');
          const img = document.createElement('img');
          img.src = url;
          img.alt = '待发送画面 ' + (i + 1);
          const caption = document.createElement('figcaption');
          caption.textContent =
            i +
            1 +
            ' · ' +
            (index === project.source ? '主' : '辅助') +
            '影像 ' +
            (index + 1) +
            (frame === null ? '' : ' · 帧 ' + frame);
          fig.append(img, caption);
          gallery.append(fig);
        });
        updateInput();
        status('');
        $('prepareVision').textContent = '重新提取预览';
        gallery.scrollIntoView({ block: 'nearest' });
      } catch (e) {
        if (!signal.aborted) status(e.message);
      } finally {
        if (!signal.aborted) lock(false);
      }
    };
    $('sendPlan').onclick = async () => {
      if (busy || !input || (vision() && (!visual || !consent.checked))) return;
      lock(true);
      status(
        selected().displayName +
          (automatic
            ? ' 正在分析画面，返回方案后将自动' + destination + '…'
            : ' 正在规划，请等待返回方案…'),
      );
      $('planStatus').scrollIntoView({ block: 'nearest' });
      try {
        const result = await call('plan', {
          context: input,
          previewId: vision() ? visual.previewId : local.previewId,
          model: model.value,
          effort: effort.value || undefined,
          profile,
          consent: true,
          imageConsent: vision(),
        });
        if (signal.aborted) return;
        ticket = result.ticket;
        if (automatic) {
          if (!ticket || !result.plan.vision) throw Error('未获得有效的视觉建模方案。');
          if (JSON.stringify(input) !== JSON.stringify(context()))
            throw Error('影像或要求已改变，请重新生成。');
          dialog.close();
          return build({ ticket, previewId: visual.previewId, clickedAt });
        }
        showPlan(result.plan);
        show('cloudControls', false);
        $('accountInfo').textContent = '请核对下方方案。采用后在本机生成，无需再次发送。';
        dialog.scrollTop = 0;
        status('');
      } catch (e) {
        if (!signal.aborted) status(e.message);
      } finally {
        if (!signal.aborted) lock(false);
      }
    };
    if (connected && sharing) await $('loadModels').onclick();
  }
}
