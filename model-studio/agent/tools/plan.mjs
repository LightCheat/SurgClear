// Resolve a closed set of parameters. The model never supplies executable text or paths.
const fields = {
  mesh: ['standard', 'fine'],
  relief: ['natural', 'soft', 'strong'],
  finish: ['natural', 'matte', 'moist'],
  views: ['single', 'aligned'],
};
const reviews = ['boundary', 'frame', 'depth', 'glare', 'scope'];
export class PlanError extends Error {}

export function checkWorkflow(config) {
  if (
    !config ||
    typeof config.version !== 'string' ||
    !config.version ||
    !reviews.every((k) => typeof config.review?.[k] === 'string' && config.review[k].trim())
  )
    throw new PlanError('请检查工作流版本及复核说明。');
  for (const [key, names] of Object.entries(fields)) {
    if (!names.includes(config.defaults?.[key])) throw new PlanError('工作流默认参数无效。');
    for (const name of names) {
      const preset = config.presets?.[key]?.[name];
      const n = preset?.value;
      const valid =
        key === 'mesh' || key === 'views'
          ? typeof n === 'boolean'
          : Number.isFinite(n) && n >= 0.05 && n <= (key === 'relief' ? 0.65 : 1);
      if (
        !valid ||
        !Array.isArray(preset.words) ||
        preset.words.some((w) => typeof w !== 'string' || !w.trim()) ||
        typeof preset.label !== 'string' ||
        !preset.label.trim()
      )
        throw new PlanError('请检查工作流中的 ' + key + '.' + name + ' 配置。');
    }
  }
}
export function contract(config, visual = false) {
  return [
    '# 返回格式',
    '只返回一个 JSON 对象，严格包含以下字段，不加 Markdown 或其他字段。',
    ...Object.entries(fields).map(
      ([key, values]) => key + ' 取值 ' + values.join(' / ') + '，默认 ' + config.defaults[key] + '。',
    ),
    'review 是只包含以下标记的数组，可为空。' + reviews.join(' / ') + '。',
    ...(visual
      ? [
          'operations 是本次造型操作数组，可为空，不需要调整时使用空数组。',
          'anchor 是所选主画面在附件中的编号，从 1 开始，必须是 primary 为 true 的画面。',
          'outline 为单个主体的可见轮廓，形式为 [[x,y], ...]，按边界顺序给出 3 至 48 个点，坐标系与 exclusions 相同。无明确主体时使用 []。',
          'exclusions 是 0 至 12 个排除多边形的数组。每个多边形由 3 至 24 个按边界顺序排列的 [x,y] 点组成。左上角 [0,0]，右下角 [1,1]，分别除以图宽和图高。仅使用 anchor 对应整张附图的归一化坐标。例 [[[0,0.95],[1,0.95],[1,1],[0,1]]] 只排除底部 5% 的设备栏。不可直接套用示例。',
          'observation 为 1 至 180 字的中文短句，说明画面可见特征和选帧、参数选择的依据。避免诊断、个人信息和对不可见部分的判断。',
        ]
      : []),
    '格式示例 ' +
      JSON.stringify({
        ...config.defaults,
        review: [],
        ...(visual
          ? {
              operations: [],
              anchor: 1,
              outline: [],
              exclusions: [],
              observation: '仅描述可见特征及对参数的影响',
            }
          : {}),
      }),
  ].join('\n');
}

export function contextOf(input) {
  const { request, primary, images, videos, region } = input || {};
  if (
    typeof request !== 'string' ||
    request.length > 500 ||
    !['image', 'video'].includes(primary) ||
    ![images, videos].every((n) => Number.isInteger(n) && n >= 0) ||
    images + videos > 20 ||
    !(primary === 'image' ? images : videos) ||
    !['auto', 'full'].includes(region)
  )
    throw new PlanError('请选择主影像和建模范围。');
  return { request: request.trim(), primary, images, videos, region };
}

export function localChoices(config, ctx) {
  const selection = { ...config.defaults, review: [] };
  for (const [key, names] of Object.entries(fields)) {
    for (const name of names) {
      const match = config.presets[key][name].words.some((word) => {
        let offset = -1;
        while ((offset = ctx.request.indexOf(word, offset + 1)) >= 0) {
          if (!/(不需要|无需|不要|不用|避免|不|禁用|取消)$/.test(ctx.request.slice(0, offset)))
            return true;
        }
        return false;
      });
      if (match) {
        selection[key] = name;
        break;
      }
    }
  }
  if (/遮挡|器械|边界不清/.test(ctx.request)) selection.review.push('boundary');
  if (/反光|过曝/.test(ctx.request)) selection.review.push('glare');
  if (/测量|真实尺寸|仿真|真实厚度|内部结构/.test(ctx.request)) selection.review.push('scope');
  return selection;
}

export function resolvePlan(config, ctx, raw) {
  if (
    !raw ||
    typeof raw !== 'object' ||
    Object.keys(raw).length !== 5 ||
    !Object.entries(fields).every(([k, values]) => values.includes(raw[k])) ||
    !Array.isArray(raw.review) ||
    raw.review.length > reviews.length ||
    raw.review.some((v) => !reviews.includes(v))
  ) {
    throw new PlanError('方案格式无效，未执行任何建模操作。请重试或使用本地方案。');
  }
  const choices = { ...raw };
  // A model's choice of anchor is independent of which files enter registration.
  if (!ctx.videos && ctx.images === 1) choices.views = 'single';
  else if (ctx.videos + ctx.images > 1) {
    const requested = ctx.request.replace(
      /(?:不要|并非|不用|不想|不是|避免)(?:仅|只)(?:用|使用|根据)?主(?:图|画面|影像)/g,
      '',
    );
    const single =
      /(?:仅|只)(?:用|使用|根据)?主(?:图|画面|影像)|(?:仅|只)(?:用|使用)?(?:单帧|一张图)|(?:不要|禁用|不进行|关闭)融合|(?:^|[，。 、])单帧(?:$|[，。 、])/.test(
        requested,
      );
    choices.views = single ? 'single' : 'aligned';
  }
  const flags = new Set(raw.review);
  if (ctx.primary === 'video') flags.add('frame');
  if (choices.relief === 'strong') flags.add('depth');
  const preset = (key) => config.presets[key][choices[key]];
  return {
    labels: Object.keys(fields).map((key) => preset(key).label),
    review: [...flags].map((code) => config.review[code]),
    parameters: {
      detail: preset('mesh').value,
      amplitude: preset('relief').value,
      roughness: preset('finish').value,
      fusion: preset('views').value,
    },
  };
}
