import { PlanError } from './plan.mjs';

const names = {
  rounded: '圆润示意体',
  sheet: '随形薄片',
  surface: '表面封底',
  fuller: '增加饱满度',
  thinner: '减小饱满度',
  smooth: '柔化起伏',
  inflate: '局部隆起',
  press: '局部压低',
  polish: '局部平滑',
  matte: '降低光泽',
  moist: '增加光泽',
};
const brushes = ['inflate', 'press', 'polish'];

export const operationGuide = [
  'operations 是最多 6 个造型操作的数组。只允许下列格式，不提供命令或路径。',
  '全局操作只含 tool，如 {"tool":"rounded"}。造型三选一：rounded 适用于有独立轮廓的圆润示意体，sheet 适用于薄片，surface 保留可见表面和简单封底。完整视野不得使用 rounded。',
  '其余操作为 fuller 增加饱满度、thinner 减小饱满度、smooth 柔化全局起伏、matte 降低光泽、moist 增加光泽。避免相互冲突或重复的操作。',
  '局部笔刷使用 {"tool":"polish","x":0.5,"y":0.5,"radius":0.12}。tool 只能是 inflate 局部隆起、press 局部压低或 polish 局部平滑。x 和 y 是主参考图从左上角起算的宽高比例，范围 0 到 1，半径范围 0.03 到 0.45。仅处理轮廓内部的可见区域，不得虚构结构。',
].join('\n');

export function operationsOf(value) {
  if (!Array.isArray(value) || value.length > 6) throw new PlanError('每轮最多使用 6 个造型操作。');
  const seen = new Set();
  return value.map((op) => {
    if (!op || typeof op.tool !== 'string' || !Object.hasOwn(names, op.tool))
      throw new PlanError('方案含未知造型操作。');
    const tool = op.tool;
    if (brushes.includes(tool)) {
      const { x, y, radius } = op;
      if (
        Object.keys(op).length !== 4 ||
        ![x, y, radius].every(Number.isFinite) ||
        x < 0 ||
        x > 1 ||
        y < 0 ||
        y > 1 ||
        radius < 0.03 ||
        radius > 0.45
      )
        throw new PlanError('局部操作的坐标或半径无效。');
      return { tool, x, y, radius };
    }
    const group =
      [
        ['sheet', 'rounded', 'surface'],
        ['thinner', 'fuller'],
        ['matte', 'moist'],
      ].find((g) => g.includes(tool))?.[0] || tool;
    if (Object.keys(op).length !== 1 || seen.has(group))
      throw new PlanError('造型操作重复、冲突或包含多余参数。');
    seen.add(group);
    return { tool };
  });
}

export function localOperations(request) {
  const result = [];
  for (const [pattern, tool] of [
    [/薄片|薄膜/, 'sheet'],
    [/圆润|饱满|立体造型/, 'rounded'],
    [/平底|表面封底/, 'surface'],
  ]) {
    if (
      pattern.test(
        request.replace(
          /(?:不要|避免|无需|不用|不需要|不)(?:薄片|薄膜|圆润|饱满|立体造型|平底|表面封底)/g,
          '',
        ),
      )
    ) {
      result.push({ tool });
      break;
    }
  }
  if (
    /柔化起伏|整体平滑/.test(
      request.replace(/(?:不要|避免|无需|不用|不需要|不)(?:柔化起伏|整体平滑)/g, ''),
    )
  )
    result.push({ tool: 'smooth' });
  return result;
}

export function edited(base, changes, parent) {
  const operations = [...(base.operations || []), ...changes];
  const parameters = { ...base.parameters };
  const labels = base.labels.slice(0, 4);
  for (const { tool } of changes) {
    if (tool === 'matte' || tool === 'moist') {
      parameters.roughness = tool === 'moist' ? 0.27 : 0.75;
      labels[2] = names[tool];
    }
  }
  const applied = changes
    .filter((op) => !['matte', 'moist'].includes(op.tool))
    .map(
      (op) =>
        names[op.tool] +
        (brushes.includes(op.tool)
          ? ' (' + Math.round(op.x * 100) + '%, ' + Math.round(op.y * 100) + '%)'
          : ''),
    );
  return {
    ...base,
    parameters,
    operations,
    labels: [...labels, ...applied],
    ...(parent ? { parentId: parent.id, round: (parent.plan.round || 0) + 1 } : {}),
  };
}

export function critique(raw, previous) {
  if (
    !raw ||
    Object.keys(raw).length !== 3 ||
    !['accept', 'revise'].includes(raw.decision) ||
    typeof raw.comment !== 'string' ||
    !raw.comment.trim() ||
    raw.comment.length > 240
  )
    throw new PlanError('渲染复核结果格式无效，已保留当前版本。');
  const changes = operationsOf(raw.operations);
  if ((raw.decision === 'accept') !== (changes.length === 0))
    throw new PlanError('复核意见与操作不一致，已保留当前版本。');
  if (
    changes.some((op) => op.tool === 'rounded') &&
    ['保留完整视野', '完整视野', '背景复杂，保留完整视野'].includes(previous.region)
  )
    throw new PlanError('请先在主影像中勾画独立轮廓，再尝试圆润造型。');
  return { changes, comment: raw.comment.trim() };
}
