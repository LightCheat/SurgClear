import { readFile } from 'node:fs/promises';
import { createHash, randomUUID } from 'node:crypto';
import {
  checkWorkflow,
  contract,
  contextOf,
  localChoices,
  resolvePlan,
  PlanError,
} from './tools/plan.mjs';
import { operationGuide, localOperations, operationsOf, edited, critique } from './tools/sculpt.mjs';
export { PlanError };
const root = new URL('./', import.meta.url);
const names = ['system', 'tissue_analysis', 'geometry', 'texture', 'blender', 'evaluation'];
const digest = (value) => createHash('sha256').update(JSON.stringify(value)).digest('hex');

// Reload prompts for every plan. Bind a cloud request to the exact preview approved in the UI.
export async function workflow(base = root) {
  try {
    const cfg = JSON.parse(await readFile(new URL('workflows/surface.json', base), 'utf8'));
    checkWorkflow(cfg);
    if (
      !Array.isArray(cfg.instructions) ||
      cfg.instructions.length !== names.length ||
      cfg.instructions[0] !== 'system' ||
      !names.every((n) => cfg.instructions.includes(n))
    )
      throw new PlanError('请检查工作流提示词顺序和文件名。');
    const parts = await Promise.all(
      [...cfg.instructions, 'user'].map(async (key) => {
        const text = (await readFile(new URL('prompts/' + key + '.md', base), 'utf8')).trim();
        if (!text || text.length > 12000)
          throw new PlanError('提示词文件为空或过长，请检查 ' + key + '.md。');
        return text;
      }),
    );
    const template = parts.pop();
    const instructions = [...parts, contract(cfg)].join('\n\n');
    const reviewInstructions =
      (await readFile(new URL('prompts/refine.md', base), 'utf8')).trim() + '\n\n' + operationGuide;
    const visualInstructions = [...parts, operationGuide, contract(cfg, true)].join('\n\n');
    return {
      cfg,
      instructions,
      visualInstructions,
      reviewInstructions,
      template,
      revision: digest([cfg, instructions, template, visualInstructions, reviewInstructions]),
    };
  } catch (e) {
    if (e instanceof PlanError) throw e;
    throw new PlanError('无法读取智能体提示词或工作流，请检查 agent 目录下的 Markdown 和 JSON 文件。');
  }
}

function prepare(flow, data) {
  const context = contextOf(data);
  const { cfg, template, instructions, revision } = flow;
  const input = template + '\n\n' + JSON.stringify(context, null, 2);
  const local = {
    provider: 'local',
    revision,
    version: cfg.version,
    ...edited(resolvePlan(cfg, context, localChoices(cfg, context)), localOperations(context.request)),
  };
  return { instructions, input, context, local, previewId: digest([revision, input]) };
}

async function authorized(account, profile) {
  const state = await account.state();
  if (state.pending || !state.connected || !profile || state.active !== profile)
    throw new PlanError('请先确认当前 ChatGPT 账号，再打开智能体方案。');
  if (!state.sharing) throw new PlanError('请在账号菜单中授权使用 ChatGPT 订阅。');
}
const messages = {
  subscription_sharing_usage_limit_exceeded: '订阅用量已达上限，请管理用量或选择本地方案。',
  subscription_sharing_user_not_eligible: '该账号暂不支持订阅规划，可使用本地方案。',
  sign_in_required: '请重新登录 ChatGPT。',
  sharing_not_enabled: '请先授权使用 ChatGPT 订阅。',
  network_error: '无法连接 ChatGPT，请检查网络或使用本地方案。',
  cancelled: '已停止规划。',
  invalid_request: '当前请求未被接受，请检查图片输入和推理强度，或选择模型默认档位后重试。',
  stream_interrupted: '规划响应中断，未采用不完整的参数。',
};

function projectContext(project, source, region) {
  const images = project.files.filter((f) => f.type.startsWith('image/')).length;
  return {
    request: project.prompt,
    primary: project.files[source].type.split('/')[0],
    region,
    images,
    videos: project.files.length - images,
  };
}

function validPolygon(poly, limit) {
  if (
    !Array.isArray(poly) ||
    poly.length < 3 ||
    poly.length > limit ||
    !poly.every(
      (point) =>
        Array.isArray(point) &&
        point.length === 2 &&
        point.every((n) => Number.isFinite(n) && n >= 0 && n <= 1),
    )
  )
    return false;
  const area = poly.reduce((sum, [x, y], i) => {
    const [u, v] = poly[(i + 1) % poly.length];
    return sum + x * v - y * u;
  }, 0);
  return Math.abs(area) > 1e-6;
}

function visualPlan(raw, vision) {
  const { anchor, observation, operations = [], outline = [], exclusions = [], ...choices } = raw || {};
  if (
    !Array.isArray(outline) ||
    (outline.length && !validPolygon(outline, 48)) ||
    !Array.isArray(exclusions) ||
    exclusions.length > 12 ||
    !exclusions.every((poly) => validPolygon(poly, 24))
  )
    throw new PlanError('视觉方案中的主体或非组织区域坐标无效，请重新规划。');
  const frame = Number.isInteger(anchor) && vision.frames[anchor - 1];
  if (
    !frame ||
    frame.index !== vision.source ||
    typeof observation !== 'string' ||
    !observation.trim() ||
    observation.length > 180
  )
    throw new PlanError('视觉方案未正确选择主画面或说明依据，请重新规划。');
  return {
    choices,
    operations: operationsOf(operations),
    details: {
      count: vision.frames.length,
      anchor,
      frame: frame.frame,
      observation: observation.trim(),
      outline,
      exclusions,
    },
  };
}

export function createPlanner(account, base = root, previewFrames) {
  const plans = new Map();
  // Keep only the reviewed, re-encoded bytes in memory. Never accept arbitrary client image URLs.
  const previews = new Map();
  let extracting = false;
  function issue(plan, previewId, vision, baseId) {
    const ticket = randomUUID();
    if (plans.size >= 32) plans.delete(plans.keys().next().value);
    plans.set(ticket, {
      plan,
      previewId,
      baseId,
      projectId: vision?.projectId,
      source: vision?.source,
      expires: Date.now() + 900000,
    });
    if (vision) previews.delete(previewId);
    return { plan, ticket };
  }
  function revision(vision, previewId, raw, provider) {
    const parent = vision.previous;
    const { changes, comment } = critique(raw, parent);
    if (!changes.length) return { accepted: true, comment };
    const plan = edited(parent.plan, changes, parent);
    Object.assign(plan, provider, {
      critique: comment,
      version: vision.version,
      revision: vision.revision,
    });
    return issue(plan, previewId, vision, vision.baseId);
  }
  async function visualPreview(data, signal, reviewing) {
    if (extracting || !previewFrames) throw new PlanError('本机暂时无法抽帧，请稍后重试。');
    extracting = true;
    try {
      const flow = await workflow(base);
      const { project, source, frames } = await previewFrames(data, signal, reviewing);
      const previous = reviewing ? project.model : undefined;
      const local = prepare(flow, projectContext(project, source, data.region));
      const attachments = frames.map(({ index, frame }, i) => ({
        number: i + 1,
        primary: index === source,
        file: index + 1,
        frame,
      }));
      const input = previous
        ? JSON.stringify(
            {
              request: project.prompt,
              region: previous.region,
              shape: previous.sculpt.shape,
              sideWidthRatio: previous.sculpt.sideRatio,
              parameters: previous.plan.parameters,
              operations: previous.plan.operations || [],
              warnings: previous.quality.warnings,
            },
            null,
            2,
          )
        : local.input + '\n附件顺序（frame 为视频帧索引，从零开始）\n' + JSON.stringify(attachments);
      const previewId = randomUUID();
      if (previews.size >= 4) previews.delete(previews.keys().next().value);
      previews.set(previewId, {
        projectId: project.id,
        source,
        frames,
        input,
        baseId: local.previewId,
        previous,
        version: flow.cfg.version,
        revision: flow.revision,
      });
      setTimeout(() => previews.delete(previewId), 600000).unref();
      return {
        previewId,
        input,
        instructions: previous ? flow.reviewInstructions : flow.visualInstructions,
        frames,
      };
    } finally {
      extracting = false;
    }
  }
  let planning = false;
  return {
    async route(action, data, signal) {
      if (action === 'vision' || action === 'review')
        return visualPreview(data, signal, action === 'review');
      if (action === 'adjust') {
        const vision = previews.get(data?.previewId);
        if (!vision?.previous) throw new PlanError('请重新打开渲染复核。');
        return revision(
          vision,
          data.previewId,
          { decision: 'revise', operations: [{ tool: data.tool }], comment: '本地手动调整。' },
          { provider: 'local', model: undefined, effort: undefined },
        );
      }
      if (action === 'preview') return prepare(await workflow(base), data);
      if (!['models', 'plan'].includes(action)) throw new PlanError('未知的规划操作。');
      const { profile, model, context, previewId, consent, effort, imageConsent } = data || {};
      await authorized(account, profile);
      if (planning) throw new PlanError('已有规划任务正在进行。');
      planning = true;
      try {
        if (action === 'models') return { models: await account.listModels(signal) };
        if (consent !== true || !model || typeof model !== 'string')
          throw new PlanError('请确认发送内容并选择模型。');
        const flow = await workflow(base);
        const prepared = prepare(flow, context);
        const vision = previews.get(previewId);
        if (vision && imageConsent !== true) throw new PlanError('请确认允许发送已预览的脱敏画面。');
        if ((vision?.baseId ?? previewId) !== prepared.previewId || (!vision && imageConsent === true))
          throw new PlanError('内容已变化或预览已过期，请重新预览后再发送。');
        const catalog = await account.listModels(signal);
        const available = catalog.find((m) => m.slug === model);
        if (!available) throw new PlanError('该模型不在当前账号的可用列表内。');
        if (effort !== undefined && (typeof effort !== 'string' || !available.efforts?.includes(effort)))
          throw new PlanError('该模型不支持所选推理强度，请刷新模型列表。');
        if (vision && available.supportsImages !== true)
          throw new PlanError('请选择支持图片输入的模型。');
        await authorized(account, profile);
        const { text } = await account.streamResponse({
          model,
          signal,
          instructions: vision?.previous
            ? flow.reviewInstructions
            : vision
              ? flow.visualInstructions
              : prepared.instructions,
          input: vision ? vision.input : prepared.input,
          ...(effort ? { effort } : {}),
          ...(vision ? { images: vision.frames.map((f) => f.url) } : {}),
        });
        let raw;
        try {
          raw = JSON.parse(text);
        } catch {
          throw new PlanError('未返回有效的 JSON 方案，未执行建模。');
        }
        if (vision?.previous)
          return revision(vision, previewId, raw, {
            provider: 'chatgpt',
            model,
            effort: effort || 'default',
          });
        const visual = vision ? visualPlan(raw, vision) : null;
        const plan = {
          provider: 'chatgpt',
          effort: effort || 'default',
          ...(visual ? { vision: visual.details } : {}),
          model,
          revision: flow.revision,
          version: flow.cfg.version,
          ...edited(
            resolvePlan(flow.cfg, prepared.context, visual ? visual.choices : raw),
            visual?.operations || [],
          ),
        };
        return issue(plan, previewId, vision, prepared.previewId);
      } catch (e) {
        if (e instanceof PlanError) throw e;
        throw new PlanError(
          messages[e.code] || 'ChatGPT 规划失败，请核对账号权限和所选模型，或使用本地方案。',
        );
      } finally {
        planning = false;
      }
    },
    async forBuild(project, source, region, ticket, previewId) {
      const prepared = prepare(await workflow(base), projectContext(project, source, region));
      if (ticket === undefined) {
        if (previewId !== undefined && prepared.previewId !== previewId)
          throw new PlanError('当前项目或工作流已变化，请重新规划。');
        return prepared.local;
      }
      const entry = plans.get(ticket);
      if (
        !entry ||
        entry.baseId !== prepared.previewId ||
        entry.expires < Date.now() ||
        (previewId !== undefined && entry.previewId !== previewId) ||
        (entry.projectId && (entry.projectId !== project.id || entry.source !== source)) ||
        (entry.plan.parentId && entry.plan.parentId !== project.model?.id)
      )
        throw new PlanError('该方案已过期或与当前影像设置不符，请重新规划。');
      return entry.plan;
    },
  };
}
