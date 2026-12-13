import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, cp, appendFile, rm } from 'node:fs/promises';
import { createPlanner, workflow } from '../../agent/agent.mjs';

const context = {
  request: '希望表面精细、湿润，不要增强起伏。',
  primary: 'image',
  region: 'auto',
  images: 1,
  videos: 1,
};
const project = {
  prompt: context.request,
  files: [{ name: 'private-id.jpg', type: 'image/jpeg' }, { type: 'video/mp4' }],
};
const model = 'test-local-only';
const sample = {
  mesh: 'standard',
  relief: 'soft',
  finish: 'matte',
  views: 'single',
  review: ['boundary'],
};
function mock(output = sample) {
  const calls = [];
  const account = {
    state: async () => ({ connected: true, sharing: true, active: 'test-profile' }),
    listModels: async () => [{ slug: model, displayName: '测试' }],
    streamResponse: async (data) => {
      calls.push(data);
      return { text: JSON.stringify(output) };
    },
  };
  return { account, calls };
}
async function request(planner) {
  const { previewId } = await planner.route('preview', context);
  return { context, previewId, model, profile: 'test-profile', consent: true };
}

test('local rules and preview never call the account and respect negation', async () => {
  const planner = createPlanner({});
  const preview = await planner.route('preview', context);
  const plan = await planner.forBuild(project, 0, 'auto', undefined, preview.previewId);
  assert.deepEqual(preview.local, plan);
  assert.deepEqual(plan.parameters, { detail: true, amplitude: 0.32, roughness: 0.27, fusion: true });
  assert.match(preview.instructions, /复核重点/);
  assert.match(preview.input, /表面精细/);
  assert.equal(
    (await planner.route('preview', { ...context, videos: 0 })).local.parameters.fusion,
    false,
  );
  await assert.rejects(planner.forBuild(project, 0, 'full', undefined, preview.previewId), /变化/);
});
test('only the previewed text reaches inference and the validated plan controls Blender', async () => {
  const { account, calls } = mock();
  const planner = createPlanner(account);
  const req = await request(planner);
  req.context = { ...context, name: 'private-id.jpg', path: '/local/test', data: 'sensitive' };
  const { ticket, plan } = await planner.route('plan', req);
  assert.equal(calls.length, 1);
  assert.doesNotMatch(JSON.stringify(calls), /private-id|sensitive|local\/test|test-profile/);
  assert.equal(calls[0].input, (await planner.route('preview', context)).input);
  assert.equal(calls[0].instructions, (await workflow()).instructions);
  assert.deepEqual(plan.parameters, { detail: false, amplitude: 0.16, roughness: 0.75, fusion: true });
  assert.deepEqual(await planner.forBuild(project, 0, 'auto', ticket), plan);
  await assert.rejects(planner.forBuild(project, 1, 'auto', ticket), /不符/);
  await assert.rejects(planner.forBuild(project, 0, 'auto', 'bad-ticket'), /过期/);
});
test('no inference for missing consent, unauthorized profiles, changed input or unknown models', async () => {
  const { account, calls } = mock();
  const planner = createPlanner(account);
  const req = await request(planner);
  for (const change of [
    { consent: false },
    { profile: 'another' },
    { model: 'wrong' },
    { previewId: 'wrong' },
  ]) {
    await assert.rejects(planner.route('plan', { ...req, ...change }));
  }
  account.state = async () => ({ connected: true, sharing: false, active: req.profile });
  await assert.rejects(planner.route('plan', req), /授权/);
  assert.equal(calls.length, 0);
});
test('reject unknown parameters and unsafe responses', async () => {
  for (const response of [
    { ...sample, command: 'invalid' },
    { ...sample, views: 'other' },
    { ...sample, review: ['raw'] },
    null,
  ]) {
    const planner = createPlanner(mock(response).account);
    await assert.rejects(planner.route('plan', await request(planner)), /方案格式无效/);
  }
});
test('edited Markdown is loaded immediately and invalidates existing previews', async (t) => {
  const dir = await mkdtemp(new URL('../.test-', import.meta.url));
  t.after(() => rm(dir, { recursive: true, force: true }));
  for (const name of ['prompts', 'workflows'])
    await cp(new URL('../../agent/' + name, import.meta.url), dir + '/' + name, { recursive: true });
  const { account, calls } = mock();
  const planner = createPlanner(account, new URL('file://' + dir + '/'));
  const req = await request(planner);
  await appendFile(dir + '/prompts/texture.md', '\n新的纹理提示');
  assert.match((await planner.route('preview', context)).instructions, /新的纹理提示/);
  await assert.rejects(planner.route('plan', req), /变化/);
  assert.equal(calls.length, 0);
});

test('image consent, catalog effort and exact project binding are enforced', async () => {
  const { account, calls } = mock({ ...sample, anchor: 1, observation: '可见轮廓清楚。' });
  const modelInfo = { slug: model, efforts: ['low', 'high'], supportsImages: true };
  account.listModels = async () => [modelInfo];
  const url = 'data:image/jpeg;base64,/9j/2Q==';
  const sourceProject = { ...project, id: 'original' };
  const planner = createPlanner(account, undefined, async () => ({
    project: sourceProject,
    source: 0,
    frames: [{ url, frame: null, index: 0 }],
  }));
  const { previewId } = await planner.route('vision', { region: 'auto' });
  const req = { ...(await request(planner)), previewId, imageConsent: true, effort: 'high' };
  await assert.rejects(planner.route('plan', { ...req, imageConsent: false }), /确认/);
  await assert.rejects(planner.route('plan', { ...req, effort: 'unknown' }), /强度/);
  modelInfo.supportsImages = false;
  await assert.rejects(planner.route('plan', req), /支持图片/);
  modelInfo.supportsImages = true;
  assert.equal(calls.length, 0);
  const { plan, ticket } = await planner.route('plan', req);
  assert.deepEqual(calls[0].images, [url]);
  assert.equal(calls[0].effort, 'high');
  assert.doesNotMatch(calls[0].input, /private-id|original/);
  assert.equal(plan.vision.observation, '可见轮廓清楚。');
  assert.deepEqual(await planner.forBuild(sourceProject, 0, 'auto', ticket, previewId), plan);
  await assert.rejects(
    planner.forBuild({ ...sourceProject, id: 'different' }, 0, 'auto', ticket, previewId),
    /不符/,
  );
  await assert.rejects(planner.route('plan', req), /过期/);
});

test('Responses request includes reasoning.effort and only reviewed JPEGs', async (t) => {
  const { streamResponse } = await import('../vendor/siwc/packages/local/dist/responses.js');
  const { listModels } = await import('../vendor/siwc/packages/local/dist/models.js');
  const image = 'data:image/jpeg;base64,/9j/2Q==';
  let sent;
  t.mock.method(globalThis, 'fetch', async (url, init) => {
    if (String(url).endsWith('/models'))
      return Response.json({
        models: [
          {
            visibility: 'list',
            slug: model,
            display_name: 'demo',
            input_modalities: ['image', 'text'],
            supported_reasoning_levels: [{ effort: 'ultra' }, { effort: 'low' }],
            default_reasoning_level: 'low',
          },
        ],
      });
    sent = JSON.parse(init.body);
    return new Response(
      'data: {"type":"response.output_text.delta","delta":"ok"}\n\ndata: {"type":"response.completed","response":{"status":"completed"}}\n\n',
      { headers: { 'content-type': 'text/event-stream' } },
    );
  });
  const signal = new AbortController().signal;
  const [choice] = await listModels('synthetic', signal);
  assert.equal(choice.supportsImages, true);
  assert.deepEqual(choice.efforts, ['ultra', 'low']);
  assert.equal(choice.defaultEffort, 'low');
  await streamResponse('synthetic', { input: 'demo', model, images: [image], effort: 'ultra' }, signal);
  assert.deepEqual(sent.reasoning, { effort: 'ultra' });
  assert.equal(sent.model, model);
  assert.equal(sent.store, false);
  assert.equal(sent.stream, true);
  assert.deepEqual(sent.input[0].content, [
    { type: 'input_text', text: 'demo' },
    { type: 'input_image', image_url: image, detail: 'auto' },
  ]);
  await assert.rejects(
    streamResponse('synthetic', { input: 'demo', model, images: ['http://example.com/'] }, signal),
    { code: 'invalid_request' },
  );
});

test('visual operations are bounded and a revision is tied to the reviewed model', async () => {
  const raw = {
    decision: 'revise',
    operations: [{ tool: 'inflate', x: 0.35, y: 0.4, radius: 0.1 }],
    comment: '调整局部可见起伏',
  };
  const { account, calls } = mock(raw);
  account.listModels = async () => [{ slug: model, supportsImages: true }];
  const initial = (await createPlanner({}).route('preview', context)).local;
  const current = {
    ...project,
    id: 'current',
    model: {
      id: 'v1',
      region: '前景轮廓',
      sculpt: { shape: 'rounded', sideRatio: 0.37 },
      plan: initial,
      quality: { warnings: [] },
    },
  };
  const planner = createPlanner(account, undefined, async () => ({
    project: current,
    source: 0,
    frames: [{ url: 'image' }, { url: 'views' }],
  }));
  const preview = await planner.route('review', { region: 'auto' });
  const req = { ...(await request(planner)), previewId: preview.previewId, imageConsent: true };
  await assert.rejects(planner.route('plan', { ...req, imageConsent: false }), /确认/);
  assert.equal(calls.length, 0);
  const { ticket, plan } = await planner.route('plan', req);
  assert.equal(plan.parentId, 'v1');
  assert.deepEqual(calls[0].images, ['image', 'views']);
  assert.equal(calls[0].instructions, preview.instructions);
  assert.doesNotMatch(calls[0].input, /private-id/);
  assert.equal(plan.operations[0].tool, 'inflate');
  assert.equal((await planner.forBuild(current, 0, 'auto', ticket, preview.previewId)).round, 1);
  await assert.rejects(planner.forBuild({ ...current, model: { id: 'v2' } }, 0, 'auto', ticket), /不符/);
  await assert.rejects(planner.forBuild({ ...current, id: 'other' }, 0, 'auto', ticket), /不符/);
});

test('invalid tool names, conflicting edits and out-of-range coordinates are rejected', async () => {
  const { operationsOf, critique } = await import('../../agent/tools/sculpt.mjs');
  for (const ops of [
    [{ tool: 'python' }],
    [{ tool: 'sheet', path: 'test' }],
    [{ tool: 'rounded' }, { tool: 'surface' }],
    [{ tool: 'inflate', x: -1, y: 0.5, radius: 0.3 }],
    [{ tool: 'polish', x: 0, y: 0.5, radius: 2 }],
    Array(7).fill({ tool: 'press', x: 0, y: 0.2, radius: 0.2 }),
  ])
    assert.throws(() => operationsOf(ops));
  assert.throws(() =>
    critique({ decision: 'accept', comment: 'ok', operations: [{ tool: 'smooth' }] }, {}),
  );
  assert.throws(() =>
    critique(
      { decision: 'revise', comment: 'ok', operations: [{ tool: 'rounded' }] },
      { region: '完整视野' },
    ),
  );
});

test('vision binds target and exclusions to the chosen frame and rejects invalid geometry', async () => {
  const outline = [
    [0.1, 0.1],
    [0.88, 0.3],
    [0.4, 0.9],
  ];
  const exclusions = [
    [
      [0.23, 0.4],
      [0.26, 0.55],
      [0.3, 0.42],
    ],
  ];
  const proposal = { ...sample, anchor: 1, observation: '夹头遮挡，核对边界。', outline, exclusions };
  const { account } = mock(proposal);
  account.listModels = async () => [{ slug: model, supportsImages: true }];
  const planner = createPlanner(account, undefined, async () => ({
    project,
    source: 0,
    frames: [{ url: 'data:image/jpeg;base64,/9j/2Q==', frame: null, index: 0 }],
  }));
  const preview = await planner.route('vision', { region: 'auto' });
  assert.match(preview.instructions, /手术夹/);
  assert.match(preview.instructions, /exclusions/);
  const body = { ...(await request(planner)), previewId: preview.previewId, imageConsent: true };
  for (const bad of [
    [
      [-1, 0],
      [0, 1],
      [1, 1],
    ],
    [
      [1, 1],
      [0, 0],
      [0.5, 0.5],
    ],
    null,
    [
      [0.1, 0.3],
      [0.2, 0.4],
    ],
  ]) {
    proposal.exclusions = [bad];
    await assert.rejects(planner.route('plan', body), /坐标/);
  }
  proposal.exclusions = exclusions;
  const { plan } = await planner.route('plan', body);
  assert.deepEqual(plan.vision.outline, outline);
  assert.deepEqual(plan.vision.exclusions, exclusions);
});

test('multiple photos default to fusion even if the planner chose a single anchor', async () => {
  const planner = createPlanner(mock().account);
  for (const [text, expected] of [
    ['对齐后结合建模', true],
    ['不要只用主图', true],
    ['仅主图', false],
  ]) {
    const ctx = { ...context, request: text, images: 2, videos: 0 };
    const { previewId } = await planner.route('preview', ctx);
    const result = await planner.route('plan', { ...(await request(planner)), context: ctx, previewId });
    assert.equal(result.plan.parameters.fusion, expected);
  }
});
