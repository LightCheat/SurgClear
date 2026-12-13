// Exercise actual Blender geometry, the browser workflow and a synthetic visual reviewer.
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
(async () => {
  const { studio } = await import('../server.js');
  const temp = await fs.mkdtemp(path.resolve('.test-'));
  const calls = [];
  const server = await studio(temp, {
    state: async () => ({ connected: true, sharing: true, active: 'mock', name: '测试账户' }),
    listModels: async () => [
      { slug: 'eye', displayName: '演示视觉模型', supportsImages: true, efforts: ['low', 'high'] },
    ],
    streamResponse: async (options) => {
      calls.push(options);
      return {
        text: JSON.stringify(
          calls.length === 1
            ? {
                decision: 'revise',
                comment: '示例需要贴合表面，改用薄片并平滑中央。',
                operations: [
                  { tool: 'sheet' },
                  { tool: 'polish', x: 0.42, y: 0.45, radius: 0.2 },
                  { tool: 'moist' },
                ],
              }
            : { decision: 'accept', comment: '保留当前造型。', operations: [] },
        ),
      };
    },
  });
  server.listen(0, '127.0.0.1');
  await require('node:events').once(server, 'listening');
  const b = await chromium.launch({
    executablePath: process.env.CHROMIUM_PATH,
    args: ['--enable-unsafe-swiftshader'],
  });
  try {
    const page = await b.newPage({ viewport: { width: 1350, height: 850 } });
    page.setDefaultTimeout(16000);
    const errors = [];
    page.on('pageerror', (err) => errors.push(err.message));
    await page.goto('http://127.0.0.1:' + server.address().port);
    await page.selectOption('#pipeline', 'local');
    await page.uncheck('#launchBlender');
    await page.click('#trySample');
    await page.waitForSelector('#preview img');
    const build = async (button) => {
      const response = page.waitForResponse((r) => r.url().includes('/api/reconstruct/'), {
        timeout: 60000,
      });
      await page.click(button);
      const r = await response;
      const result = await r.json();
      assert.equal(r.status(), 201, result.error);
      await page.waitForSelector('#busy', { state: 'hidden', timeout: 30000 });
      return result;
    };
    const first = await build('#build');
    assert.equal(first.sculpt.shape, 'rounded');
    await page.click('#reviewModel');
    await page.waitForSelector('#reviewCloud');
    assert.equal(await page.isDisabled('#sendReview'), true);
    assert.equal(calls.length, 0);
    const images = await page
      .locator('#reviewImages img')
      .evaluateAll((list) => list.map((el) => el.src));
    await page.selectOption('#reviewEffort', 'high');
    await page.check('#reviewConsent');
    await page.screenshot({ path: '.local/review-test.png' });
    const second = await build('#sendReview');
    assert.deepEqual(calls[0].images, images);
    assert.equal(calls[0].effort, 'high');
    assert.equal(second.archive, first.archive);
    assert.equal(second.plan.parentId, first.id);
    assert.equal(second.sculpt.shape, 'sheet');
    assert.equal(second.roughness, 0.27);
    assert.notEqual(second.sculpt.sideRatio, first.sculpt.sideRatio);
    assert.ok(Object.values(second.quality.checks).every(Boolean));
    console.log('Blender revision', first.sculpt, second.sculpt);
    await page.click('#reviewModel');
    await page.waitForSelector('#reviewCloud');
    await page.click('#previousPanel summary');
    await page.waitForFunction(() => document.querySelector('#previousViews').naturalWidth > 0);
    await page.screenshot({ path: '.local/compare-test.png' });
    await page.check('#reviewConsent');
    await page.click('#sendReview');
    await page.waitForFunction(() =>
      document.querySelector('#reviewStatus').textContent.includes('保留当前版本'),
    );
    assert.equal(calls.length, 2);
    await page.selectOption('#editTool', 'rounded');
    const third = await build('#applyLocal');
    assert.equal(third.plan.parentId, second.id);
    assert.equal(third.plan.round, 2);
    assert.equal(third.sculpt.shape, 'rounded');
    assert.equal(calls.length, 2);
    assert.deepEqual(errors, []);
    await page.click('#clear');
    await page.click('#history');
    await page.click('.project');
    await page.click('#reviewModel');
    await page.waitForSelector('#reviewCloud');
    assert.match(await page.innerText('#reviewTitle'), /第 3 版/);
    assert.equal(await page.isChecked('#reviewConsent'), false);
    console.log('Revision, compare and reopening passed');
  } finally {
    await b.close();
    server.close();
    await fs.rm(temp, { recursive: true, force: true });
  }
})();
