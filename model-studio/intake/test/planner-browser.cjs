// Test the complete UI with a synthetic account and no external requests.
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
(async () => {
  const { studio } = await import('../server.js');
  const temp = await fs.mkdtemp(path.resolve('.test-'));
  let calls = 0,
    sent;
  const server = await studio(temp, {
    state: async () => ({
      active: 'mock',
      connected: true,
      sharing: true,
      name: '演示账号',
      profiles: [],
    }),
    listModels: async () => [
      { slug: 'text', displayName: '仅文字' },
      {
        slug: 'vision',
        displayName: '演示视觉模型',
        supportsImages: true,
        efforts: ['low', 'medium', 'high'],
        defaultEffort: 'medium',
      },
    ],
    streamResponse: async ({ input, images, effort, model }) => {
      sent = { input, images, effort, model };
      assert.ok(input.includes('希望保留细节'));
      calls++;
      return {
        text: JSON.stringify({
          mesh: 'fine',
          relief: 'soft',
          views: 'single',
          finish: 'matte',
          review: ['depth'],
          ...(images
            ? {
                anchor: input.includes('"primary": "video"') ? 2 : 1,
                observation: '轮廓清楚，保留可见转折。',
              }
            : {}),
        }),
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
    require('node:child_process').execFileSync('../reconstruction/.runtime/bin/python', [
      '-c',
      `
import cv2 as cv
import sys
image=cv.resize(cv.imread('public/sample.webp'),(480,360))
movie=cv.VideoWriter(sys.argv[1],cv.VideoWriter_fourcc(*'mp4v'),10,(480,360))
for i in range(24):
    frame=image.copy()
    cv.circle(frame,(12+i*2,42),9,(125,175,208),-1)
    movie.write(frame)
movie.release()
`,
      path.join(temp, 'movie.mp4'),
    ]);
    const page = await b.newPage({ viewport: { width: 1280, height: 800 } });
    page.setDefaultTimeout(12000);
    const errors = [];
    page.on('pageerror', (e) => errors.push(e.message));
    await page.goto('http://127.0.0.1:' + server.address().port);
    await page.uncheck('#launchBlender');
    await page.click('#agent');
    await page.waitForSelector('#planCard');
    assert.equal(await page.isVisible('#executePlan'), false);
    await page.click('#messages summary');
    assert.match(await page.innerText('#instructions'), /Surgical-RUA/);
    await page.selectOption('#modelChoice', 'vision');
    await page.selectOption('#effortChoice', 'high');
    await page.click('#endPlan');
    await page.click('#trySample');
    await page.waitForSelector('#preview img');
    await page.fill('#prompt', '希望保留细节，降低反光，表面柔和');
    await page.click('#agent');
    await page.waitForSelector('#prepareVision');
    assert.equal(await page.inputValue('#modelChoice'), 'vision');
    assert.equal(await page.inputValue('#effortChoice'), 'high');
    await page.click('#prepareVision');
    await page.waitForSelector('#visionGallery img');
    assert.equal(await page.isDisabled('#sendPlan'), true);
    const urls = await page.locator('#visionGallery img').evaluateAll((imgs) => imgs.map((i) => i.src));
    await page.check('#imageConsent');
    await page.screenshot({ path: '.local/planner.png' });
    assert.equal(calls, 0);
    await page.click('#sendPlan');
    await page.waitForFunction(() =>
      document.querySelector('#planOrigin').textContent.includes('ChatGPT'),
    );
    assert.equal(calls, 1);
    assert.deepEqual(sent.images, urls);
    assert.equal(sent.effort, 'high');
    assert.equal(sent.model, 'vision');
    assert.match(await page.innerText('#planParams'), /哑光/);
    assert.match(await page.innerText('#planReview'), /轮廓清楚/);
    const ready = page.waitForResponse((r) => r.url().includes('/api/reconstruct/'));
    await page.click('#executePlan');
    const response = await ready,
      data = await response.json();
    assert.equal(response.status(), 201, data.error);
    assert.equal(data.plan.provider, 'chatgpt');
    assert.equal(data.detail, true);
    assert.equal(data.amplitude, 0.16);
    assert.equal(data.roughness, 0.75);
    assert.ok(Object.values(data.quality.checks).every(Boolean));
    await page.waitForSelector('#busy', { state: 'hidden' });
    await page.click('#report summary');
    assert.match(await page.innerText('#reportText'), /内嵌贴图/);
    await page.click('#clear');
    await page.click('#history');
    await page.click('.project');
    await page.waitForSelector('#report');
    assert.match(await page.textContent('#reportText'), /ChatGPT/);
    assert.equal(calls, 1);
    await page.click('#clear');
    await page.setInputFiles('#picker', path.join(temp, 'movie.mp4'));
    await page.fill('#prompt', '希望保留细节');
    await page.click('#agent');
    await page.click('#prepareVision');
    await page.waitForSelector('#visionGallery img');
    const captions = await page.locator('#visionGallery figcaption').allTextContents();
    assert.equal(captions.length, 3);
    const chosen = Number(captions[1].split('帧 ')[1]);
    await page.check('#imageConsent');
    await page.click('#sendPlan');
    await page.waitForFunction(() =>
      document.querySelector('#planOrigin').textContent.includes('ChatGPT'),
    );
    const pending = page.waitForResponse((r) => r.url().includes('/api/reconstruct/'));
    await page.click('#executePlan');
    const rendered = await pending;
    const video = await rendered.json();
    assert.equal(rendered.status(), 201, video.error);
    assert.equal(video.frame, chosen);
    assert.equal(video.plan.effort, 'high');
    assert.equal(sent.images.length, 3);
    await page.waitForSelector('#busy', { state: 'hidden' });
    await page.click('#agent');
    await page.selectOption('#modelChoice', 'text');
    assert.equal(await page.isDisabled('#effortChoice'), true);
    await page.click('#sendPlan');
    await page.waitForFunction(() =>
      document.querySelector('#planOrigin').textContent.includes('文字规划'),
    );
    assert.equal(sent.images, undefined);
    assert.equal(sent.effort, undefined);
    assert.equal(calls, 3);
    assert.deepEqual(errors, []);
    console.log('AI plan preview, explicit consent, Blender parameters and saved checks passed');
  } finally {
    await b.close();
    server.close();
    await fs.rm(temp, { recursive: true, force: true });
  }
})();
