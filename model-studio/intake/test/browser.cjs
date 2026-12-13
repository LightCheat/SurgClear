// Optional UI regression test. Requires Playwright and a Chromium browser.
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
(async () => {
  const { studio } = await import('../server.js');
  const temp = await fs.mkdtemp(path.resolve('.test-'));
  const server = await studio(temp);
  server.listen(0, '127.0.0.1');
  await require('node:events').once(server, 'listening');
  const b = await chromium.launch({
    executablePath: process.env.CHROMIUM_PATH,
    args: ['--enable-unsafe-swiftshader'],
  });
  try {
    const ctx = await b.newContext({ viewport: { width: 1330, height: 810 } });
    const p = await ctx.newPage(),
      errors = [];
    p.setDefaultTimeout(8000);
    p.on('console', (msg) => {
      if (msg.type() === 'error' && msg.text().includes('texture'))
        errors.push(msg.text().slice(0, 100));
    });
    p.on('pageerror', (e) => errors.push(e.message));
    await p.goto('http://127.0.0.1:' + server.address().port);
    await p.selectOption('#pipeline', 'local');
    await p.uncheck('#launchBlender');
    await p.waitForSelector('#scene canvas');
    for (const id of ['wire', 'solid', 'in', 'out', 'reset']) await p.click('#' + id);
    await p.click('#save');
    assert.match(await p.innerText('#status'), /先选择/);
    await p.fill('textarea', '精细，湿润');
    await p.click('#trySample');
    await p.waitForSelector('#preview img');
    await p.evaluate(async () => {
      const c = document.createElement('canvas');
      c.width = 640;
      c.height = 480;
      const photo = document.querySelector('#preview img');
      await photo.decode();
      const stream = c.captureStream(12),
        record = new MediaRecorder(stream, { mimeType: 'video/webm' });
      const blob = new Promise((resolve) => (record.ondataavailable = (e) => resolve(e.data)));
      record.start();
      for (let i = 0; i < 10; i++) {
        const pen = c.getContext('2d');
        pen.fillStyle = '#151d28';
        pen.fillRect(0, 0, 640, 480);
        pen.drawImage(photo, -40 + i * 3, 0, 720, 480);
        await new Promise((r) => setTimeout(r, 80));
      }
      record.stop();
      const dt = new DataTransfer();
      dt.items.add(new File([await blob], '环绕.webm', { type: 'video/webm' }));
      document.body.dispatchEvent(
        new DragEvent('drop', { dataTransfer: dt, bubbles: true, cancelable: true }),
      );
    });
    await p.waitForFunction(() => document.querySelector('#preview video')?.readyState > 0);
    await p.waitForFunction(() =>
      document.querySelector('#archiveText').textContent.includes('统一归档 2 项'),
    );
    assert.deepEqual(await fs.readdir(path.join(temp, 'assets')), []);
    assert.deepEqual(await fs.readdir(path.join(temp, 'projects')), []);
    assert.equal((await fs.readdir(path.join(temp, 'staged'))).length, 2);
    async function generate() {
      const ready = p.waitForResponse((r) => r.url().includes('/api/reconstruct/'), { timeout: 90000 });
      await p.click('#build');
      const r = await ready,
        report = await r.json();
      assert.equal(r.status(), 201, report.error);
      await p.waitForSelector('#busy', { state: 'hidden', timeout: 20000 });
      assert.equal(await p.innerText('#badge'), '估算模型', await p.innerText('#status'));
      assert.ok(report.faces > 1000);
      const folder = path.join(temp, 'assets', report.archive);
      const batch = JSON.parse(await fs.readFile(path.join(folder, 'manifest.json')));
      assert.equal(r.request().postDataJSON().clickedAt, batch.created);
      assert.equal(batch.source, report.source);
      for (const file of batch.files) {
        assert.equal(file.path.split('/')[0], file.type.startsWith('image/') ? 'images' : 'videos');
        assert.equal((await fs.stat(path.join(folder, file.path))).size, file.size);
      }
      console.log(report.region, report.used, report.inspected, report.frame);
      return report;
    }
    const videoResult = await generate();
    assert.ok(videoResult.frame !== null);
    assert.ok(videoResult.fusion.enabled && videoResult.fusion.candidates.length);
    await p.click('#fusionInfo');
    await p.waitForFunction(
      () =>
        Array.from(document.querySelectorAll('.fusionPair img')).filter((img) => img.naturalWidth > 0)
          .length === 3,
    );
    assert.ok(await p.locator('.sourceRow').count());
    await p.click('#close');
    assert.equal((await fs.readdir(path.join(temp, 'assets', videoResult.archive, 'images'))).length, 1);
    assert.equal((await fs.readdir(path.join(temp, 'assets', videoResult.archive, 'videos'))).length, 1);
    await p.click('#archiveAction');
    assert.ok((await p.innerText('#content')).includes('model-studio/assets/' + videoResult.archive));
    await p.click('#close');
    await p.screenshot({ path: '.local/video-test.png' });
    await p.click('#clear');
    await p.click('#history');
    await p.click('.project');
    await p.locator('.tile button').first().click();
    await p.waitForFunction(() => document.querySelector('#preview img')?.naturalWidth > 0);
    assert.equal(await p.inputValue('textarea'), '精细，湿润');
    await p.click('#viewModel');
    await p.waitForSelector('#scene canvas');
    await p.locator('.tile button').first().click();
    const imageResult = await generate();
    assert.equal(imageResult.frame, null);
    assert.notEqual(imageResult.archive, videoResult.archive);
    const download = p.waitForEvent('download');
    await p.locator('#files a').first().click();
    await (await download).saveAs('.local/test-download.blend');
    await p.screenshot({ path: '.local/model-test.png' });
    await p.locator('.tile button').first().click();
    await p.click('#next');
    await p.waitForFunction(() => document.querySelector('#preview video')?.readyState > 0);
    await p.click('#prev');
    await p.screenshot({ path: '.local/details.png' });
    await p.locator('.remove').first().click();
    assert.equal(await p.innerText('#count'), '1 / 20');
    await p.click('#save');
    await p.waitForSelector('#status.ok');
    await p.waitForFunction(() => document.querySelector('#preview video')?.readyState > 0);
    await p.click('#outline');
    const poly = await p.locator('#polygon').boundingBox();
    for (const [x, y] of [
      [0.31, 0.34],
      [0.43, 0.23],
      [0.47, 0.42],
      [0.37, 0.65],
      [0.28, 0.57],
    ]) {
      await p.mouse.click(poly.x + x * poly.width, poly.y + y * poly.height);
    }
    await p.click('#undo');
    await p.click('#apply');
    await p.waitForSelector('#preview img');
    const maskedResult = await generate();
    assert.equal(maskedResult.region, '透明通道');
    assert.equal(maskedResult.source, 1);
    let official = false;
    await ctx.route('https://auth.openai.com/**', (r) => {
      official = true;
      return r.abort();
    });
    await Promise.all([p.waitForResponse((r) => r.url().endsWith('/api/login')), p.click('#account')]);
    await p.waitForTimeout(500);
    assert.ok(official);
    await p.getByText('取消登录', { exact: true }).click();
    await p.waitForTimeout(1100);
    assert.equal(await p.innerText('#account'), 'Continue with ChatGPT');
    assert.equal(await p.inputValue('textarea'), '精细，湿润');
    await p.click('#clear');
    await p.reload();
    await p.selectOption('#pipeline', 'local');
    await p.uncheck('#launchBlender');
    await p.click('#history');
    await p.locator('#content').getByText('历史素材', { exact: true }).click();
    await p.waitForSelector('.mediaGrid');
    await p.waitForFunction(
      () =>
        document.querySelector('.mediaGrid img')?.naturalWidth > 0 &&
        document.querySelector('.mediaGrid video')?.readyState >= 2,
    );
    await p.screenshot({ path: '.local/library-test.png' });
    await p.locator('.mediaFilters').getByText('视频').click();
    await p.locator('.mediaGrid input').first().check();
    await p.locator('.mediaFilters').getByText('图片').click();
    await p.locator('.mediaGrid input').last().check();
    await p.locator('.mediaFooter button').click();
    assert.equal(await p.innerText('#count'), '2 / 20');
    await p.waitForFunction(() => document.querySelector('#preview video')?.readyState > 0);
    const fromHistory = await generate();
    assert.equal(fromHistory.source, 0);
    assert.equal((await fs.readdir(path.join(temp, 'staged'))).length, 3);
    await p.click('#clear');
    await p.click('#library');
    await p.locator('.mediaFilters').getByText('视频').click();
    await p.locator('.selectGroup').first().click();
    await p.locator('.mediaFooter button').click();
    await p.waitForFunction(() => document.querySelector('#preview video')?.readyState > 0);
    p.once('dialog', (d) => d.accept());
    await p.click('#clear');
    assert.equal(await p.innerText('#count'), '0 / 20');
    await p.route('**/api/imports', (r) => r.fulfill({ status: 500, json: { error: '磁盘空间不足' } }), {
      times: 1,
    });
    await p.setInputFiles('#picker', path.resolve('public/sample.webp'));
    await p.waitForSelector('#archiveState.error');
    assert.match(await p.innerText('#archiveText'), /磁盘空间不足/);
    await p.click('#archiveAction');
    await p.waitForFunction(() =>
      document.querySelector('#archiveText').textContent.includes('统一归档 1 项'),
    );
    await p.click('#clear');
    let finish;
    const delay = new Promise((resolve) => {
      finish = resolve;
    });
    await p.route(
      '**/api/imports',
      async (r) => {
        await delay;
        await r.continue();
      },
      { times: 1 },
    );
    await p.setInputFiles('#picker', path.resolve('public/sample.webp'));
    const clicked = Date.now();
    const delayed = generate();
    await p.waitForFunction(() => document.querySelector('#save').disabled);
    assert.match(await p.innerText('#archiveText'), /正在自动暂存/);
    assert.ok(await p.isDisabled('#save'));
    await p.waitForTimeout(300);
    const released = Date.now();
    finish();
    const delayedResult = await delayed;
    const delayedBatch = JSON.parse(
      await fs.readFile(path.join(temp, 'assets', delayedResult.archive, 'manifest.json')),
    );
    assert.ok(
      Date.parse(delayedBatch.created) >= clicked && Date.parse(delayedBatch.created) < released,
    );
    assert.equal(delayedBatch.files.length, 1);
    assert.deepEqual(errors, []);
    console.log('Browser checks passed');
  } finally {
    await b.close();
    server.close();
    await fs.rm(temp, { recursive: true, force: true });
  }
})();
