// Requires a graphical Linux session and Blender 4.5 LTS. Synthetic input only.
// The temporary wrapper closes only the two editors created by this test.
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const { once } = require('node:events');
const { setTimeout: delay } = require('node:timers/promises');

(async () => {
  const { studio } = await import('../server.js');
  const temp = await fs.mkdtemp(path.resolve('.test-'));
  const video = process.argv.includes('--video');
  const real =
    process.env.SURGICAL_RUA_BLENDER ||
    process.env.SURGCLEAR_BLENDER ||
    path.join(require('node:os').homedir(), '.local/bin/blender');
  const wrapper = path.join(temp, 'editor');
  const log = path.join(temp, 'events');
  const watch = path.join(temp, 'watch.py');
  await fs.writeFile(
    watch,
    `
import bpy,json,pathlib,time,sys
root=pathlib.Path(__file__).parent
job=pathlib.Path(sys.argv[-1])
limit=time.monotonic()+60
def close_test():
    if bpy.data.filepath and pathlib.Path(bpy.data.filepath).with_name("result.json").exists() and not job.exists():
        obj=next(o for o in bpy.context.scene.objects if o.type=="MESH")
        with (root/"events").open("a") as f:
            print(json.dumps(dict(background=bpy.app.background,windows=len(bpy.context.window_manager.windows),faces=len(obj.data.polygons),file=bpy.data.filepath,packed=any(im.packed_file for im in bpy.data.images))),file=f)
    elif time.monotonic()<limit:
        return 0.25
    bpy.ops.wm.quit_blender()
bpy.app.timers.register(close_test,first_interval=0.5)
`,
  );
  // Inject the observer after any .blend load, before the application's Python script.
  await fs.writeFile(
    wrapper,
    `#!/bin/bash
set -eu
args=()
for arg in "$@"; do
  if [[ "$arg" = --python ]]; then args+=(--python "${watch}"); fi
  args+=("$arg")
done
exec "${real}" "\${args[@]}" >> "${temp}/blender.log" 2>&1
`,
    { mode: 0o700 },
  );
  process.env.SURGICAL_RUA_BLENDER = wrapper;
  let calls = 0;
  const server = await studio(temp, {
    state: async () => ({ active: 'test', connected: true, sharing: true, name: 'Test', profiles: [] }),
    listModels: async () => [
      { slug: 'text', displayName: 'Text' },
      { slug: 'vision', displayName: 'Vision', supportsImages: true, efforts: ['medium', 'high'] },
    ],
    streamResponse: async ({ images, model, effort }) => {
      assert.equal(images.length, video ? 4 : 1);
      assert.equal(model, 'vision');
      assert.equal(effort, 'high');
      calls++;
      return {
        text: JSON.stringify({
          mesh: 'fine',
          relief: 'soft',
          views: 'single',
          finish: 'matte',
          review: ['depth'],
          anchor: video ? 2 : 1,
          observation: '边缘圆滑。',
        }),
      };
    },
  });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_PATH,
    args: ['--enable-unsafe-swiftshader'],
  });
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 } });
  const stages = new Set();
  page.on('response', async (r) => {
    if (r.url().includes('/api/progress/')) stages.add((await r.json()).stage);
  });
  page.on('pageerror', (e) => console.error(e.message));
  const readEvents = async (n) => {
    for (let i = 0; i < 80; i++) {
      const lines = (await fs.readFile(log, 'utf8').catch(() => '')).trim().split('\n');
      if (lines[n] && lines[n].startsWith('{')) return JSON.parse(lines[n]);
      await delay(150);
    }
    throw Error('No visible editor reported');
  };
  try {
    await page.goto('http://127.0.0.1:' + server.address().port);
    if (video) {
      const movie = path.join(temp, 'movie.mp4');
      require('node:child_process').execFileSync('../reconstruction/.runtime/bin/python', [
        '-c',
        `
import cv2 as cv
import sys
frame=cv.resize(cv.imread('public/sample.webp'),(480,360))
movie=cv.VideoWriter(sys.argv[1],cv.VideoWriter_fourcc(*'mp4v'),10,(480,360))
for i in range(24):
    image=frame.copy()
    cv.circle(image,(12+i*2,42),9,(125,175,208),-1)
    movie.write(image)
movie.release()
`,
        movie,
      ]);
      await page.setInputFiles('#picker', [movie, path.resolve('public/sample.webp')]);
      await page.waitForSelector('#thumbs .tile.selected video', { state: 'attached' });
    } else {
      await page.click('#trySample');
      await page.waitForSelector('#preview img');
    }
    assert.equal(await page.inputValue('#pipeline'), 'vision');
    assert.ok(await page.isChecked('#launchBlender'));
    const before = Date.now();
    await page.click('#build');
    await page.waitForSelector('#visionGallery img', { timeout: 10000 });
    assert.equal(calls, 0);
    assert.ok(await page.isDisabled('#sendPlan'));
    assert.ok(!(await page.isVisible('#executePlan')));
    assert.equal(await page.inputValue('#modelChoice'), 'vision');
    await page.selectOption('#effortChoice', 'high');
    const captions = await page.locator('#visionGallery figcaption').allTextContents();
    await page.check('#imageConsent');
    const ready = page.waitForResponse((r) => r.url().includes('/api/reconstruct/'), { timeout: 90000 });
    const sentAt = Date.now();
    await page.click('#sendPlan');
    const response = await ready;
    const model = await response.json();
    assert.equal(response.status(), 201, model.error);
    const ts = Date.parse(response.request().postDataJSON().clickedAt);
    assert.ok(ts >= before && ts <= sentAt);
    assert.equal(model.plan.provider, 'chatgpt');
    assert.equal(model.plan.vision.count, video ? 4 : 1);
    if (video) assert.equal(model.frame, Number(captions[1].split('帧 ')[1]));
    assert.ok(model.desktop.opened);
    assert.ok(stages.has('render'));
    await page.waitForSelector('#busy', { state: 'hidden' });
    const built = await readEvents(0);
    assert.ok(built.windows && !built.background && built.packed && built.faces === model.faces);
    assert.ok(built.file.endsWith('/' + model.id + '/tissue.blend'));
    console.log('Visible build', model.desktop.version, built.faces, 'faces', Array.from(stages));
    await page.reload();
    await page.click('#history');
    await page.click('.project');
    const opened = page.waitForResponse((r) => r.url().includes('/api/blender/'));
    await page.click('#openBlender');
    const answer = await (await opened).json();
    assert.ok(answer.opened, answer.error);
    assert.deepEqual(await readEvents(1), built);
    assert.equal(calls, 1);
    console.log('Reopened saved .blend without inference');
  } catch (e) {
    console.log(await page.textContent('#planStatus'), await page.textContent('#status'));
    console.log(
      (await fs.readFile(path.join(temp, 'blender.log'), 'utf8').catch(() => '')).slice(-1200),
    );
    throw e;
  } finally {
    await browser.close();
    server.close();
    await fs.rm(temp, { recursive: true, force: true });
  }
})();
