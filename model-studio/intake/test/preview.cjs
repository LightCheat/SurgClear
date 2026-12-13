const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch({
    executablePath: process.env.CHROMIUM_PATH,
    args: ['--enable-unsafe-swiftshader'],
  });
  try {
    const page = await b.newPage({ viewport: { width: 1440, height: 900 } });
    page.on('pageerror', (e) => console.log(e));
    page.on('console', (m) => console.log(m.type(), m.text().slice(0, 450)));
    await page.route('**/api/account', (route) =>
      route.fulfill({ json: { profiles: [], connected: false } }),
    );
    await page.goto('http://127.0.0.1:4173/');
    await page.waitForTimeout(1600);
    await page.screenshot({ path: '.local/preview.png' });
    for (const [width, height] of [
      [1280, 720],
      [393, 852],
    ]) {
      await page.setViewportSize({ width, height });
      await page.waitForTimeout(500);
      await page.screenshot({ path: '.local/preview' + width + '.png', fullPage: true });
    }
    if (process.argv.includes('--sample')) {
      await page.route('**/viewer.js', async (route) => {
        const js = await (await route.fetch()).text();
        await route.fulfill({
          contentType: 'text/javascript',
          body: js.replace('scene.add(grid);', '').replace('scene.add(shadow);', ''),
        });
      });
      await page.reload();
      await page.waitForSelector('#scene canvas');
      await page.setViewportSize({ width: 1450, height: 815 });
      await page.waitForTimeout(600);
      const url = await page.locator('#scene canvas').evaluate((c) => c.toDataURL('image/webp', 0.96));
      require('node:fs').writeFileSync('public/sample.webp', Buffer.from(url.split(',')[1], 'base64'));
    }
  } finally {
    await b.close();
  }
})();
