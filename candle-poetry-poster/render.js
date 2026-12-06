// Renders index.html to poster.png (2048 x 3072) and poster.jpg.
// Usage: node render.js [scale]   (default scale 2)
const { chromium } = require('playwright');
const path = require('path');

(async () => {
  const scale = Number(process.argv[2] || 2);
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1024, height: 1536 }, deviceScaleFactor: scale });
  await page.goto('file://' + path.join(__dirname, 'index.html'));
  await page.evaluate(() => document.fonts.ready);
  await page.waitForFunction(() => [...document.images].every(i => i.complete && i.naturalWidth > 0));
  await page.waitForTimeout(300);
  const el = await page.$('#poster');
  await el.screenshot({ path: path.join(__dirname, 'poster.png') });
  await el.screenshot({ path: path.join(__dirname, 'poster.jpg'), type: 'jpeg', quality: 92 });
  await browser.close();
  console.log('rendered at', 1024 * scale, 'x', 1536 * scale);
})();
