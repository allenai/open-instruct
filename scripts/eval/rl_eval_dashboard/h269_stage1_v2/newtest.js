const { chromium } = require('playwright');
(async () => { const b = await chromium.launch(); const errs = [];
for (const w of [1200, 400]) {
  const p = await b.newPage({ viewport: { width: w, height: 900 } }); p.on('pageerror', (e) => errs.push(e.message));
  await p.goto('file://' + process.cwd() + '/test.html'); await p.waitForTimeout(900);
  const n = async () => p.evaluate(() => ({ rows: document.querySelectorAll('#rl-chart svg text.lab').length, circles: document.querySelectorAll('#rl-chart svg circle').length, sw: document.documentElement.scrollWidth, dots: document.querySelector('[data-draw="dots"] svg')?.getAttribute('height') }));
  console.log(w, 'default', JSON.stringify(await n()));
  if (w === 1200) await (await p.$('#rl')).screenshot({ path: 'o1.png' }); else await (await p.$('#rl')).screenshot({ path: 'o1n.png' });
  await p.selectOption('#o-suite', 'both'); await p.waitForTimeout(300); console.log(w, 'both', JSON.stringify(await n()));
  if (w === 1200) await (await p.$('#rl')).screenshot({ path: 'o2.png' });
  await p.selectOption('#o-view', 'change'); await p.waitForTimeout(300); console.log(w, 'change', JSON.stringify(await n()));
  if (w === 1200) await (await p.$('#rl')).screenshot({ path: 'o3.png' });
  await p.uncheck('.o-model[data-model="Stage-1 RL (u373)"]'); await p.waitForTimeout(200); console.log(w, 'no s1', JSON.stringify(await n()));
  await p.uncheck('.f-model[data-chart="dots"][data-model="Qwen3.6-35B-A3B"]'); await p.waitForTimeout(300); console.log(w, 'dots-qwen', JSON.stringify(await n()));
  for (const id of ['caphit', 'gain', 'scatter', 'table', 'published']) { await p.click('#' + id + ' > summary'); await p.waitForTimeout(300); }
  console.log(w, 'opened', await p.evaluate(() => ['heat', 'gain', 'pub', 'scatter-c18'].map((d) => document.querySelector('[data-draw="' + d + '"] svg')?.getAttribute('width'))), await p.evaluate(() => document.documentElement.scrollWidth));
  if (w === 1200) await p.screenshot({ path: 'o4.png', fullPage: true });
}
console.log('errors', errs); await b.close(); })();
