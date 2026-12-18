// Optional developer helper: drive the real Web UI through Chrome DevTools Protocol.
// Prerequisites: the gateway (real moss backend) is already running, Chrome was
// started with --remote-debugging-port=9229, and Node >= 22 is available.
// Usage: node scripts/ui_e2e_real.mjs [baseUrl] [sourceImage] [screenshotPath]
import { existsSync, readFileSync, readdirSync, statSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';

const base = process.argv[2] || 'http://127.0.0.1:8765';
const sourceImage = resolve(process.argv[3] || 'outputs/20261218-104803_05e33e_1.png');
const screenshotPath = resolve(process.argv[4] || 'outputs/ui_real_result.png');
const outputsDir = resolve('outputs');
const cdp = process.env.CDP_URL || 'http://127.0.0.1:9229';
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const target = await (await fetch(`${cdp}/json/new?${encodeURIComponent(base + '/ui')}`, { method: 'PUT' })).json();
const ws = new WebSocket(target.webSocketDebuggerUrl);
await new Promise((resolveOpen, reject) => { ws.onopen = resolveOpen; ws.onerror = reject; });
let seq = 0;
const pending = new Map();
ws.onmessage = (event) => {
  const msg = JSON.parse(event.data);
  if (msg.id && pending.has(msg.id)) {
    const { resolve: ok, reject } = pending.get(msg.id);
    pending.delete(msg.id);
    msg.error ? reject(new Error(JSON.stringify(msg.error))) : ok(msg.result);
  }
};
const send = (method, params = {}) => new Promise((ok, reject) => {
  const id = ++seq;
  pending.set(id, { resolve: ok, reject });
  ws.send(JSON.stringify({ id, method, params }));
});
const evaluate = async (expression, byValue = true) => {
  const res = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: byValue });
  if (res.exceptionDetails) throw new Error(JSON.stringify(res.exceptionDetails));
  return byValue ? res.result?.value : res.result;
};
const clickAt = async (x, y) => {
  await send('Input.dispatchMouseEvent', { type: 'mouseMoved', x, y });
  await send('Input.dispatchMouseEvent', { type: 'mousePressed', x, y, button: 'left', clickCount: 1 });
  await send('Input.dispatchMouseEvent', { type: 'mouseReleased', x, y, button: 'left', clickCount: 1 });
};
const helpers = `
  window.__deep = (root, sel) => {
    const out = [];
    const visit = (node) => {
      if (!node || !node.querySelectorAll) return;
      for (const el of node.querySelectorAll(sel)) out.push(el);
      for (const el of node.querySelectorAll('*')) if (el.shadowRoot) visit(el.shadowRoot);
    };
    visit(root);
    return out;
  };
  window.__visible = (el) => { const r = el.getBoundingClientRect(); return r.width > 0 && r.height > 0; };
`;
const ready = () => evaluate(`(() => { ${helpers};
  return window.__deep(document, 'button').some(b => (b.innerText || '').trim() === '开始生成');
})()`);
const centerOf = async (expression) => evaluate(`(() => { ${helpers};
  const el = ${expression};
  if (!el) return null;
  el.scrollIntoView({ block: 'center' });
  const r = el.getBoundingClientRect();
  return { x: r.x + r.width / 2, y: r.y + r.height / 2, text: (el.innerText || '').trim().slice(0, 80) };
})()`);

await send('Page.enable');
await send('Runtime.enable');
await send('DOM.enable');
await send('Emulation.setDeviceMetricsOverride', { width: 1440, height: 1120, deviceScaleFactor: 1, mobile: false });
await send('Page.navigate', { url: base + '/ui' });
for (let i = 0; i < 80; i++) {
  await sleep(500);
  try { if (await ready()) break; } catch { /* navigating */ }
}
await sleep(1500);

// 1. Switch to the img2img tab with real mouse input.
const tab = await centerOf(`window.__deep(document, 'button[role=tab]').find(e => (e.innerText || '').trim() === '图生图')`);
await sleep(400);
const tabRect = await centerOf(`window.__deep(document, 'button[role=tab]').find(e => (e.innerText || '').trim() === '图生图')`);
await clickAt(tabRect.x, tabRect.y);
await sleep(800);
console.log('1. clicked tab:', tab?.text, '-> selected:', await evaluate(`window.__deep(document, 'button[role=tab]').filter(e => e.getAttribute('aria-selected') === 'true').map(e => e.innerText.trim())`));

// 2. Pick the watercolor preset from the real dropdown.
const combo = await evaluate(`(() => { ${helpers};
  return window.__deep(document, 'input[role=combobox]').filter(window.__visible).map(e => ({ text: e.value, placeholder: e.placeholder }));
})()`);
console.log('2. visible comboboxes:', JSON.stringify(combo));
const comboRect = await centerOf(`window.__deep(document, 'input[role=combobox]').find(window.__visible)`);
await clickAt(comboRect.x, comboRect.y);
await sleep(700);
const options = await evaluate(`(() => { ${helpers};
  return window.__deep(document, '[role=option]').filter(window.__visible).map(e => {
    const r = e.getBoundingClientRect();
    return { text: (e.innerText || '').trim(), x: r.x + r.width / 2, y: r.y + r.height / 2 };
  });
})()`);
console.log('   options:', JSON.stringify(options.map(o => o.text)));
const watercolor = options.find(o => o.text.includes('水彩'));
if (!watercolor) throw new Error('watercolor preset option not found');
await clickAt(watercolor.x, watercolor.y);
await sleep(1200);
const applied = await evaluate(`(() => { ${helpers};
  const prompt = window.__deep(document, 'textarea').filter(window.__visible).map(e => e.value).find(v => v.trim());
  const strength = window.__deep(document, 'input[type=number]').filter(window.__visible).map(e => e.value).find(v => v !== '');
  const range = window.__deep(document, 'input[type=range]').map(e => e.value);
  return { prompt, strength, range };
})()`);
console.log('   preset applied ->', JSON.stringify(applied));
if (!applied.prompt?.includes('水彩') || applied.strength !== '0.8') throw new Error('preset did not fill prompt and strength 0.8');

// 3. Upload a local reference image through the real Gradio file input.
if (!existsSync(sourceImage)) throw new Error('reference image missing: ' + sourceImage);
const fileObj = await evaluate(`(() => { ${helpers};
  return window.__deep(document, 'input[type=file]').find(window.__visible) || window.__deep(document, 'input[type=file]')[0];
})()`, false);
await send('DOM.setFileInputFiles', { files: [sourceImage], objectId: fileObj.objectId });
await sleep(2500);

// 4. Click the primary button with real mouse input.
const startButton = await evaluate(`(() => { ${helpers};
  return window.__deep(document, 'button').filter(window.__visible).map(e => ({ text: (e.innerText || '').trim(), disabled: e.disabled })).find(b => b.text === '开始图生图');
})()`);
console.log('3. start button:', JSON.stringify(startButton));
const startRect = await centerOf(`window.__deep(document, 'button').find(e => window.__visible(e) && (e.innerText || '').trim() === '开始图生图')`);
await sleep(300);
const startRect2 = await centerOf(`window.__deep(document, 'button').find(e => window.__visible(e) && (e.innerText || '').trim() === '开始图生图')`);
const before = new Set(readdirSync(outputsDir).filter(n => n.endsWith('.json')));
const startedAt = Date.now();
await clickAt(startRect2.x, startRect2.y);

// 5. Wait for a fresh sidecar JSON from the gateway, then let the page repaint.
let sidecar = null;
for (let i = 0; i < 150; i++) {
  await sleep(2000);
  const fresh = readdirSync(outputsDir).filter(n => n.endsWith('.json') && !before.has(n));
  if (fresh.length) {
    const newest = fresh.map(n => join(outputsDir, n)).sort((a, b) => statSync(b).mtimeMs - statSync(a).mtimeMs)[0];
    sidecar = newest;
    break;
  }
}
if (!sidecar) throw new Error('timed out waiting for gateway output after ' + Math.round((Date.now() - startedAt) / 1000) + 's');
const info = JSON.parse(readFileSync(sidecar, 'utf8'));
await sleep(3500);
const statusText = await evaluate(`(() => { ${helpers};
  return [...new Set(window.__deep(document, 'p,span').filter(window.__visible).map(e => (e.innerText || '').trim()).filter(t => /完成|已保存|实际去噪/.test(t)))];
})()`);
console.log('4. gateway finished in', ((Date.now() - startedAt) / 1000).toFixed(1) + 's');
console.log('   sidecar:', sidecar);
console.log('   request:', JSON.stringify({ mode: info.request?.mode, strength: info.request?.strength, profile: info.request?.profile, prompt: info.request?.prompt }));
console.log('   info:', JSON.stringify(info.info));
console.log('   output:', JSON.stringify(info.outputs?.[0]?.filename), info.outputs?.[0]?.bytes, 'bytes');
console.log('   page status:', JSON.stringify(statusText));
await evaluate('window.scrollTo(0, 0)');
await sleep(700);
const { data } = await send('Page.captureScreenshot', { format: 'png' });
writeFileSync(screenshotPath, Buffer.from(data, 'base64'));
console.log('   screenshot saved:', screenshotPath);
ws.close();
if (info.request?.strength !== 0.8) { console.error('unexpected strength'); process.exitCode = 1; }
