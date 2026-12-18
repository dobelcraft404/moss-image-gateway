// Optional developer helper: capture the gateway UI with headless Chrome over CDP.
// Requires Node >= 22 (global WebSocket/fetch) and a Chrome started with
//   --headless=new --remote-debugging-port=9229 --window-size=1440,1120 --user-data-dir=<tmp>
// Usage: node scripts/ui_capture.mjs [baseUrl] [outDir]
import { writeFileSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';

const base = process.argv[2] || 'http://127.0.0.1:8765';
const outDir = process.argv[3] || 'screenshots';
const cdp = process.env.CDP_URL || 'http://127.0.0.1:9229';
mkdirSync(outDir, { recursive: true });

const target = await (await fetch(`${cdp}/json/new?${encodeURIComponent(base + '/ui')}`, { method: 'PUT' })).json();
const ws = new WebSocket(target.webSocketDebuggerUrl);
await new Promise((resolve, reject) => { ws.onopen = resolve; ws.onerror = reject; });
let seq = 0;
const pending = new Map();
ws.onmessage = (event) => {
  const msg = JSON.parse(event.data);
  if (msg.id && pending.has(msg.id)) {
    const { resolve, reject } = pending.get(msg.id);
    pending.delete(msg.id);
    msg.error ? reject(new Error(JSON.stringify(msg.error))) : resolve(msg.result);
  }
};
const send = (method, params = {}) => new Promise((resolve, reject) => {
  const id = ++seq;
  pending.set(id, { resolve, reject });
  ws.send(JSON.stringify({ id, method, params }));
});
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const evaluate = async (expression) => {
  const res = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
  if (res.exceptionDetails) throw new Error(JSON.stringify(res.exceptionDetails));
  return res.result?.value;
};
const shot = async (name) => {
  const { data } = await send('Page.captureScreenshot', { format: 'png' });
  const path = join(outDir, name);
  writeFileSync(path, Buffer.from(data, 'base64'));
  console.log('saved', path);
};

await send('Page.enable');
await send('Runtime.enable');
await send('Emulation.setDeviceMetricsOverride', { width: 1440, height: 1120, deviceScaleFactor: 1, mobile: false });
await send('Page.navigate', { url: base + '/ui' });

// Helpers injected into the page: Gradio 6 renders into shadow roots, so walk them.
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
  window.__texts = () => window.__deep(document, 'button, [role=tab], h1, h2, label, span').map(e => (e.innerText || '').trim()).filter(Boolean);
`;
for (let i = 0; i < 60; i++) {
  await sleep(500);
  try {
    const ready = await evaluate(`(() => { ${helpers}; return window.__texts().some(t => t.includes('开始生成')) && window.__deep(document, 'button').length > 3; })()`);
    if (ready) break;
  } catch { /* navigation in progress */ }
}
await evaluate(`(() => { ${helpers}; return true; })()`);
await sleep(1500);

const texts = await evaluate('window.__texts()');
console.log('visible labels sample:', [...new Set(texts)].slice(0, 40).join(' | '));
const layout = await evaluate(`(() => {
  const root = document.documentElement;
  const tabs = window.__deep(document, 'button[role=tab]').map(e => ({ text: (e.innerText || '').trim(), rect: e.getBoundingClientRect().toJSON() }));
  const buttons = window.__deep(document, 'button').map(e => (e.innerText || '').trim()).filter(t => t.includes('生成') || t.includes('下载'));
  return { innerWidth: innerWidth, innerHeight: innerHeight, docScrollWidth: root.scrollWidth, docScrollHeight: root.scrollHeight, bodyScrollWidth: document.body.scrollWidth, tabs, buttons };
})()`);
console.log('layout txt2img:', JSON.stringify(layout, null, 1));
await shot('01-txt2img.png');

// Switch to the img2img tab with real mouse input (Gradio/Svelte tabs react to
// pointer events, not to a synthetic DOM .click()).
const clickAt = async (x, y) => {
  await send('Input.dispatchMouseEvent', { type: 'mouseMoved', x, y });
  await send('Input.dispatchMouseEvent', { type: 'mousePressed', x, y, button: 'left', clickCount: 1 });
  await send('Input.dispatchMouseEvent', { type: 'mouseReleased', x, y, button: 'left', clickCount: 1 });
};
const img2imgTab = layout.tabs.find(t => t.text === '图生图');
if (!img2imgTab) throw new Error('img2img tab not found');
await clickAt(img2imgTab.rect.x + img2imgTab.rect.width / 2, img2imgTab.rect.y + img2imgTab.rect.height / 2);
const clicked = true;
console.log('clicked img2img tab at', Math.round(img2imgTab.rect.x + img2imgTab.rect.width / 2), Math.round(img2imgTab.rect.y + img2imgTab.rect.height / 2));
await sleep(1800);
const layout2 = await evaluate(`(() => {
  const labels = window.__texts();
  const imgs = window.__deep(document, 'input[type=file]').length;
  const rangeInputs = window.__deep(document, 'input[type=range]');
  const sliders = rangeInputs.map(e => e.value);
  const root = document.documentElement;
  return { docScrollWidth: root.scrollWidth, innerWidth, fileInputs: imgs, rangeInputCount: rangeInputs.length, sliders, hasStrength: labels.some(t => t.includes('改动强度')), hasUpload: labels.some(t => t.includes('参考图')), activeTab: window.__deep(document, 'button[role=tab]').find(e => e.getAttribute('aria-selected') === 'true')?.innerText, sample: [...new Set(labels)].filter(t => t.includes('改动') || t.includes('参考图') || t.includes('图生图') || t.includes('强度') || t.includes('上传')).slice(0, 14) };
})()`);
console.log('layout img2img:', JSON.stringify(layout2, null, 1));
await shot('02-img2img.png');

// Open the first accordion (advanced options) to verify it expands cleanly.
const acc = await evaluate(`(() => { ${helpers};
  // Gradio keeps hidden tabs mounted, so only consider the visible accordion button.
  const btn = window.__deep(document, 'button').find(e => { const r = e.getBoundingClientRect(); return r.width > 0 && r.height > 0 && ((e.innerText || '').includes('更多选项') || (e.getAttribute('aria-label') || '').includes('更多选项')); });
  if (!btn) return null; const r = btn.getBoundingClientRect(); return { x: r.x + r.width / 2, y: r.y + r.height / 2 };
})()`);
if (acc) await clickAt(acc.x, acc.y);
console.log('clicked advanced options:', Boolean(acc));
await sleep(1200);
const afterAcc = await evaluate(`(() => { const labels = window.__texts(); return [...new Set(labels)].filter(t => t.includes('负向') || t.includes('种子') || t.includes('引导') || t.includes('不想出现')).slice(0, 8); })()`);
console.log('advanced labels:', JSON.stringify(afterAcc));
await shot('03-img2img-advanced.png');

// Narrow viewport to check that Gradio stacks columns instead of overflowing.
await send('Emulation.setDeviceMetricsOverride', { width: 420, height: 900, deviceScaleFactor: 1, mobile: true });
await sleep(1800);
const narrow = await evaluate(`({ innerWidth, docScrollWidth: document.documentElement.scrollWidth, bodyScrollWidth: document.body.scrollWidth })`);
console.log('layout narrow:', JSON.stringify(narrow));
await shot('04-img2img-mobile.png');

ws.close();
process.exit(0);
