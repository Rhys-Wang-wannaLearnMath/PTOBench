'use strict';

const fs = require('node:fs');
const http = require('node:http');
const net = require('node:net');
const path = require('node:path');

const config = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const { chromium } = require(config.playwright);
const uiRoot = '/runtime/ui';
const traceBuffer = fs.readFileSync(config.trace);
const contentTypes = {
  '.css': 'text/css', '.html': 'text/html; charset=utf-8', '.js': 'text/javascript',
  '.json': 'application/json', '.png': 'image/png', '.wasm': 'application/wasm',
  '.woff2': 'font/woff2',
};
let browser;
let result;
let blockedExternalRequests = 0;

function externalNetworkProbe() {
  return new Promise((resolve) => {
    const socket = net.createConnection({ host: '1.1.1.1', port: 443, timeout: 1500 });
    socket.once('connect', () => { socket.destroy(); resolve('connected'); });
    socket.once('error', (error) => resolve(error.code));
    socket.once('timeout', () => { socket.destroy(); resolve('timeout'); });
  });
}

function makeHostPage(base) {
  const route = new URLSearchParams({ mode: 'embedded',
    startupCommands: JSON.stringify(config.commands) });
  const src = `${base}/#!/?${route.toString()}`;
  const safeTitle = JSON.stringify(config.trace_name).replaceAll('<', '\\u003c');
  return `<!doctype html><meta charset="utf-8"><title>Perfetto capture</title>
    <style>html,body{margin:0;width:100%;height:100%;overflow:hidden}iframe{border:0;width:100%;height:100%}</style>
    <iframe id="perfetto" src="${src}"></iframe><script>
    const frame=document.querySelector('#perfetto');let timer;
    window.__tracePosted=new Promise((resolve,reject)=>{
      const timeout=setTimeout(()=>reject(new Error('Perfetto UI did not answer PING')),15000);
      const onMessage=async(event)=>{
        if(event.source===frame.contentWindow&&event.data==='PONG'){
          clearInterval(timer);clearTimeout(timeout);window.removeEventListener('message',onMessage);
          try{const buffer=await(await fetch('/trace.json')).arrayBuffer();
            frame.contentWindow.postMessage({perfetto:{buffer,title:${safeTitle},localOnly:true,shareable:false,downloadable:false,keepApiOpen:true}},'*');
            resolve(true);
          }catch(error){reject(error)}
        }
      };
      window.addEventListener('message',onMessage);
      timer=setInterval(()=>frame.contentWindow.postMessage('PING','*'),100);
    });</script>`;
}

const server = http.createServer((request, response) => {
  const url = new URL(request.url, 'http://127.0.0.1');
  if (url.pathname === '/host') {
    response.writeHead(200, { 'content-type': 'text/html; charset=utf-8' });
    response.end(makeHostPage(`http://127.0.0.1:${server.address().port}`));
    return;
  }
  if (url.pathname === '/trace.json') {
    response.writeHead(200, { 'content-type': 'application/json', 'cache-control': 'no-store' });
    response.end(traceBuffer);
    return;
  }
  const relative = decodeURIComponent(url.pathname === '/' ? '/index.html' : url.pathname);
  const file = path.resolve(uiRoot, `.${relative}`);
  if (!file.startsWith(`${uiRoot}${path.sep}`)) {
    response.writeHead(404).end();
    return;
  }
  try {
    const body = fs.readFileSync(file);
    response.writeHead(200, { 'content-type': contentTypes[path.extname(file)] || 'application/octet-stream',
      'cache-control': 'no-store' });
    response.end(body);
  } catch {
    response.writeHead(404).end('Not found');
  }
});

async function main() {
  server.listen(0, '127.0.0.1');
  await new Promise((resolve, reject) => {
    server.once('listening', resolve);
    server.once('error', reject);
  });
  const origin = `http://127.0.0.1:${server.address().port}`;
  browser = await chromium.launch({ headless: true, executablePath: config.browser,
    args: ['--no-sandbox', '--disable-gpu', '--disable-background-networking',
      '--disable-component-update', '--disable-sync', '--no-first-run'] });
  const context = await browser.newContext({ viewport: {
    width: config.viewport_width, height: config.viewport_height },
    deviceScaleFactor: 1 });
  await context.grantPermissions(['clipboard-read', 'clipboard-write'], { origin });
  const page = await context.newPage();
  page.on('request', (request) => {
    if (!request.url().startsWith(`${origin}/`)) blockedExternalRequests++;
  });
  await context.route('**/*', async (route) => {
    if (route.request().url().startsWith(`${origin}/`)) await route.continue();
    else await route.abort('blockedbyclient');
  });
  await page.goto(`${origin}/host`, { waitUntil: 'load', timeout: 30000 });
  await page.evaluate(() => window.__tracePosted);
  const frame = page.frames().find((candidate) => candidate.url().includes('mode=embedded'));
  if (!frame) throw new Error('Perfetto embedded UI frame did not load');
  await frame.locator('.pf-timeline-page').waitFor({ state: 'visible', timeout: 60000 });
  let trackUiMapping = { status: 'not_requested', requested_track_ids: [], tracks: [] };
  if ((config.track_ids || []).length > 0) {
    trackUiMapping = await frame.evaluate(async (requestedIds) => {
      const ctx = window.ctx;
      if (!ctx?.tracks?.getAllTracks || !ctx?.currentWorkspace) {
        return { status: 'unavailable', requested_track_ids: requestedIds, tracks: [] };
      }
      const uiTracks = ctx.tracks.getAllTracks();
      const trackNodes = () => ctx.currentWorkspace.flatTracks;
      const currentUris = new Set(trackNodes().map((node) => node.uri));
      const matches = requestedIds.map((trackId) => {
        const models = uiTracks.filter((track) =>
          currentUris.has(track.uri)
          && track.tags?.trackIds?.some((id) => String(id) === trackId));
        for (const model of models) {
          const node = trackNodes().find((candidate) => candidate.uri === model.uri);
          if (!node) continue;
          for (const ancestor of node.getAncestors().reverse()) ancestor.expand();
          node.expand();
        }
        return { track_id: trackId, models };
      });
      await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
      return {
        status: 'available',
        requested_track_ids: requestedIds,
        tracks: matches.map(({ track_id, models }) => {
          const mappedUiTracks = models.map((model) => {
            const node = trackNodes().find((candidate) => candidate.uri === model.uri);
            const row = node && document.getElementById(String(node.id));
            const rect = row?.getBoundingClientRect();
            const style = row ? getComputedStyle(row) : null;
            const visible = Boolean(row && rect.width > 0 && rect.height > 0
              && rect.top < innerHeight && rect.bottom > 0
              && style.display !== 'none' && style.visibility !== 'hidden');
            return {
              ui_track_id: node ? String(node.id) : null,
              name: node?.name || model.name,
              uri: model.uri,
              full_path: node?.fullPath || [],
              sql_track_ids: (model.tags?.trackIds || []).map(String),
              expanded: Boolean(node?.expanded),
              visible,
            };
          });
          return {
            track_id,
            status: mappedUiTracks.some((track) => track.visible)
              ? 'resolved' : mappedUiTracks.length > 0 ? 'not_visible' : 'not_found',
            ui_tracks: mappedUiTracks,
          };
        }),
      };
    }, config.track_ids);
  }
  const windowRequest = config.start_ns === null ? null : {
    timeStart: Number(config.start_ns) / 1_000_000_000,
    timeEnd: Number(config.end_ns) / 1_000_000_000,
    viewPercentage: 1,
  };
  if (windowRequest !== null) {
    await page.evaluate((request) => {
      document.querySelector('#perfetto').contentWindow.postMessage({ perfetto: request }, '*');
    }, windowRequest);
    await frame.evaluate(() => new Promise((resolve) =>
      requestAnimationFrame(() => requestAnimationFrame(resolve))));
  }
  await page.waitForTimeout(500);
  let copiedWindow = null;
  let copiedWindowError = null;
  try {
    await frame.evaluate(() => window.focus());
    await page.keyboard.press('Control+Shift+P');
    const commandInput = frame.locator('input[placeholder="Filter commands..."]');
    await commandInput.waitFor({ state: 'visible', timeout: 5000 });
    await page.evaluate(() => navigator.clipboard.writeText('perfetto-window-readback-sentinel'));
    await commandInput.fill('Copy selected time window to clipboard');
    const copyCommand = frame.getByText('Copy selected time window to clipboard', { exact: true });
    await copyCommand.waitFor({ state: 'visible', timeout: 5000 });
    await copyCommand.click();
    await page.waitForFunction(async () => {
      const value = await navigator.clipboard.readText();
      return /^ts >= -?\d+ and ts < -?\d+$/.test(value);
    }, undefined, { timeout: 5000 });
    copiedWindow = await page.evaluate(() => navigator.clipboard.readText());
  } catch (error) {
    copiedWindowError = String(error);
    // Keep a usable screenshot if this UI build cannot provide its copy command.
  }
  const commandInput = frame.locator('input[placeholder="Filter commands..."]');
  if (await commandInput.isVisible()) await commandInput.press('Escape');
  await frame.evaluate(() => new Promise((resolve) =>
    requestAnimationFrame(() => requestAnimationFrame(resolve))));
  const png = await page.screenshot({ path: config.output });
  const externalProbe = await externalNetworkProbe();
  if (externalProbe === 'connected') throw new Error('external network is reachable inside browser sandbox');
  result = { trace_loaded: true, ui_build: config.ui_build,
    ui_window_api_request: windowRequest,
    copied_window: copiedWindow,
    copied_window_error: copiedWindowError,
    browser_version: await browser.version(), node_version: process.version,
    blocked_external_requests: blockedExternalRequests,
    external_network_probe: externalProbe, screenshot_bytes: png.length,
    track_ui_mapping: trackUiMapping };
}

main().catch((error) => {
  process.stderr.write(`${error.stack || error}\n`);
  process.exitCode = 1;
}).finally(async () => {
  if (browser) await browser.close();
  if (server.listening) await new Promise((resolve) => server.close(resolve));
  if (result) {
    result.browser_closed = !browser || !browser.isConnected();
    result.local_server_closed = !server.listening;
    process.stdout.write(JSON.stringify(result));
  }
});
