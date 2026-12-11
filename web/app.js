/* Worker + dashboard. Loads the game in an iframe, evaluates genomes through window.GameAPI,
   reports fitness to the engine. No render() calls while training => maximum speed. */
(() => {
const $ = id => document.getElementById(id);
const Q = new URLSearchParams(location.search);
const AUTO = Q.get('auto') === '1', HEADLESS = Q.get('headless') === '1';
const WID = 'w' + Math.random().toString(36).slice(2, 7);
let info = null, api = null, running = false, watching = false;

const mc = new MessageChannel(), waiters = [];
mc.port1.onmessage = () => { const r = waiters.shift(); r && r(); };
const tick = () => new Promise(r => { waiters.push(r); mc.port2.postMessage(0); }); // not throttled in background tabs
const sleep = ms => new Promise(r => setTimeout(r, ms));
async function call(path, body) {
  const r = await fetch(path, body === undefined ? { cache: 'no-store' }
    : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  return r.json();
}
function loadGame(frame, game) {
  return new Promise((res, rej) => {
    frame.onload = () => { const g = frame.contentWindow.GameAPI; g ? res(g) : rej(new Error('window.GameAPI missing')); };
    frame.src = `/games/${game}/index.html?t=${Date.now()}`;
  });
}
function checkAPI(g) {
  for (const m of ['reset', 'step', 'getObservation', 'getFitness', 'isDone', 'getActionSpace'])
    if (typeof g[m] !== 'function') throw new Error('GameAPI.' + m + ' missing');
}

/* ---- neural net: layout identical to neuroevo/nn.py ---- */
function makePolicy(sizes, g) {
  const layers = []; let o = 0;
  for (let l = 0; l < sizes.length - 1; l++) {
    const a = sizes[l], b = sizes[l + 1];
    layers.push({ a, b, W: g.subarray(o, o + a * b), B: g.subarray(o + a * b, o + a * b + b), last: l === sizes.length - 2 });
    o += a * b + b;
  }
  return obs => {
    let x = obs;
    for (const L of layers) {
      const y = new Float32Array(L.b);
      for (let j = 0; j < L.b; j++) {
        let s = L.B[j];
        for (let i = 0; i < L.a; i++) s += x[i] * L.W[i * L.b + j];
        y[j] = L.last ? s : Math.tanh(s);
      }
      x = y;
    }
    return x;
  };
}
function toAction(out, space) {
  if (space.type === 'discrete') { let k = 0; for (let i = 1; i < out.length; i++) if (out[i] > out[k]) k = i; return k; }
  return Array.from(out, Math.tanh);
}
function evaluate(g, sizes, genome, seeds, maxSteps, space) {
  const policy = makePolicy(sizes, Float32Array.from(genome));
  let total = 0;
  try {
    for (const s of seeds) {
      g.seed && g.seed(s); g.reset();
      for (let n = 0; n < maxSteps && !g.isDone(); n++) g.step(toAction(policy(g.getObservation()), space));
      total += g.getFitness();
    }
  } catch (e) { console.error(e); return 0; }
  return total / seeds.length;
}

/* ---- training loop ---- */
async function workerLoop() {
  while (running) {
    const job = await call('/api/job');
    if (job.wait) { if (job.done) { $('status').textContent = '✅ finished (max generations reached)'; running = false; break; } await sleep(250); continue; }
    const results = [];
    for (const j of job.jobs) {
      if (!running) return;
      results.push({ id: j.id, fitness: evaluate(api, job.sizes, j.genome, job.seeds, job.max_steps, job.action) });
      await tick();
    }
    await call('/api/result', { gen: job.gen, results });
    $('status').textContent = `worker ${WID} running…`;
  }
  $('btnRun').textContent = '▶ Start training';
}
async function boot() {
  info = await call('/api/info');
  $('game').textContent = info.game;
  api = await loadGame($('train'), info.game);
  checkAPI(api); api.reset();
  if (!info.ready) await call('/api/register', { obs_size: api.getObservation().length, action: api.getActionSpace() });
  $('status').textContent = 'ready';
  if (AUTO) toggleRun();
}
function toggleRun() {
  running = !running;
  $('btnRun').textContent = running ? '⏸ Stop worker' : '▶ Start training';
  if (running) workerLoop();
}

/* ---- dashboard ---- */
function drawChart(hist) {
  const c = $('chart'), ctx = c.getContext('2d'), W = c.width, H = c.height;
  ctx.clearRect(0, 0, W, H);
  if (!hist || hist.length < 2) return;
  const bests = hist.map(h => h.best), avgs = hist.map(h => h.avg);
  const mx = Math.max(...bests, ...avgs, 1), mn = Math.min(...bests, ...avgs, 0);
  const sx = W / (hist.length - 1), sy = H / (mx - mn + 1e-9);
  const line = (arr, col) => {
    ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath();
    arr.forEach((v, i) => { const x = i * sx, y = H - (v - mn) * sy; i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
    ctx.stroke();
  };
  line(avgs, '#4aa3ff'); line(bests, '#3ddc84');
}
async function poll() {
  try {
    const s = await call('/api/state');
    if (!s.ready) return;
    $('gen').textContent = s.gen;
    $('eval').textContent = (s.pop || 0) + '/' + (s.pop || 0);
    if (s.best) $('bestever').textContent = s.best.fitness.toFixed(1);
    if (s.history && s.history.length) {
      const last = s.history[s.history.length - 1];
      $('lbest').textContent = last.best.toFixed(1);
      $('lavg').textContent = last.avg.toFixed(1);
      drawChart(s.history);
    }
    if (s.sizes) $('net').textContent = s.sizes.join('→');
  } catch (e) {}
}
async function toggleWatch() {
  watching = !watching;
  $('watchBox').style.display = watching ? 'flex' : 'none';
  if (!watching) return;
  const best = await call('/api/best');
  if (!best || !best.genome) { $('status').textContent = 'no best genome yet'; return; }
  const g = await loadGame($('watch'), info.game);
  const policy = makePolicy(best.sizes, Float32Array.from(best.genome));
  const space = best.action;
  g.reset();
  const loop = async () => {
    while (watching && !g.isDone()) {
      g.step(toAction(policy(g.getObservation()), space));
      g.render && g.render();
      $('wscore').textContent = g.getFitness().toFixed(0);
      await sleep(30);
    }
  };
  loop();
}
$('btnRun').onclick = toggleRun;
$('btnWatch').onclick = toggleWatch;
if (HEADLESS) $('controls').style.display = 'none';
boot().catch(e => { $('status').textContent = '❌ ' + e.message; });
setInterval(poll, 1000); poll();
})();
