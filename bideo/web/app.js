'use strict';

const $ = (sel, el = document) => el.querySelector(sel);
const $$ = (sel, el = document) => [...el.querySelectorAll(sel)];
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

const EXAMPLES = [
  'A golden retriever leaps out of a lake and shakes off water, droplets spraying in the late afternoon sun',
  'A cyclist in a yellow raincoat rides down a rain-soaked Tokyo street at night, neon reflections rippling in puddles',
  'Close-up of a barista pouring steamed milk into a latte, a rosetta forming as steam curls in warm café light',
  'Huge waves crash against black volcanic rocks on an Icelandic beach under a moody overcast sky',
  'An old fisherman mends a net on a wooden dock at dawn while mist drifts across the calm harbor',
  'A hummingbird hovers and drinks from a red hibiscus flower, wings a blur, garden softly out of focus',
  'A snowboarder carves through fresh powder, throwing up a glittering spray of snow under a bright blue sky',
  'A chef tosses vegetables in a flaming wok in a busy restaurant kitchen, sparks and steam rising',
  'A red vintage pickup drives along a dirt road through a wheat field swaying in the wind at sunset',
  'A woman in a red coat walks through a crowded Paris street market and smiles as she picks up an orange',
  'Slow aerial view over a turquoise river winding through an autumn forest, morning fog in the valleys',
  'A lit match is struck in a dark room, the flame flaring and illuminating a man’s face',
];

const ICON = {
  download: '<svg viewBox="0 0 24 24"><path d="M12 4v11m0 0-4-4m4 4 4-4M5 20h14"/></svg>',
  reuse: '<svg viewBox="0 0 24 24"><path d="M20 11a8 8 0 0 0-14.9-4M4 4v4h4M4 13a8 8 0 0 0 14.9 4M20 20v-4h-4"/></svg>',
  extend: '<svg viewBox="0 0 24 24"><path d="M3 12h13m0 0-4-4m4 4-4 4M21 5v14"/></svg>',
  trash: '<svg viewBox="0 0 24 24"><path d="M4 7h16M10 11v6m4-6v6M6 7l1 12a2 2 0 0 0 2 2h6a2 2 0 0 0 2-2l1-12M9 7V4h6v3"/></svg>',
  stop: '<svg viewBox="0 0 24 24"><rect x="6" y="6" width="12" height="12" rx="2"/></svg>',
  play: '<svg viewBox="0 0 24 24"><path d="M8 5v14l11-7z"/></svg>',
  warn: '<svg viewBox="0 0 24 24"><path d="M12 9v4m0 4h.01M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/></svg>',
};

const state = {
  sys: null,
  mode: 't2v',
  imageFile: null,
  imageUrl: null,
  extend: null,
  aspect: '16:9',
  quality: 'standard',
  enhance: 'smart',
  count: 1,
  durationTouched: false,
  jobs: [],
  cards: new Map(),
  statuses: new Map(),
  pollTimer: null,
  viewerId: null,
};

const ACTIVE = new Set(['queued', 'running']);

// ------------------------------------------------------------------ helpers

async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  let data = null;
  try { data = await res.json(); } catch { /* not JSON */ }
  if (!res.ok) {
    const detail = data && data.detail;
    throw new Error(typeof detail === 'string' ? detail : `Request failed (${res.status})`);
  }
  return data;
}

function toast(message, kind = '') {
  const el = document.createElement('div');
  el.className = `toast ${kind}`;
  el.textContent = message;
  $('#toasts').append(el);
  setTimeout(() => el.remove(), kind === 'error' ? 8000 : 4500);
}

function fmtTime(sec) {
  if (sec == null || !isFinite(sec)) return '';
  sec = Math.max(0, Math.round(sec));
  if (sec < 60) return `${sec}s`;
  const m = Math.floor(sec / 60), s = sec % 60;
  if (m < 60) return `${m}m ${String(s).padStart(2, '0')}s`;
  return `${Math.floor(m / 60)}h ${String(m % 60).padStart(2, '0')}m`;
}

const fmtSecs = (s) => `${Math.round(Number(s) * 10) / 10}s`;

const modelSpec = (key) => state.sys?.models.find((m) => m.key === key);
const currentMode = () => (state.mode === 'i2v' || state.extend ? 'i2v' : 't2v');

function selectedSpec() {
  const key = $('#model').value;
  return modelSpec(key === 'auto' ? state.sys.auto[currentMode()] : key);
}

function syncChips(container, value) {
  $$('button[data-value]', container).forEach((b) => {
    b.setAttribute('role', 'radio');
    b.setAttribute('aria-checked', String(b.dataset.value === String(value)));
  });
}

function setupChips(container, key, onChange) {
  container.addEventListener('click', (e) => {
    const b = e.target.closest('button[data-value]');
    if (!b || b.disabled) return;
    state[key] = key === 'count' ? Number(b.dataset.value) : b.dataset.value;
    syncChips(container, state[key]);
    if (onChange) onChange();
  });
  syncChips(container, state[key]);
}

// ------------------------------------------------------------------ system status

async function loadSystem() {
  try {
    state.sys = await api('/api/system');
  } catch (e) {
    $('#status-text').textContent = 'Server offline';
    $('#status-pill').className = 'pill status warn';
    setTimeout(loadSystem, 3000);
    return;
  }
  renderStatus();
  const fill = (sel, entries) => {
    const el = $(sel);
    const prev = el.value;
    el.innerHTML = Object.entries(entries).map(([k, v]) => `<option value="${esc(k)}">${esc(v)}</option>`).join('');
    if (prev && entries[prev]) el.value = prev;
  };
  fill('#style', state.sys.styles);
  fill('#camera', state.sys.cameras);
  if (!$('#style').dataset.init) { $('#style').value = 'cinematic'; $('#style').dataset.init = '1'; }
  refreshModelUI();
}

function renderStatus() {
  const hw = state.sys.hardware;
  const pill = $('#status-pill');
  pill.className = `pill status ${hw.ai_ready ? 'ok' : 'warn'}`;
  let text;
  if (hw.ai_ready) text = hw.gpu ? `${hw.gpu} · ${hw.vram_gb} GB` : 'AI engine ready (CPU)';
  else if (!hw.torch) text = 'Preview mode · AI engine not installed';
  else text = 'No GPU · Preview mode';
  $('#status-text').textContent = text;
  const loaded = state.sys.loaded ? `\nLoaded: ${modelSpec(state.sys.loaded.model)?.name || state.sys.loaded.model} (offload: ${state.sys.loaded.offload})` : '';
  const ram = hw.ram_gb ? ` · ${hw.ram_gb} GB RAM${hw.low_ram ? ' (low-RAM mode)' : ''}` : '';
  pill.title = `torch ${hw.torch || '—'} · diffusers ${hw.diffusers || '—'} · device ${hw.device}${ram}${loaded}`;

  const notice = $('#notice');
  if (hw.notes.length) {
    notice.innerHTML = `${ICON.warn}<div>${hw.notes.map((n) => `<p>${esc(n)}</p>`).join('')}</div>`;
    notice.hidden = false;
  } else notice.hidden = true;
}

$('#status-pill').addEventListener('click', () => {
  if (!state.sys) return;
  const hw = state.sys.hardware;
  const loaded = state.sys.loaded ? `${modelSpec(state.sys.loaded.model)?.name} loaded (${state.sys.loaded.offload} offload)` : 'no model loaded';
  toast(`${hw.gpu || 'No GPU'} · ${hw.device.toUpperCase()} · ${loaded}`);
});

// ------------------------------------------------------------------ composer

function refreshModelUI() {
  if (!state.sys) return;
  const mode = currentMode();
  const sel = $('#model');
  const prev = sel.value || 'auto';
  const autoSpec = modelSpec(state.sys.auto[mode]);
  const opts = [`<option value="auto">Auto · ${esc(autoSpec?.name || '')}</option>`];
  for (const m of state.sys.models) {
    let note = '';
    let disabled = false;
    if (!m.modes.includes(mode)) { note = mode === 'i2v' ? ' (text only)' : ' (image only)'; disabled = true; }
    else if (!m.available) { note = ' (needs GPU)'; disabled = true; }
    else if (m.fit === 'offload') note = ' · CPU offload';
    else if (m.fit === 'slow') note = ' · very slow here';
    opts.push(`<option value="${esc(m.key)}"${disabled ? ' disabled' : ''}>${esc(m.name + note)}</option>`);
  }
  sel.innerHTML = opts.join('');
  const prevOpt = $$('option', sel).find((o) => o.value === prev && !o.disabled);
  sel.value = prevOpt ? prev : 'auto';

  const spec = selectedSpec();
  const hint = $('#model-hint');
  if (spec) {
    hint.textContent = `${spec.tagline} · up to ${spec.max_seconds}s at ${spec.fps} fps`;
    hint.classList.toggle('warn', spec.fit === 'slow');
    const range = $('#duration');
    range.max = String(spec.max_seconds);
    if (!state.durationTouched) range.value = String(spec.default_seconds);
    if (Number(range.value) > spec.max_seconds) range.value = String(spec.max_seconds);
    updateDuration();
  }

  // Aspect chips: "Match image" only makes sense with a start frame.
  const aspects = (mode === 'i2v' ? ['auto'] : []).concat(state.sys.aspects);
  if (!aspects.includes(state.aspect)) state.aspect = mode === 'i2v' ? 'auto' : '16:9';
  const chips = $('#aspect-chips');
  chips.innerHTML = aspects.map((a) => `<button type="button" data-value="${a}">${a === 'auto' ? 'Match image' : a}</button>`).join('');
  syncChips(chips, state.aspect);

  $('#dropzone').hidden = !(state.mode === 'i2v' && !state.extend);
  $('#extend-chip').hidden = !state.extend;
  $('#generate-label').textContent = state.extend ? 'Extend video' : state.count > 1 ? `Generate ${state.count} videos` : 'Generate video';
}

function updateDuration() {
  const v = Number($('#duration').value);
  $('#duration-out').textContent = `${v % 1 ? v.toFixed(1) : v}s`;
}

function setMode(mode, { keepExtend = false } = {}) {
  if (!keepExtend && state.extend) clearExtend(false);
  state.mode = mode;
  $$('.segmented button').forEach((b) => b.setAttribute('aria-selected', String(b.dataset.mode === mode)));
  if (mode === 'i2v' && state.aspect !== 'auto') state.aspect = 'auto';
  if (mode === 't2v' && state.aspect === 'auto') state.aspect = '16:9';
  refreshModelUI();
}

function setImage(file) {
  if (state.imageUrl) URL.revokeObjectURL(state.imageUrl);
  state.imageFile = null;
  state.imageUrl = null;
  if (file) {
    if (!file.type.startsWith('image/')) { toast('Please choose an image file (JPG, PNG or WebP).', 'error'); return; }
    if (file.size > 25 * 1024 * 1024) { toast('That image is over 25 MB.', 'error'); return; }
    state.imageFile = file;
    state.imageUrl = URL.createObjectURL(file);
    $('#image-preview').src = state.imageUrl;
  }
  $('.dz-empty').hidden = !!file;
  $('.dz-preview').hidden = !file;
  if (!file) $('#image-input').value = '';
}

function startExtend(job) {
  state.extend = job;
  $('#extend-thumb').src = job.poster || '';
  setMode('i2v', { keepExtend: true });
  $('#prompt').value = job.request.prompt || '';
  updateCount();
  focusComposer();
  toast('Describe what happens next, then press Extend video.');
}

function clearExtend(refresh = true) {
  state.extend = null;
  if (refresh) refreshModelUI();
}

function updateCount() {
  $('#char-count').textContent = String($('#prompt').value.length);
}

function focusComposer() {
  if (window.matchMedia('(max-width: 960px)').matches) $('.composer').scrollIntoView({ behavior: 'smooth' });
  $('#prompt').focus();
}

async function onEnhance() {
  const btn = $('#enhance-btn');
  const prompt = $('#prompt').value.trim();
  if (!prompt && currentMode() === 't2v') { toast('Write a short idea first. Enhance turns it into a detailed shot.'); return; }
  btn.classList.add('busy');
  try {
    const r = await api('/api/enhance', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        prompt, style: $('#style').value, camera: $('#camera').value,
        mode: currentMode(), method: state.enhance === 'ai' ? 'ai' : 'smart',
      }),
    });
    $('#prompt').value = r.prompt;
    updateCount();
    state.enhance = 'off';
    syncChips($('#enhance-chips'), 'off');
    toast(r.note || 'Prompt enhanced. Auto-enhance is now off so it isn’t applied twice.', 'ok');
  } catch (e) {
    toast(e.message, 'error');
  } finally {
    btn.classList.remove('busy');
  }
}

async function onGenerate() {
  if (!state.sys) return;
  const mode = currentMode();
  const prompt = $('#prompt').value.trim();
  if (mode === 'i2v' && !state.imageFile && !state.extend) { toast('Add a start image, or switch to Text to video.', 'error'); return; }
  if (mode === 't2v' && !prompt) { toast('Describe the video you want first.', 'error'); $('#prompt').focus(); return; }

  const params = {
    prompt,
    model: $('#model').value,
    aspect_ratio: state.aspect,
    duration: Number($('#duration').value),
    quality: state.quality,
    style: $('#style').value,
    camera: $('#camera').value,
    enhance: state.enhance,
    smooth: $('#smooth').checked,
    count: state.extend ? 1 : state.count,
  };
  const num = (id) => { const v = $(id).value.trim(); return v === '' ? null : Number(v); };
  if (num('#seed') !== null) params.seed = num('#seed');
  if (num('#steps') !== null) params.steps = num('#steps');
  if (num('#guidance') !== null) params.guidance = num('#guidance');
  const neg = $('#negative').value.trim();
  if (neg) params.negative_prompt = neg;
  if (state.extend) params.extend_from = state.extend.id;

  const fd = new FormData();
  fd.append('params', JSON.stringify(params));
  if (mode === 'i2v' && state.imageFile && !state.extend) fd.append('image', state.imageFile);

  const btn = $('#generate-btn');
  btn.disabled = true;
  try {
    const r = await api('/api/jobs', { method: 'POST', body: fd });
    const n = r.jobs.length;
    toast(n > 1 ? `${n} videos added to the queue` : 'Added to the queue', 'ok');
    if (state.extend) clearExtend();
    schedulePoll(0);
  } catch (e) {
    toast(e.message, 'error');
  } finally {
    btn.disabled = false;
  }
}

// ------------------------------------------------------------------ gallery

function jobAspect(job) {
  if (job.plan) return `${job.plan.width} / ${job.plan.height}`;
  const a = job.request.aspect_ratio;
  return a && a !== 'auto' ? a.replace(':', ' / ') : '16 / 9';
}

function promptText(job) {
  return job.request.prompt || (job.mode === 'i2v' ? 'Animate image' : '');
}

function signature(job) {
  return [job.status, job.stage, job.step, job.total_steps, Math.round(job.eta || 0), job.video, job.plan ? 1 : 0, job.warning].join('|');
}

function renderGallery() {
  const grid = $('#grid');
  const jobs = state.jobs;
  $('#empty').hidden = jobs.length > 0;
  $('#gallery-count').textContent = jobs.length ? `${jobs.length} ${jobs.length === 1 ? 'video' : 'videos'}` : '';
  const seen = new Set();
  const queued = jobs.filter((j) => j.status === 'queued').sort((a, b) => a.created - b.created).map((j) => j.id);
  jobs.forEach((job, i) => {
    seen.add(job.id);
    let entry = state.cards.get(job.id);
    if (!entry) {
      entry = { el: document.createElement('article'), sig: '', status: '' };
      entry.el.className = 'card';
      entry.el.dataset.id = job.id;
      state.cards.set(job.id, entry);
    }
    job._queuePos = queued.indexOf(job.id) + 1;
    const sig = signature(job) + '|' + job._queuePos;
    if (entry.sig !== sig) { updateCard(entry, job); entry.sig = sig; }
    if (grid.children[i] !== entry.el) grid.insertBefore(entry.el, grid.children[i] || null);
  });
  for (const [id, entry] of state.cards) {
    if (!seen.has(id)) { entry.el.remove(); state.cards.delete(id); }
  }

  const active = jobs.filter((j) => ACTIVE.has(j.status));
  const pill = $('#queue-pill');
  pill.hidden = active.length === 0;
  pill.textContent = active.length ? `${active.length} rendering` : '';
  const running = active.find((j) => j.status === 'running');
  document.title = running && running.total_steps ? `(${Math.round(running.progress * 100)}%) Bideo Studio` : 'Bideo Studio';
}

function updateCard(entry, job) {
  const el = entry.el;
  el.className = `card ${job.status}`;
  const statusChanged = entry.status !== job.status || entry.video !== job.video;
  if (statusChanged || !el.firstChild) {
    el.innerHTML = `<div class="media"></div><div class="card-body"><p class="card-prompt"></p><div class="meta"></div><p class="warning" hidden></p><div class="actions"></div></div>`;
    buildMedia($('.media', el), job);
    buildActions($('.actions', el), job);
    entry.status = job.status;
    entry.video = job.video;
  }
  $('.media', el).style.aspectRatio = jobAspect(job);
  const p = $('.card-prompt', el);
  p.textContent = promptText(job) || 'Untitled';
  p.classList.toggle('empty', !job.request.prompt);
  p.title = job.request.prompt || '';

  const plan = job.plan || {};
  const meta = [job.model_name];
  if (plan.width) meta.push(`${plan.width}×${plan.height}`);
  const secs = job.seconds || plan.seconds;
  if (secs) meta.push(fmtSecs(secs));
  if (job.request.extend_from) meta.push('extended');
  meta.push(`seed ${job.request.seed}`);
  if (job.status === 'done' && job.started && job.finished) meta.push(`made in ${fmtTime(job.finished - job.started)}`);
  $('.meta', el).innerHTML = meta.map((m) => `<span>${esc(m)}</span>`).join('');
  const warn = $('.warning', el);
  warn.hidden = !job.warning;
  warn.textContent = job.warning || '';

  if (ACTIVE.has(job.status)) updateProgress($('.media', el), job);
}

function buildMedia(media, job) {
  const bg = job.poster || job.input_image;
  if (job.status === 'done') {
    media.innerHTML = `
      <video muted loop playsinline preload="none" poster="${esc(job.poster)}" src="${esc(job.video)}"></video>
      <div class="play-hint"><span>${ICON.play}</span></div>
      <div class="badges"><span class="badge">${esc(fmtSecs(job.seconds))}</span><span class="badge">${job.mode === 'i2v' ? 'Image → Video' : 'Text → Video'}</span></div>`;
    const video = $('video', media);
    media.addEventListener('mouseenter', () => { video.play().then(() => media.classList.add('playing')).catch(() => {}); });
    media.addEventListener('mouseleave', () => { video.pause(); media.classList.remove('playing'); });
    media.addEventListener('click', () => openViewer(job.id));
    return;
  }
  const bgHtml = bg ? `<img class="blur" src="${esc(bg)}" alt="">` : '';
  if (ACTIVE.has(job.status)) {
    media.innerHTML = `${bgHtml}
      <div class="progress-overlay"><div class="ring indeterminate" data-label=""></div><div class="stage"></div><div class="sub"></div></div>
      <div class="bar"><i style="width:0%"></i></div>`;
  } else if (job.status === 'failed') {
    media.innerHTML = `${bgHtml}<div class="failed-overlay"><strong>Generation failed</strong><span>${esc(job.error || 'Unknown error')}</span></div>`;
  } else {
    media.innerHTML = `${bgHtml}<div class="cancelled-overlay">Cancelled</div>`;
  }
}

function updateProgress(media, job) {
  const ring = $('.ring', media);
  if (!ring) return;
  const determinate = job.status === 'running' && job.total_steps > 0 && /^(Generating|Rendering)/.test(job.stage);
  const pct = Math.round((job.progress || 0) * 100);
  ring.classList.toggle('indeterminate', !determinate);
  ring.style.setProperty('--p', determinate ? pct : 0);
  ring.dataset.label = determinate ? `${pct}%` : '';
  $('.stage', media).textContent = job.status === 'queued'
    ? (job._queuePos > 1 ? `In queue · #${job._queuePos}` : 'Up next')
    : job.stage;
  let sub = '';
  if (determinate) {
    sub = `Step ${job.step} of ${job.total_steps}`;
    if (job.eta) sub += ` · about ${fmtTime(job.eta)} left`;
  } else if (job.status === 'running' && job.started) {
    sub = `${fmtTime(Date.now() / 1000 - job.started)} elapsed`;
  }
  $('.sub', media).textContent = sub;
  $('.bar > i', media).style.width = `${determinate ? pct : 0}%`;
}

function buildActions(actions, job) {
  const btn = (action, icon, label, cls = '') => `<button type="button" data-action="${action}" class="${cls}" title="${label}">${icon}<span>${label}</span></button>`;
  if (ACTIVE.has(job.status)) {
    actions.innerHTML = btn('cancel', ICON.stop, 'Cancel', 'danger');
  } else if (job.status === 'done') {
    actions.innerHTML = `<a href="${esc(job.video)}" download="bideo-${esc(job.id)}.mp4" title="Download">${ICON.download}<span>Save</span></a>`
      + btn('reuse', ICON.reuse, 'Reuse') + btn('extend', ICON.extend, 'Extend') + btn('delete', ICON.trash, 'Delete', 'danger');
  } else {
    actions.innerHTML = btn('reuse', ICON.reuse, 'Reuse') + btn('delete', ICON.trash, 'Delete', 'danger');
  }
}

async function handleAction(action, id) {
  const job = state.jobs.find((j) => j.id === id);
  if (!job) return;
  try {
    if (action === 'cancel') {
      await api(`/api/jobs/${id}/cancel`, { method: 'POST' });
      schedulePoll(0);
    } else if (action === 'delete') {
      if (!confirm('Delete this video? This can’t be undone.')) return;
      await api(`/api/jobs/${id}`, { method: 'DELETE' });
      if (state.viewerId === id) $('#viewer').close();
      state.jobs = state.jobs.filter((j) => j.id !== id);
      renderGallery();
    } else if (action === 'reuse') {
      if ($('#viewer').open) $('#viewer').close();
      await reuse(job);
    } else if (action === 'extend') {
      if ($('#viewer').open) $('#viewer').close();
      startExtend(job);
    }
  } catch (e) {
    toast(e.message, 'error');
  }
}

async function reuse(job) {
  const r = job.request;
  const source = r.extend_from && state.jobs.find((j) => j.id === r.extend_from && j.status === 'done');
  if (source) {
    startExtend(source);
  } else if (job.mode === 'i2v' && job.input_image) {
    setMode('i2v');
    try {
      const blob = await (await fetch(job.input_image)).blob();
      setImage(new File([blob], 'start-frame.png', { type: blob.type || 'image/png' }));
    } catch { toast('Couldn’t load the original start image.', 'error'); }
  } else {
    setMode('t2v');
  }
  $('#prompt').value = r.prompt || '';
  updateCount();
  state.quality = r.quality; syncChips($('#quality-chips'), r.quality);
  state.enhance = r.enhance; syncChips($('#enhance-chips'), r.enhance);
  state.count = 1; syncChips($('#count-chips'), 1);
  $('#style').value = r.style;
  $('#camera').value = r.camera;
  $('#smooth').checked = !!r.smooth;
  $('#seed').value = r.seed ?? '';
  $('#steps').value = r.steps ?? '';
  $('#guidance').value = r.guidance ?? '';
  $('#negative').value = r.negative_prompt ?? '';
  state.aspect = r.aspect_ratio;
  $('#model').value = r.model;
  refreshModelUI();
  $('#duration').value = String(r.duration);
  state.durationTouched = true;
  refreshModelUI();
  focusComposer();
  toast('Settings loaded. The seed is kept so you can reproduce it; clear it for a fresh variation.');
}

// ------------------------------------------------------------------ viewer

function openViewer(id) {
  const job = state.jobs.find((j) => j.id === id);
  if (!job || job.status !== 'done') return;
  state.viewerId = id;
  const video = $('#viewer-video');
  video.poster = job.poster || '';
  video.src = job.video;
  $('#viewer-prompt').textContent = promptText(job) || 'Untitled';
  $('#viewer-final').textContent = job.final_prompt || '';
  $('#viewer-final-wrap').hidden = !job.final_prompt || job.final_prompt === job.request.prompt;
  const p = job.plan || {};
  const rows = [
    ['Model', job.model_name],
    ['Mode', job.mode === 'i2v' ? (job.request.extend_from ? 'Extension' : 'Image → Video') : 'Text → Video'],
    ['Resolution', p.width ? `${p.width}×${p.height}` : '—'],
    ['Length', `${fmtSecs(job.seconds)} at ${job.output_fps} fps`],
    ['Frames', p.num_frames],
    ['Steps', p.steps],
    ['Guidance', p.guidance],
    ['Seed', p.seed],
    ['Look / camera', `${state.sys?.styles[job.request.style] || job.request.style} · ${state.sys?.cameras[job.request.camera] || job.request.camera}`],
    ['Enhancer', job.enhancer],
    ['Render time', job.started && job.finished ? fmtTime(job.finished - job.started) : '—'],
    ['Created', new Date(job.created * 1000).toLocaleString()],
  ];
  $('#viewer-details').innerHTML = rows.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v ?? '—')}</dd>`).join('');
  $('#viewer-actions').innerHTML = `
    <a class="main" href="${esc(job.video)}" download="bideo-${esc(job.id)}.mp4">${ICON.download}Download MP4</a>
    <button type="button" data-action="reuse" data-id="${esc(job.id)}">${ICON.reuse}Reuse</button>
    <button type="button" data-action="extend" data-id="${esc(job.id)}">${ICON.extend}Extend</button>
    <button type="button" data-action="delete" data-id="${esc(job.id)}">${ICON.trash}Delete</button>`;
  $('#viewer').showModal();
  video.play().catch(() => {});
}

$('#viewer').addEventListener('close', () => {
  const video = $('#viewer-video');
  video.pause();
  video.removeAttribute('src');
  video.load();
  state.viewerId = null;
});
$('#viewer-close').addEventListener('click', () => $('#viewer').close());
$('#viewer').addEventListener('click', (e) => { if (e.target === $('#viewer')) $('#viewer').close(); });
$('#viewer-actions').addEventListener('click', (e) => {
  const b = e.target.closest('button[data-action]');
  if (b) handleAction(b.dataset.action, b.dataset.id);
});

// ------------------------------------------------------------------ polling

let pollInFlight = false;
let pollAgain = false;

async function poll() {
  if (pollInFlight) { pollAgain = true; return; }
  pollInFlight = true;
  clearTimeout(state.pollTimer);
  try {
    const r = await api('/api/jobs');
    for (const job of r.jobs) {
      const prev = state.statuses.get(job.id);
      if (prev && ACTIVE.has(prev) && job.status === 'done') {
        toast('Your video is ready', 'ok');
        loadSystem();
      } else if (prev && ACTIVE.has(prev) && job.status === 'failed') {
        toast(`Generation failed: ${job.error}`, 'error');
      }
      state.statuses.set(job.id, job.status);
    }
    state.jobs = r.jobs;
    renderGallery();
  } catch { /* server restarting; retry */ } finally {
    pollInFlight = false;
  }
  const active = state.jobs.some((j) => ACTIVE.has(j.status));
  const delay = pollAgain ? 0 : active ? 1000 : 5000;
  pollAgain = false;
  state.pollTimer = setTimeout(poll, delay);
}

function schedulePoll(delay) {
  clearTimeout(state.pollTimer);
  state.pollTimer = setTimeout(poll, delay);
}

// ------------------------------------------------------------------ wiring

function init() {
  $$('.segmented button').forEach((b) => b.addEventListener('click', () => setMode(b.dataset.mode)));
  setupChips($('#aspect-chips'), 'aspect');
  setupChips($('#quality-chips'), 'quality');
  setupChips($('#enhance-chips'), 'enhance');
  setupChips($('#count-chips'), 'count', refreshModelUI);

  $('#model').addEventListener('change', refreshModelUI);
  $('#duration').addEventListener('input', () => { state.durationTouched = true; updateDuration(); });
  $('#prompt').addEventListener('input', updateCount);
  $('#prompt').addEventListener('keydown', (e) => { if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) onGenerate(); });
  $('#generate-btn').addEventListener('click', onGenerate);
  $('#enhance-btn').addEventListener('click', onEnhance);
  $('#inspire-btn').addEventListener('click', () => {
    const current = $('#prompt').value;
    let pick;
    do { pick = EXAMPLES[Math.floor(Math.random() * EXAMPLES.length)]; } while (pick === current && EXAMPLES.length > 1);
    $('#prompt').value = pick;
    updateCount();
  });
  $('#extend-clear').addEventListener('click', () => clearExtend());

  const input = $('#image-input');
  const dz = $('#dropzone');
  input.addEventListener('change', () => setImage(input.files[0] || null));
  $('#image-clear').addEventListener('click', (e) => { e.preventDefault(); setImage(null); });
  ['dragenter', 'dragover'].forEach((t) => dz.addEventListener(t, (e) => { e.preventDefault(); dz.classList.add('drag'); }));
  ['dragleave', 'drop'].forEach((t) => dz.addEventListener(t, () => dz.classList.remove('drag')));
  dz.addEventListener('drop', (e) => { e.preventDefault(); const f = e.dataTransfer.files[0]; if (f) setImage(f); });
  document.addEventListener('paste', (e) => {
    const file = [...(e.clipboardData?.files || [])].find((f) => f.type.startsWith('image/'));
    if (!file) return;
    e.preventDefault();
    setMode('i2v');
    setImage(file);
    toast('Image pasted as the start frame.', 'ok');
  });

  $('#examples').innerHTML = EXAMPLES.slice(0, 6).map((ex, i) => `<button type="button" data-i="${i}">${esc(ex.split(',')[0])}</button>`).join('');
  $('#examples').addEventListener('click', (e) => {
    const b = e.target.closest('button[data-i]');
    if (!b) return;
    setMode('t2v');
    $('#prompt').value = EXAMPLES[Number(b.dataset.i)];
    updateCount();
    focusComposer();
  });

  $('#grid').addEventListener('click', (e) => {
    const b = e.target.closest('button[data-action]');
    if (!b) return;
    handleAction(b.dataset.action, b.closest('.card').dataset.id);
  });

  loadSystem();
  poll();
}

init();
