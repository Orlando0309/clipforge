// ClipForge UI — SSE-driven status, simple and explicit.

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

const form        = $('#job-form');
const statusPanel = $('#status-panel');
const clipsPanel  = $('#clips-panel');
const clipsGrid   = $('#clips-grid');
const errorPanel  = $('#error-panel');
const errorText   = $('#error-text');
const bar         = $('#progress-bar');
const label       = $('#progress-label');
const logEl       = $('#log');

const STAGES = ['ingested', 'analyzed', 'scored', 'selected', 'composed', 'done'];

// Live-update the sensitivity dial readout (strict <-> generous).
const sensitivity = $('#sensitivity');
const sensitivityValue = $('#sensitivity-value');
function renderSensitivity() {
  if (!sensitivity || !sensitivityValue) return;
  const v = parseFloat(sensitivity.value);
  const label = v <= 0.25 ? 'strict' : v >= 0.75 ? 'generous' : 'balanced';
  sensitivityValue.textContent = `${Math.round(v * 100)}% · ${label}`;
}
if (sensitivity) { sensitivity.addEventListener('input', renderSensitivity); renderSensitivity(); }

// Clip-type chips: multi-select with "Let AI detect" as the mutually-exclusive default.
const clipTypeGrid = $('#clip-types');
if (clipTypeGrid) {
  clipTypeGrid.addEventListener('click', (e) => {
    const btn = e.target.closest('.chip');
    if (!btn) return;
    const isAuto = btn.classList.contains('chip-auto');
    const chips = $$('#clip-types .chip');
    if (isAuto) {
      chips.forEach((c) => c.classList.toggle('active', c === btn));
    } else {
      btn.classList.toggle('active');
      // Any specific pick deactivates the "auto" chip.
      const autoChip = clipTypeGrid.querySelector('.chip-auto');
      if (autoChip) autoChip.classList.remove('active');
      // If the user deselected everything, snap back to "auto".
      const anyActive = chips.some((c) => !c.classList.contains('chip-auto') && c.classList.contains('active'));
      if (!anyActive && autoChip) autoChip.classList.add('active');
    }
  });
}

// Free-text "include specific moments" — live character counter.
const extra = $('#extra_prompt');
const extraCount = $('#extra-count');
if (extra && extraCount) {
  const updateCount = () => { extraCount.textContent = extra.value.length; };
  extra.addEventListener('input', updateCount);
  updateCount();
}

form.addEventListener('submit', async (e) => {
  e.preventDefault();

  // Reset UI
  statusPanel.hidden = false;
  clipsPanel.hidden  = true;
  errorPanel.hidden  = true;
  clipsGrid.innerHTML = '';
  logEl.textContent   = '';
  bar.style.width = '0%';
  label.textContent = 'starting…';
  $$('#stages li').forEach((li) => li.classList.remove('active','done'));

  const submitBtn = form.querySelector('button[type=submit]');
  const submitLabel = submitBtn.querySelector('span:first-child');
  const originalLabel = submitLabel ? submitLabel.textContent : 'Forge clips';
  submitBtn.disabled = true;
  if (submitLabel) submitLabel.textContent = 'Working…';

  // Build form data
  const fd = new FormData(form);
  if (!fd.get('youtube_url') && !($('#file').files?.length)) {
    alert('Provide a YouTube URL or upload a file.');
    submitBtn.disabled = false;
    if (submitLabel) submitLabel.textContent = originalLabel;
    return;
  }
  // Add the selected clip-type chips (skip "Let AI detect"; the backend treats no
  // selection as "auto" already).
  $$('#clip-types .chip.active').forEach((c) => {
    const v = c.getAttribute('data-value');
    if (v) fd.append('clip_types', v);
  });

  let jobId;
  try {
    const r = await fetch('/jobs', { method: 'POST', body: fd });
    if (!r.ok) throw new Error(`POST /jobs failed: ${r.status} ${await r.text()}`);
    const j = await r.json();
    jobId = j.job_id;
  } catch (err) {
    showError(err.message);
    resetSubmit();
    return;
  }

  // Open SSE stream
  const es = new EventSource(`/jobs/${jobId}/stream`);

  const handler = (e) => {
    try {
      const data = JSON.parse(e.data);
      applyState(data);
      if (data.status === 'done')  { es.close(); renderClips(data); resetSubmit(); }
      if (data.status === 'error') { es.close(); showError(data.error || 'Unknown error'); resetSubmit(); }
    } catch (err) {
      // ignore heartbeats
    }
  };

  es.addEventListener('snapshot', handler);
  es.addEventListener('update',   handler);
  es.addEventListener('done',     handler);
  es.addEventListener('error',    handler);

  es.onerror = () => {
    // Browser will retry; if we never recover, just stop.
    // Don't show error unless the job actually errored.
  };

  function resetSubmit() {
    submitBtn.disabled = false;
    if (submitLabel) submitLabel.textContent = originalLabel;
  }
});

function applyState(s) {
  const pct = Math.round((s.progress ?? 0) * 100);
  bar.style.width = pct + '%';
  label.textContent = `${(s.status || 'queued').replace('_',' ')} · ${pct}%`;

  // Stage pips
  const stageIdx = STAGES.indexOf(s.status);
  $$('#stages li').forEach((li, i) => {
    li.classList.remove('active','done');
    if (stageIdx === -1) return;
    if (i <  stageIdx) li.classList.add('done');
    if (i === stageIdx) li.classList.add('active');
    if (s.status === 'done') li.classList.add('done');
  });

  if (Array.isArray(s.log)) {
    logEl.textContent = s.log.join('\n');
    logEl.scrollTop = logEl.scrollHeight;
  }
}

function renderClips(s) {
  if (!Array.isArray(s.clips) || !s.clips.length) {
    clipsPanel.hidden = false;
    clipsGrid.innerHTML = '<p style="grid-column:1/-1;color:var(--ink-2)">No clips produced. Check the agent log above.</p>';
    return;
  }
  clipsPanel.hidden = false;
  const esc = (v) => (v || '').toString().replace(/&/g, '&amp;').replace(/</g, '&lt;');
  // Lead with the highest-scoring (most shareable) clips.
  const clips = [...s.clips].sort((a, b) => (b.score || 0) - (a.score || 0));
  clipsGrid.innerHTML = clips.map((c) => {
    const segs   = Array.isArray(c.segments) && c.segments.length ? c.segments : [{start:c.start, end:c.end}];
    const dur    = segs.reduce((a, sg) => a + (sg.end - sg.start), 0).toFixed(0);
    const built  = segs.length > 1;
    const score  = Math.round(c.score || 0);
    const type   = esc(c.moment_type || 'moment');
    const title  = esc(c.title);
    const hook   = esc(c.hook);
    const reason = esc(c.reason);
    const tags   = Array.isArray(c.hashtags) ? c.hashtags.join(' ') : '';
    const post   = ((c.caption || '') + (tags ? '\n\n' + tags : '')).trim();
    return `
      <article class="clip-card">
        <video src="${c.url}" controls preload="metadata" playsinline></video>
        <div class="clip-meta">
          <div class="clip-meta-row">
            <span class="clip-type">${type}${built ? ` · ✂ ${segs.length} cuts` : ''}</span>
            <span class="clip-score">${score}/100</span>
          </div>
          ${title ? `<p class="clip-title">${title}</p>` : ''}
          ${hook ? `<p class="clip-hook">“${hook}”</p>` : ''}
          <p class="clip-reason">${reason || '—'}</p>
          ${c.caption ? `
          <div class="clip-post">
            <span class="post-text" hidden>${esc(post)}</span>
            <p class="post-caption">${esc(c.caption)}</p>
            ${tags ? `<p class="post-tags">${esc(tags)}</p>` : ''}
            <button class="copy-btn" type="button">⧉ copy caption for TikTok</button>
          </div>` : ''}
          <div class="clip-meta-row clip-sub">
            <span>clip ${String((c.index ?? 0) + 1).padStart(2,'0')}</span>
            <span>${dur}s</span>
          </div>
          <div class="clip-actions">
            <a href="${c.url}" download>↓ download</a>
            <a href="${c.url}" target="_blank">↗ open</a>
          </div>
        </div>
      </article>`;
  }).join('');

  // Copy-to-clipboard for the TikTok caption + hashtags.
  clipsGrid.querySelectorAll('.copy-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const text = btn.parentElement.querySelector('.post-text').textContent;
      navigator.clipboard.writeText(text).then(() => {
        const old = btn.textContent;
        btn.textContent = '✓ copied!';
        btn.classList.add('copied');
        setTimeout(() => { btn.textContent = old; btn.classList.remove('copied'); }, 1600);
      });
    });
  });
}

function showError(msg) {
  errorPanel.hidden = false;
  errorText.textContent = msg;
}
