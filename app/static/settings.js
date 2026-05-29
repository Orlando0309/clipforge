// Settings page — fetch current values, save updates.

const form  = document.getElementById('settings-form');
const status = document.getElementById('save-status');

const SECRET_FIELDS = new Set(['ollama_api_key', 'openai_api_key', 'anthropic_api_key', 'groq_api_key']);
const BOOL_FIELDS   = new Set(['vertical', 'burn_captions', 'burn_title', 'compose']);

function applySettings(data) {
  for (const [k, v] of Object.entries(data)) {
    const el = form.elements.namedItem(k);
    if (!el) continue;
    if (BOOL_FIELDS.has(k)) {
      el.checked = Boolean(v);
    } else if (SECRET_FIELDS.has(k)) {
      // The backend masks secrets: "set" if a value exists, "" otherwise.
      // Show a fixed placeholder so the user knows it's set without leaking it.
      el.placeholder = v === 'set' ? '•••••••• (saved)' : 'paste a key…';
      el.value = '';
    } else {
      el.value = v ?? '';
    }
  }
}

function collectUpdates() {
  const out = {};
  for (const el of form.elements) {
    if (!el.name) continue;
    if (BOOL_FIELDS.has(el.name)) {
      out[el.name] = el.checked;
    } else if (SECRET_FIELDS.has(el.name)) {
      // Only send the key when the user typed something. Empty => keep existing.
      if (el.value.trim()) out[el.name] = el.value.trim();
    } else if (el.type === 'number') {
      const n = parseFloat(el.value);
      if (!Number.isNaN(n)) out[el.name] = n;
    } else {
      out[el.name] = el.value;
    }
  }
  return out;
}

async function load() {
  const r = await fetch('/api/settings');
  if (!r.ok) { status.textContent = 'failed to load'; return; }
  applySettings(await r.json());
}

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  status.textContent = 'saving…';
  status.className = 'save-status';
  try {
    const r = await fetch('/api/settings', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(collectUpdates()),
    });
    if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
    applySettings(await r.json());
    status.textContent = '✓ saved';
    status.className = 'save-status ok';
    // Clear typed key inputs to keep them masked again.
    for (const k of SECRET_FIELDS) {
      const el = form.elements.namedItem(k);
      if (el) el.value = '';
    }
  } catch (err) {
    status.textContent = 'save failed: ' + err.message;
    status.className = 'save-status err';
  }
});

load();
