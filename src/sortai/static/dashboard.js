"use strict";

// ── State ──────────────────────────────────────────────────────────────────
let queueItems = [];   // from /api/queue
let logEntries = [];   // from /api/log
let memoryRules = [];  // from /api/memory
let focusedId = null;  // currently focused row id

// ── Init ───────────────────────────────────────────────────────────────────
async function init() {
  await Promise.all([fetchQueue(), fetchLog(), fetchMemory()]);
  renderAll();
  connectSSE();
  document.getElementById('retrigger-hint').addEventListener('keydown', function(e) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      retriggerSubmit();
    }
  });
}

// ── Data fetching ──────────────────────────────────────────────────────────
async function fetchQueue() {
  try {
    const r = await fetch('/api/queue');
    queueItems = await r.json();
  } catch (e) { console.error('fetchQueue', e); }
}

async function fetchLog() {
  try {
    const r = await fetch('/api/log');
    logEntries = await r.json();
  } catch (e) { console.error('fetchLog', e); }
}

async function fetchMemory() {
  try {
    const r = await fetch('/api/memory');
    const data = await r.json();
    memoryRules = data.rules || [];
  } catch (e) { console.error('fetchMemory', e); }
}

// ── SSE ────────────────────────────────────────────────────────────────────
function connectSSE() {
  const es = new EventSource('/api/events');
  es.addEventListener('queue_updated', async () => {
    await fetchQueue();
    renderAll();
  });
  es.addEventListener('log_updated', async () => {
    await fetchLog();
    renderHistory();
  });
  es.addEventListener('memory_updated', async () => {
    await fetchMemory();
    renderMemory();
  });
  es.onopen = () => document.getElementById('conn-dot').classList.add('connected');
  es.onerror = () => {
    document.getElementById('conn-dot').classList.remove('connected');
    setTimeout(connectSSE, 3000);
    es.close();
  };
}

// ── Render ─────────────────────────────────────────────────────────────────
function renderAll() {
  renderReview();
  renderHistory();
  renderMemory();
}

function renderReview() {
  const reviewItems = queueItems.filter(i => i.status === 'pending' || i.status === 'reprocessing');
  const pendingCount = queueItems.filter(i => i.status === 'pending').length;
  const badge = document.getElementById('pending-badge');
  badge.textContent = 'Needs Review: ' + pendingCount;
  badge.classList.toggle('visible', pendingCount > 0);

  const list = document.getElementById('review-list');
  if (reviewItems.length === 0) {
    list.innerHTML = '<div id="review-empty">No items awaiting review.</div>';
    return;
  }
  list.innerHTML = reviewItems.map(item => {
    const isReprocessing = item.status === 'reprocessing';
    return `
    <div class="row${focusedId === item.id ? ' focused' : ''}${isReprocessing ? ' reprocessing' : ''}"
         id="row-${item.id}"
         onclick="selectRow('${item.id}', 'queue')">
      ${isReprocessing ? '<span class="spinner"></span>' : '<span class="row-icon">📄</span>'}
      <div class="row-body">
        <div class="row-filename" title="${esc(item.proposed_filename)}">${esc(item.proposed_filename)}</div>
        <div class="row-dest">→ ${esc(item.proposed_folder)}</div>
        ${isReprocessing
          ? '<span class="reprocessing-label">Re-processing…</span>'
          : `<div class="row-actions">
          <button class="btn-accept" onclick="event.stopPropagation();acceptItem('${item.id}')">Accept ✓</button>
          <button class="btn-reject" onclick="event.stopPropagation();rejectItem('${item.id}')">Reject ✗</button>
        </div>`}
      </div>
      <button class="row-menu-btn" title="Options" onclick="event.stopPropagation();openContextMenu(event,'${item.id}','queue',null)">⋯</button>
    </div>`;
  }).join('');
}

function renderHistory() {
  const filter = document.getElementById('filter-select').value;

  // Build merged history: rejected queue items + all log entries
  const rejected = queueItems
    .filter(i => i.status === 'rejected')
    .map(i => ({
      id: i.id,
      type: 'queue',
      timestamp: i.timestamp,
      filename: i.proposed_filename,
      dest: '_rejected',
      status: 'rejected',
      summary: i.summary,
    }));

  const logged = logEntries.map((e, idx) => {
    if (e.type === 'memory_update') {
      return {
        id: 'log-' + idx,
        type: 'log',
        logIdx: idx,
        timestamp: e.timestamp || '',
        filename: e.original_filename || '',
        dest: '',
        status: 'memory',
        summary: e.new_rule ? ('Learned: ' + e.new_rule) : 'No rule learned',
      };
    }
    return {
      id: 'log-' + idx,
      type: 'log',
      logIdx: idx,
      timestamp: e.timestamp || '',
      filename: basename(e.new_path || e.original_path || ''),
      dest: e.error ? '' : dirname(relPath(e.new_path || '', e.archive_root || '')),
      status: e.error ? 'error' : 'accepted',
      summary: e.error ? (e.error_reason || '') : (e.summary || ''),
    };
  });

  const all = [...rejected, ...logged].sort((a, b) => b.timestamp.localeCompare(a.timestamp));

  const filtered = filter === 'all' ? all : all.filter(r => r.status === filter);

  const list = document.getElementById('history-list');
  if (filtered.length === 0) {
    list.innerHTML = '<div style="padding:0.6rem 0.75rem;color:#888;font-style:italic;font-size:0.8rem">No entries.</div>';
    return;
  }

  list.innerHTML = filtered.map(r => {
    const icon = r.status === 'accepted' ? '✓' : r.status === 'rejected' ? '✗' : r.status === 'memory' ? '🧠' : '⚠';
    const iconColor = r.status === 'accepted' ? '#27ae60' : r.status === 'rejected' ? '#e74c3c' : r.status === 'memory' ? '#4a6cf7' : '#e67e22';
    const ts = (r.timestamp || '').slice(0, 16).replace('T', ' ');
    const fileUrl = r.type === 'queue' ? `/files/queue/${r.id}` : `/files/log/${r.logIdx}`;
    const isMemory = r.status === 'memory';
    const rowClick = isMemory
      ? `selectMemoryRow('${r.id}', ${r.logIdx})`
      : `selectRow('${r.id}', '${r.type}', '${fileUrl}')`;
    return `<div class="row${focusedId === r.id ? ' focused' : ''}"
         id="row-${r.id}"
         onclick="${rowClick}">
      <span class="row-icon" style="color:${iconColor}">${icon}</span>
      <div class="row-body">
        <div class="row-filename" title="${esc(r.filename)}">${esc(r.filename)}</div>
        <div class="row-dest">${isMemory ? '<span style="color:#4a6cf7;font-style:italic">'+esc(r.summary)+'</span>' : r.dest ? esc(r.dest) : '<span style="color:#e67e22">'+esc(r.summary.slice(0,80))+'</span>'}</div>
        <div class="row-summary" style="color:#999">${esc(ts)}</div>
      </div>
      ${isMemory ? '' : `<button class="row-menu-btn" title="Options" onclick="event.stopPropagation();openContextMenu(event,'${r.id}','${r.type}',${r.type === 'log' ? r.logIdx : 'null'})">⋯</button>`}
    </div>`;
  }).join('');
}

function renderMemory() {
  const list = document.getElementById('memory-list');
  if (memoryRules.length === 0) {
    list.innerHTML = '<div id="memory-empty">No rules learned yet.</div>';
    return;
  }
  list.innerHTML = memoryRules.map((rule, idx) => `
    <div class="memory-rule">
      <span class="memory-rule-num">${idx + 1}.</span>
      <span class="memory-rule-text">${esc(rule)}</span>
      <button class="memory-rule-del" title="Delete rule" onclick="deleteMemoryRule(${idx})">✕</button>
    </div>`).join('');
}

async function deleteMemoryRule(idx) {
  try {
    const r = await fetch(`/api/memory/${idx}`, { method: 'DELETE' });
    if (r.ok) {
      const data = await r.json();
      memoryRules = data.rules || [];
      renderMemory();
    } else {
      const e = await r.json();
      showToast('Delete failed: ' + (e.detail || r.status), true);
    }
  } catch (e) { showToast('Delete error: ' + e, true); }
}

// ── Actions ────────────────────────────────────────────────────────────────
function selectMemoryRow(id, logIdx) {
  focusedId = id;
  renderAll();
  inspectInteractions(id, 'log', logIdx);
}

function selectRow(id, type, fileUrl) {
  focusedId = id;
  renderAll();

  document.getElementById('llm-panel').classList.remove('visible');

  const url = fileUrl || (type === 'queue' ? `/files/queue/${id}` : null);
  if (!url) return;
  const frame = document.getElementById('pdf-frame');
  const hint = document.getElementById('preview-hint');
  frame.src = url;
  frame.classList.add('visible');
  hint.style.display = 'none';
}

// ── Context menu ───────────────────────────────────────────────────────────
function openContextMenu(event, id, type, logIdx) {
  const menu = document.getElementById('context-menu');
  const rect = event.currentTarget.getBoundingClientRect();
  menu.style.top = (rect.bottom + 4) + 'px';
  menu.style.left = rect.left + 'px';
  menu.dataset.id = id;
  menu.dataset.type = type;
  menu.dataset.logIdx = logIdx ?? '';
  menu.querySelector('[onclick="revealTargetFromMenu()"]').style.display = type === 'queue' ? '' : 'none';
  menu.classList.add('visible');
  event.stopPropagation();
}

async function revealFromMenu() {
  const menu = document.getElementById('context-menu');
  const id = menu.dataset.id;
  const type = menu.dataset.type;
  const logIdx = menu.dataset.logIdx;
  menu.classList.remove('visible');
  try {
    const r = await fetch('/reveal', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ id, type, log_idx: logIdx !== '' ? parseInt(logIdx) : null })
    });
    if (!r.ok) { const e = await r.json(); showToast('Reveal failed: ' + (e.detail || r.status), true); }
  } catch (e) { showToast('Reveal error: ' + e, true); }
}

async function revealTargetFromMenu() {
  const menu = document.getElementById('context-menu');
  const id = menu.dataset.id;
  const type = menu.dataset.type;
  const logIdx = menu.dataset.logIdx;
  menu.classList.remove('visible');
  try {
    const r = await fetch('/reveal-target', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ id, type, log_idx: logIdx !== '' ? parseInt(logIdx) : null })
    });
    if (!r.ok) { const e = await r.json(); showToast('Reveal failed: ' + (e.detail || r.status), true); }
  } catch (e) { showToast('Reveal error: ' + e, true); }
}

function retriggerFromMenu() {
  const menu = document.getElementById('context-menu');
  const id = menu.dataset.id;
  const type = menu.dataset.type;
  const logIdx = menu.dataset.logIdx;
  menu.classList.remove('visible');
  openRetriggerModal(id, type, logIdx);
}

function openRetriggerModal(id, type, logIdx) {
  const overlay = document.getElementById('retrigger-overlay');
  overlay.dataset.id = id;
  overlay.dataset.type = type;
  overlay.dataset.logIdx = logIdx ?? '';
  document.getElementById('retrigger-hint').value = '';
  overlay.classList.add('visible');
  document.getElementById('retrigger-hint').focus();
}

function retriggerCancel() {
  document.getElementById('retrigger-overlay').classList.remove('visible');
}

async function retriggerSubmit() {
  const overlay = document.getElementById('retrigger-overlay');
  const hint = document.getElementById('retrigger-hint').value.trim();
  const id = overlay.dataset.id;
  const type = overlay.dataset.type;
  const logIdx = overlay.dataset.logIdx;
  overlay.classList.remove('visible');
  try {
    const r = await fetch('/api/reprocess', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ id, type, log_idx: logIdx !== '' ? parseInt(logIdx) : null, hint })
    });
    if (r.ok) {
      showToast('Re-processing started — the queue will update when done.');
    } else {
      const e = await r.json();
      showToast('Re-process failed: ' + (e.detail || r.status), true);
    }
  } catch (e) { showToast('Re-process error: ' + e, true); }
}

function inspectFromMenu() {
  const menu = document.getElementById('context-menu');
  const id = menu.dataset.id;
  const type = menu.dataset.type;
  const logIdx = menu.dataset.logIdx !== '' ? parseInt(menu.dataset.logIdx) : null;
  menu.classList.remove('visible');
  inspectInteractions(id, type, logIdx);
}

function inspectInteractions(id, type, logIdx) {
  let interactions = [];
  if (type === 'queue') {
    const item = queueItems.find(i => i.id === id);
    interactions = item?.interactions || [];
  } else {
    const entry = logEntries[logIdx];
    interactions = entry?.interactions || [];
  }
  const panel = document.getElementById('llm-panel');
  const frame = document.getElementById('pdf-frame');
  const hint = document.getElementById('preview-hint');
  hint.style.display = 'none';
  frame.classList.remove('visible');
  panel.innerHTML = renderInteractionsHtml(interactions);
  panel.classList.add('visible');
}

function renderInteractionsHtml(interactions) {
  if (!interactions || interactions.length === 0)
    return '<div class="llm-empty">No LLM interaction data available.</div>';

  const stageOrder = ['summarize', 'explore', 'navigate', 'choose_filename', 'learn', 'consolidate'];
  const stageLabels = { summarize: 'Stage 1: Summarize', explore: 'Stage 2: Explore the Archive', navigate: 'Stage 2: Navigate to Folder', choose_filename: 'Stage 3: Choose Filename', learn: 'Memory: Learn from Correction', consolidate: 'Memory: Consolidate Rules' };
  const groups = {};
  for (const ix of interactions) {
    (groups[ix.stage] = groups[ix.stage] || []).push(ix);
  }
  const stages = stageOrder.filter(s => groups[s]).concat(
    Object.keys(groups).filter(s => !stageOrder.includes(s))
  );
  return stages.map(stage => {
    const label = stageLabels[stage] || stage;
    const steps = groups[stage];
    const stepsHtml = steps.map((ix, i) => `
      <div class="llm-step">
        ${steps.length > 1 ? `<div class="llm-step-label">Step ${ix.step ?? i + 1}</div>` : ''}
        ${ix.reasoning ? `<div class="llm-field-label">Reasoning</div><div class="llm-field-value">${esc(ix.reasoning)}</div>` : ''}
        <div class="llm-field-label">Answer</div>
        <div class="llm-field-value">${esc(ix.answer)}</div>
        <details class="llm-prompt-toggle">
          <summary>Show prompt</summary>
          <pre>${esc(ix.prompt)}</pre>
        </details>
      </div>`).join('');
    return `<div class="llm-stage"><div class="llm-stage-title">${esc(label)}</div>${stepsHtml}</div>`;
  }).join('');
}

document.addEventListener('click', () => {
  document.getElementById('context-menu').classList.remove('visible');
});

function _nextPendingId(currentId) {
  const pending = queueItems
    .filter(i => i.status === 'pending' || i.status === 'reprocessing')
    .map(i => i.id);
  const idx = pending.indexOf(currentId);
  if (idx === -1) return null;
  return pending[idx + 1] ?? pending[idx - 1] ?? null;
}

function _focusNext(nextId) {
  if (!nextId) {
    focusedId = null;
    renderAll();
    const frame = document.getElementById('pdf-frame');
    const hint = document.getElementById('preview-hint');
    frame.classList.remove('visible');
    hint.style.display = '';
    return;
  }
  const stillPending = queueItems.find(i => i.id === nextId && i.status === 'pending');
  if (stillPending) {
    selectRow(nextId, 'queue');
    scrollToRow(nextId);
  }
}

async function acceptItem(id) {
  const nextId = _nextPendingId(id);
  try {
    const r = await fetch(`/api/accept/${id}`, { method: 'POST' });
    if (!r.ok) { const e = await r.json(); showToast('Accept failed: ' + (e.detail || r.status), true); }
  } catch (e) { showToast('Accept error: ' + e, true); }
  await fetchQueue();
  renderAll();
  _focusNext(nextId);
}

async function rejectItem(id) {
  const nextId = _nextPendingId(id);
  try {
    const r = await fetch(`/api/reject/${id}`, { method: 'POST' });
    if (!r.ok) { const e = await r.json(); showToast('Reject failed: ' + (e.detail || r.status), true); }
  } catch (e) { showToast('Reject error: ' + e, true); }
  await fetchQueue();
  renderAll();
  _focusNext(nextId);
}

async function acceptAll() {
  const pending = queueItems.filter(i => i.status === 'pending');
  for (const item of pending) {
    await fetch(`/api/accept/${item.id}`, { method: 'POST' });
  }
  await fetchQueue();
  await fetchLog();
  renderAll();
}

// ── Keyboard shortcuts ─────────────────────────────────────────────────────
function allFocusableRows() {
  const pending = queueItems.filter(i => i.status === 'pending' || i.status === 'reprocessing');
  const filter = document.getElementById('filter-select').value;
  const rejected = queueItems.filter(i => i.status === 'rejected')
    .map(i => ({ id: i.id, type: 'queue', timestamp: i.timestamp }));
  const logged = logEntries.map((e, idx) => ({
    id: 'log-' + idx,
    type: 'log',
    logIdx: idx,
    timestamp: e.timestamp || '',
    status: e.error ? 'error' : 'accepted',
  }));
  const history = [...rejected, ...logged].sort((a, b) => b.timestamp.localeCompare(a.timestamp));
  const filteredHistory = filter === 'all' ? history : history.filter(r => r.status === filter);
  return [...pending.map(i => ({ id: i.id, type: 'queue' })), ...filteredHistory];
}

function openShortcutsModal() {
  document.getElementById('shortcuts-overlay').classList.add('visible');
}

function closeShortcutsModal() {
  document.getElementById('shortcuts-overlay').classList.remove('visible');
}

document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') {
    document.getElementById('retrigger-overlay').classList.remove('visible');
    document.getElementById('context-menu').classList.remove('visible');
    document.getElementById('shortcuts-overlay').classList.remove('visible');
    return;
  }
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT' || e.target.tagName === 'BUTTON' || e.target.tagName === 'TEXTAREA') return;

  if (e.key === '?') {
    openShortcutsModal();
    e.preventDefault();
    return;
  }

  const rows = allFocusableRows();
  if (rows.length === 0) return;
  const idx = focusedId ? rows.findIndex(r => r.id === focusedId) : -1;

  if (e.key === 'j' || e.key === 'J' || e.key === 'ArrowDown') {
    const next = rows[Math.min(idx + 1, rows.length - 1)];
    selectRow(next.id, next.type);
    scrollToRow(next.id);
    e.preventDefault();
  } else if (e.key === 'k' || e.key === 'K' || e.key === 'ArrowUp') {
    const prev = rows[Math.max(idx - 1, 0)];
    selectRow(prev.id, prev.type);
    scrollToRow(prev.id);
    e.preventDefault();
  } else if ((e.key === 'y' || e.key === 'Y') && focusedId) {
    const item = queueItems.find(i => i.id === focusedId && i.status === 'pending');
    if (item) acceptItem(focusedId);
  } else if ((e.key === 'n' || e.key === 'N') && focusedId) {
    const item = queueItems.find(i => i.id === focusedId && i.status === 'pending');
    if (item) rejectItem(focusedId);
  } else if ((e.key === 'i' || e.key === 'I') && focusedId) {
    const meta = rows.find(r => r.id === focusedId);
    if (meta) {
      if (document.getElementById('llm-panel').classList.contains('visible')) {
        selectRow(meta.id, meta.type);
      } else {
        inspectInteractions(meta.id, meta.type, meta.logIdx ?? null);
      }
    }
  } else if ((e.key === 'e' || e.key === 'E') && focusedId) {
    const meta = rows.find(r => r.id === focusedId);
    if (meta) {
      fetch('/reveal', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ id: meta.id, type: meta.type, log_idx: meta.logIdx ?? null })
      }).then(r => { if (!r.ok) r.json().then(e => showToast('Reveal failed: ' + (e.detail || r.status), true)); })
        .catch(e => showToast('Reveal error: ' + e, true));
    }
  } else if ((e.key === 't' || e.key === 'T') && focusedId) {
    const meta = rows.find(r => r.id === focusedId);
    if (meta) {
      fetch('/reveal-target', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ id: meta.id, type: meta.type, log_idx: meta.logIdx ?? null })
      }).then(r => { if (!r.ok) r.json().then(e => showToast('Reveal failed: ' + (e.detail || r.status), true)); })
        .catch(e => showToast('Reveal error: ' + e, true));
    }
  } else if ((e.key === 'r' || e.key === 'R') && focusedId) {
    const meta = rows.find(r => r.id === focusedId);
    if (meta) { e.preventDefault(); openRetriggerModal(meta.id, meta.type, meta.logIdx ?? ''); }
  }
});

function scrollToRow(id) {
  const el = document.getElementById('row-' + id);
  if (el) el.scrollIntoView({ block: 'nearest' });
}

// ── Utilities ──────────────────────────────────────────────────────────────
function showToast(message, isError = false) {
  const t = document.getElementById('toast');
  t.textContent = message;
  t.classList.toggle('error', isError);
  t.classList.add('visible');
  clearTimeout(t._timer);
  t._timer = setTimeout(() => t.classList.remove('visible'), 3000);
}

function esc(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function basename(p) {
  return p.replace(/\\/g, '/').split('/').pop() || p;
}

function dirname(p) {
  const parts = p.replace(/\\/g, '/').split('/');
  parts.pop();
  return parts.join('/');
}

function relPath(newPath, archiveRoot) {
  if (!newPath) return '';
  const np = newPath.replace(/\\/g, '/');
  const ar = (archiveRoot || '').replace(/\\/g, '/').replace(/\/?$/, '/');
  if (ar && np.startsWith(ar)) return np.slice(ar.length);
  return basename(np);
}

// ── Draggable divider ──────────────────────────────────────────────────────
(function () {
  const divider = document.getElementById('divider');
  const left = document.getElementById('left');

  const saved = localStorage.getItem('leftPanelWidth');
  if (saved) left.style.width = saved + 'px';

  divider.addEventListener('pointerdown', (e) => {
    e.preventDefault();
    divider.setPointerCapture(e.pointerId);
    const startX = e.clientX;
    const startWidth = left.offsetWidth;
    divider.classList.add('dragging');

    function onMove(e) {
      const w = Math.min(Math.max(startWidth + e.clientX - startX, 200), window.innerWidth * 0.7);
      left.style.width = w + 'px';
    }

    function onUp() {
      divider.classList.remove('dragging');
      localStorage.setItem('leftPanelWidth', left.offsetWidth);
      divider.removeEventListener('pointermove', onMove);
      divider.removeEventListener('pointerup', onUp);
      divider.removeEventListener('pointercancel', onUp);
    }

    divider.addEventListener('pointermove', onMove);
    divider.addEventListener('pointerup', onUp);
    divider.addEventListener('pointercancel', onUp);
  });
})();

// ── Draggable left-panel divider (review / history) ───────────────────────
(function () {
  const divider = document.getElementById('left-divider');
  const reviewSection = document.getElementById('review-section');
  const left = document.getElementById('left');

  const defaultH = 220;
  const saved = localStorage.getItem('reviewSectionHeight');
  reviewSection.style.height = (saved ? +saved : defaultH) + 'px';

  divider.addEventListener('pointerdown', (e) => {
    e.preventDefault();
    divider.setPointerCapture(e.pointerId);
    const startY = e.clientY;
    const startH = reviewSection.offsetHeight;
    divider.classList.add('dragging');

    function onMove(e) {
      const h = Math.min(Math.max(startH + e.clientY - startY, 60), left.offsetHeight - 80);
      reviewSection.style.height = h + 'px';
    }

    function onUp() {
      divider.classList.remove('dragging');
      localStorage.setItem('reviewSectionHeight', reviewSection.offsetHeight);
      divider.removeEventListener('pointermove', onMove);
      divider.removeEventListener('pointerup', onUp);
      divider.removeEventListener('pointercancel', onUp);
    }

    divider.addEventListener('pointermove', onMove);
    divider.addEventListener('pointerup', onUp);
    divider.addEventListener('pointercancel', onUp);
  });
})();

// ── Draggable history/memory divider ──────────────────────────────────────
(function () {
  const divider = document.getElementById('left-divider-2');
  const memorySection = document.getElementById('memory-section');
  const left = document.getElementById('left');

  const defaultH = 180;
  const saved = localStorage.getItem('memorySectionHeight');
  memorySection.style.height = (saved ? +saved : defaultH) + 'px';

  divider.addEventListener('pointerdown', (e) => {
    e.preventDefault();
    divider.setPointerCapture(e.pointerId);
    const startY = e.clientY;
    const startH = memorySection.offsetHeight;
    divider.classList.add('dragging');

    function onMove(e) {
      const h = Math.min(Math.max(startH - (e.clientY - startY), 60), left.offsetHeight - 80);
      memorySection.style.height = h + 'px';
    }

    function onUp() {
      divider.classList.remove('dragging');
      localStorage.setItem('memorySectionHeight', memorySection.offsetHeight);
      divider.removeEventListener('pointermove', onMove);
      divider.removeEventListener('pointerup', onUp);
      divider.removeEventListener('pointercancel', onUp);
    }

    divider.addEventListener('pointermove', onMove);
    divider.addEventListener('pointerup', onUp);
    divider.addEventListener('pointercancel', onUp);
  });
})();

// ── Boot ───────────────────────────────────────────────────────────────────
init();
