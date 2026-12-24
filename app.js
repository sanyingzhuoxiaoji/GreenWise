'use strict';

const $ = s => document.querySelector(s);

const LABELS = {
  bacterial_spot: '细菌性斑点病',
  early_blight: '早疫病',
  late_blight: '晚疫病',
  leaf_mold: '叶霉病',
  septoria: '斑枯病',
  mites: '红蜘蛛',
  target_spot: '靶斑病',
  yellow_curl: '黄化曲叶病毒病',
  mosaic: '花叶病毒病',
  healthy: '健康'
};
const LEVELS = { auto: '默认', off: '关闭', low: '低', high: '高', max: '最高' };

const input = $('#input'), composer = $('#composer'), go = $('#go');
const statusEl = $('#status'), thread = $('#thread'), intro = $('#intro'), mainEl = $('#main');
const preview = $('#preview'), thumb = $('#thumb'), hint = $('#hint');
const modelSel = $('#model'), levelSel = $('#level');
const keysBtn = $('#keys'), resetBtn = $('#reset'), keybox = $('#keybox'), secret = $('#secret'), keyError = $('#keyError');
const libraryEl = $('#library'), plantsEl = $('#plants'), dueEl = $('#due');
const visionEl = $('#vision'), visionText = $('#visionText');
const demoNote = $('#demoNote'), scopeEl = $('#scope'), scopeTitle = $('#scopeTitle'), scopeList = $('#scopeList');
const cropInfo = $('#cropInfo');
const menuBtn = $('#menu'), backdrop = $('#backdrop'), contextChip = $('#contextChip');
const newPlantBtn = $('#newPlant'), libExamples = $('#libExamples');
const photoInput = $('#photo'), attachBtn = $('#attach');
const cropPick = $('#cropPick'), cropSel = $('#crop');
const historyListEl = $('#historyList'), historyNewBtn = $('#historyNew');

let socket = null, connected = false, ready = false, busy = false, saving = false, demo = false;
let current = null;
let photo = '';
let plants = [], due = [], vision = null, visionInfo = null, libraryLoaded = false;
let selectedPlantId = null;
const threads = new Map();
let turn = null;
let count = 0, started = 0, timingEl = null;
const toolCards = new Map();
const confirmIds = new Set();

/* ---------- history state ---------- */
const PREF_KEY = 'greenwise.lastSession';
const drafts = new Map();
let historyEnabled = false;
let activeConversationId = null;
let conversations = [];
let historyLoading = false;
let pendingHistory = null;
let historyReqSeq = 0;
let bootModelSettled = false, bootPlantSettled = false, bootHistoryStarted = false;
let prefs = loadPrefs();

function loadPrefs() {
  const empty = { models: {}, plants: {}, convs: {} };
  try {
    const raw = localStorage.getItem(PREF_KEY);
    const obj = raw ? JSON.parse(raw) : null;
    if (!obj || typeof obj !== 'object') return empty;
    const clean = v => v && typeof v === 'object' && !Array.isArray(v) ? v : {};
    return { models: clean(obj.models), plants: clean(obj.plants), convs: clean(obj.convs) };
  } catch {
    return empty;
  }
}
function savePrefs() {
  if (!historyEnabled) return;
  try { localStorage.setItem(PREF_KEY, JSON.stringify(prefs)); } catch {}
}
function modeKey() { return demo ? 'demo' : 'main'; }
function scopeKey() {
  return `${modeKey()}:${current?.provider || ''}:${selectedPlantId == null ? 'none' : selectedPlantId}`;
}
function savedConversation(key = scopeKey()) {
  const id = prefs.convs[key];
  return typeof id === 'string' && id ? id : null;
}
function saveDraft() {
  if (!historyEnabled) return;
  const key = `${scopeKey()}#${activeConversationId || ''}`;
  if (input.value || photo) drafts.set(key, { text: input.value, photo });
  else drafts.delete(key);
}
function restoreDraft() {
  if (!historyEnabled) return;
  const d = drafts.get(`${scopeKey()}#${activeConversationId || ''}`);
  input.value = d?.text || '';
  if (d?.photo) {
    photo = d.photo;
    thumb.src = photo;
    preview.hidden = false;
  } else {
    removePhoto();
  }
  autoGrow();
  if (!photo) resetHint();
}
function canHistory() {
  return historyEnabled && ready && connected && !!current && libraryLoaded;
}
function invalidateHistory() {
  pendingHistory = null;
  historyLoading = false;
}
function clearThreadView() {
  toolCards.clear();
  confirmIds.clear();
  turn = null;
  timingEl = null;
  thread.replaceChildren();
  intro.hidden = false;
}

/* ---------- small helpers ---------- */
function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined && text !== null) node.textContent = text;
  return node;
}
function sendMsg(obj) {
  if (!socket || socket.readyState !== 1) return false;
  try { socket.send(JSON.stringify(obj)); return true; } catch { return false; }
}
function scrollEnd() { mainEl.scrollTop = mainEl.scrollHeight; }
function parseData(raw) {
  if (typeof raw !== 'string') return raw ?? null;
  const t = raw.trim();
  if (!t) return null;
  try { return JSON.parse(t); } catch { return null; }
}
function safeUrl(u) {
  if (typeof u !== 'string') return '';
  u = u.trim();
  if (/^https?:\/\//i.test(u)) return u;
  if (u.startsWith('/') && !u.startsWith('//')) return u;
  return '';
}
function pct(v) {
  if (typeof v !== 'number' || !Number.isFinite(v)) return '—';
  const n = v <= 1 ? v * 100 : v;
  return n.toFixed(1).replace(/\.0$/, '') + '%';
}
function isScoped() {
  return !!(visionInfo && visionInfo.scoped === true);
}
function knownLabel(code) {
  if (!isScoped()) return true;
  const labels = visionInfo && visionInfo.labels;
  return !labels || Object.prototype.hasOwnProperty.call(labels, code);
}
function labelName(code) {
  if (typeof code !== 'string' || !code) return '未知';
  const labels = visionInfo && visionInfo.labels;
  if (labels && typeof labels[code] === 'string') return labels[code];
  if (isScoped()) return '未知类别';
  return LABELS[code] || code;
}
function fmtElapsed(ms) {
  const n = Number(ms);
  if (!Number.isFinite(n)) return '';
  return n < 1 ? '< 1 ms' : `${n.toFixed(1)} ms`;
}

/* ---------- hint & vision ---------- */
function defaultHint() {
  if (vision === false) {
    const raw = visionInfo && typeof visionInfo.error === 'string' ? visionInfo.error.trim() : '';
    const err = raw ? `（${raw.length > 90 ? raw.slice(0, 90) + '…' : raw}）` : '';
    return `本地 CNN 尚未就绪${err}，照片暂无法诊断；仍可文字咨询。`;
  }
  return '照片在本机分析，初筛不能代替确诊。';
}
function setHint(text, cls) {
  hint.textContent = text;
  hint.className = 'hint' + (cls ? ' ' + cls : '');
}
function resetHint() { setHint(defaultHint()); }
function scopedClasses(cropCode) {
  const labels = visionInfo && visionInfo.labels;
  if (!labels) return [];
  return Object.entries(labels)
    .filter(([code]) => code.startsWith(cropCode + '__'))
    .map(([code, zh]) => ({ code, zh }))
    .sort((a, b) => Number(b.code.endsWith('__healthy')) - Number(a.code.endsWith('__healthy')));
}
function shortDisease(zh, cropZh) {
  let name = typeof zh === 'string' ? zh.trim() : '';
  if (cropZh && name.startsWith(cropZh)) name = name.slice(cropZh.length);
  if (name === '健康叶片' || name === '健康') return '健康';
  return name || (typeof zh === 'string' ? zh : '');
}
function updateCropInfo() {
  if (!isScoped() || vision !== true) {
    cropInfo.hidden = true;
    cropInfo.textContent = '';
    return;
  }
  const list = visionInfo && Array.isArray(visionInfo.crops) ? visionInfo.crops : [];
  const selected = list.find(c => c.code === cropSel.value);
  if (!selected) {
    cropInfo.hidden = true;
    cropInfo.textContent = '';
    return;
  }
  const names = scopedClasses(selected.code).map(x => shortDisease(x.zh, selected.zh));
  cropInfo.textContent = `已选${selected.zh || selected.code}，候选仅限：${names.join(' / ') || '该类'}`;
  cropInfo.hidden = false;
}
function renderCrops() {
  const list = visionInfo && Array.isArray(visionInfo.crops) ? visionInfo.crops.filter(c => c && typeof c.code === 'string') : [];
  const previous = cropSel.value;
  const scoped = isScoped();
  cropSel.replaceChildren(new Option(scoped ? '自动（全部）' : '全部作物', ''));
  for (const c of list) {
    const n = scoped ? scopedClasses(c.code).length : 0;
    cropSel.append(new Option(scoped && n ? `${c.zh || c.code}（${n}类）` : (c.zh || c.code), c.code));
  }
  cropSel.value = list.some(c => c.code === previous) ? previous : '';
  cropPick.hidden = !(vision === true && list.length > 1);
  cropSel.disabled = !ready || busy || saving || cropPick.hidden;
  updateCropInfo();
}
function renderScope() {
  const scoped = isScoped() && vision === true;
  scopeEl.hidden = !scoped;
  if (!scoped) return;
  const crops = visionInfo && Array.isArray(visionInfo.crops) ? visionInfo.crops : [];
  const count = visionInfo && Number.isFinite(visionInfo.classes) ? visionInfo.classes : 0;
  scopeTitle.textContent = `当前支持范围：${crops.length} 种作物的 ${count} 个识别类别（含健康）`;
  scopeList.replaceChildren();
  for (const c of crops) {
    const row = el('div', 'scope-row');
    row.append(el('strong', '', c.zh || c.code));
    row.append(el('span', '', scopedClasses(c.code).map(x => shortDisease(x.zh, c.zh)).join(' / ')));
    scopeList.append(row);
  }
  const detail = '按已知作物缩小候选：' + crops.map(c => `${c.zh || c.code}（${scopedClasses(c.code).map(x => shortDisease(x.zh, c.zh)).join('、')}）`).join('；');
  cropPick.title = detail;
  cropSel.title = detail;
}
function renderVision() {
  visionEl.dataset.state = vision === true ? 'ready' : vision === false ? 'off' : 'unknown';
  const count = visionInfo && Number.isFinite(visionInfo.classes) ? visionInfo.classes : 0;
  const crops = visionInfo && Array.isArray(visionInfo.crops) ? visionInfo.crops.length : 0;
  const family = visionInfo?.family;
  let text;
  if (vision === true) {
    if (isScoped()) text = `本地 CNN 初筛已就绪 · ${crops} 种作物的 ${count} 个识别类别`;
    else {
      const scope = family === 'field' ? '自然环境实验版' : family === 'tomato' ? '番茄' : '多作物';
      text = `本地 CNN 已就绪 · ${scope}${count ? ` ${count} 类` : ''}叶片识别`;
    }
  } else {
    text = vision === false ? '本地 CNN 未就绪 · 照片暂无法诊断' : '视觉服务状态读取中…';
  }
  const err = visionInfo && typeof visionInfo.error === 'string' ? visionInfo.error.trim() : '';
  visionEl.title = vision === false ? err : '';
  visionText.textContent = text;
  renderCrops();
  renderScope();
}

/* ---------- controls ---------- */
function update() {
  const connecting = socket && socket.readyState === 0;
  statusEl.textContent = connecting ? '连接中' : !connected ? '已断开' : !ready ? '连接中' : busy ? '回答中' : demo ? '体验模式' : current?.configured ? '已配置' : '待配置';
  statusEl.className = ready && (current?.configured || demo) ? (busy ? 'busy' : 'ok') : '';
  keysBtn.hidden = demo;
  keysBtn.disabled = !ready || busy || saving || historyLoading;
  keysBtn.textContent = current?.configured ? '管理密钥' : '设置密钥';
  keysBtn.classList.toggle('configured', !!current?.configured);
  const locked = !ready || busy || saving || historyLoading;
  modelSel.disabled = locked || modelSel.length < 2;
  levelSel.disabled = locked || levelSel.length < 2;
  go.disabled = !ready || saving || historyLoading || (!busy && !input.value.trim() && !photo);
  go.textContent = busy ? '■' : '↑';
  go.setAttribute('aria-label', busy ? '停止' : '发送');
  go.classList.toggle('busy', busy);
  attachBtn.disabled = locked;
  photoInput.disabled = locked;
  cropSel.disabled = locked || cropPick.hidden;
  newPlantBtn.disabled = locked;
  if (resetBtn) resetBtn.disabled = historyEnabled && (busy || saving || historyLoading);
  if (historyNewBtn) historyNewBtn.disabled = !historyEnabled || !ready || !current || busy || saving || historyLoading;
  libraryEl.classList.toggle('locked', busy || historyLoading || !ready);
}

/* ---------- drawer ---------- */
const isMobile = () => window.matchMedia('(max-width: 900px)').matches;
function openDrawer() {
  if (ready && !busy) sendMsg({ type: 'library' });
  if (!isMobile()) {
    const target = plantsEl.querySelector('.plant-row.selected .plant-main') || plantsEl.querySelector('.plant-main');
    target?.focus();
    return;
  }
  document.body.classList.add('drawer-open');
  menuBtn.setAttribute('aria-expanded', 'true');
}
function closeDrawer() {
  document.body.classList.remove('drawer-open');
  menuBtn.setAttribute('aria-expanded', 'false');
}

/* ---------- library ---------- */
const threadKey = (id = selectedPlantId, provider = current?.provider) => `${provider || ''}:${id == null ? 'none' : id}`;
function dropPlantThreads(id) {
  for (const key of [...threads.keys()]) {
    if (key.endsWith(':' + id)) threads.delete(key);
  }
}
function plantName(id) {
  const p = plants.find(x => x.id === id);
  return p && typeof p.name === 'string' && p.name.trim() ? p.name.trim() : `档案 #${id}`;
}
function metaOf(p) {
  const parts = [];
  for (const key of ['species', 'variety', 'stage', 'location', 'pot', 'summary', 'notes', 'note']) {
    const v = p?.[key];
    if (typeof v === 'string' && v.trim()) parts.push(v.trim());
  }
  return [...new Set(parts)].slice(0, 3).join(' · ');
}
function updateContextChip() {
  if (selectedPlantId === null) {
    contextChip.textContent = '通用对话';
    contextChip.classList.add('none');
  } else {
    contextChip.textContent = `档案 · ${plantName(selectedPlantId)}`;
    contextChip.classList.remove('none');
  }
}
function renderPlants() {
  plantsEl.replaceChildren();
  if (!libraryLoaded) {
    plantsEl.append(el('div', 'empty', '正在读取植物档案…'));
    return;
  }
  const general = el('div', 'plant-row general' + (selectedPlantId === null ? ' selected' : ''));
  const gbtn = el('button', 'plant-main');
  gbtn.type = 'button';
  gbtn.setAttribute('aria-pressed', String(selectedPlantId === null));
  const gav = el('span', 'plant-avatar', '通');
  const ginfo = el('span', 'plant-info');
  ginfo.append(el('span', 'plant-name', '通用对话'), el('span', 'plant-meta', '不关联植株档案'));
  gbtn.append(gav, ginfo);
  gbtn.onclick = () => selectPlant(null);
  general.append(gbtn);
  plantsEl.append(general);

  if (!plants.length) {
    plantsEl.append(el('div', 'empty', '还没有植物档案。可以在对话里说「帮我建一份番茄档案」，或点右上角「＋ 新建」填入示例。'));
    return;
  }
  for (const p of plants) {
    if (!p || !Number.isInteger(p.id)) continue;
    const id = p.id;
    const name = typeof p.name === 'string' && p.name.trim() ? p.name.trim() : `档案 #${id}`;
    const row = el('div', 'plant-row' + (selectedPlantId === id ? ' selected' : ''));
    row.dataset.id = String(id);
    const btn = el('button', 'plant-main');
    btn.type = 'button';
    btn.setAttribute('aria-pressed', String(selectedPlantId === id));
    const info = el('span', 'plant-info');
    info.append(el('span', 'plant-name', name));
    const meta = metaOf(p);
    if (meta) info.append(el('span', 'plant-meta', meta));
    btn.append(el('span', 'plant-avatar', name.slice(0, 1)), info);
    btn.onclick = () => selectPlant(id);
    const links = el('span', 'plant-links');
    const report = el('a', '', '报告');
    report.href = `/report/${id}`;
    report.target = '_blank';
    report.rel = 'noopener';
    report.title = '打开可打印的植物档案报告';
    const cal = el('a', '', '日历');
    cal.href = `/calendar/${id}`;
    cal.target = '_blank';
    cal.rel = 'noopener';
    cal.title = '打开复查日历';
    links.append(report, cal);
    row.append(btn, links);
    plantsEl.append(row);
  }
}
function dueInfo(item) {
  if (!item || typeof item !== 'object') return null;
  const pid = Number.isInteger(item.plantId) ? item.plantId : Number.isInteger(item.plant_id) ? item.plant_id : null;
  const title = item.title || item.task || item.label || item.action || item.note || item.name || '养护待办';
  const dateRaw = item.due_date || item.dueDate || item.due_on || item.date || item.scheduled_date || item.due || item.at || '';
  const date = dateRaw ? String(dateRaw).slice(0, 10) : '';
  return { pid, title: String(title), date };
}
function calLink(pid) {
  const a = el('a', 'due-cal');
  a.href = `/calendar/${pid}`;
  a.target = '_blank';
  a.rel = 'noopener';
  a.title = '查看复查日历';
  a.setAttribute('aria-label', '查看复查日历');
  a.innerHTML = '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><rect x="3" y="5" width="18" height="16" rx="3"/><path d="M8 3v4M16 3v4M3 10h18"/></svg>';
  return a;
}
function renderDue() {
  dueEl.replaceChildren();
  if (!libraryLoaded) {
    dueEl.append(el('div', 'empty', '正在读取…'));
    return;
  }
  const list = Array.isArray(due) ? due : [];
  const items = list.map(dueInfo).filter(Boolean);
  if (!items.length) {
    dueEl.append(el('div', 'empty', '暂无到期任务。复查计划到期后会出现在这里。'));
    return;
  }
  for (const d of items) {
    const row = el('div', 'due-row');
    const btn = el('button', 'due-main');
    btn.type = 'button';
    btn.append(el('span', 'due-plant', '● ' + (d.pid !== null ? plantName(d.pid) : '通用')));
    btn.append(el('span', 'due-title', d.title));
    if (d.date) btn.append(el('span', 'due-date', `到期 ${d.date}`));
    btn.onclick = () => {
      if (busy || historyLoading || !ready) return;
      if (d.pid !== null && plants.some(p => p.id === d.pid) && selectedPlantId !== d.pid) {
        selectPlant(d.pid, { keepDrawer: true });
      }
      fillPrompt(`我的植物「${d.pid !== null ? plantName(d.pid) : '植物'}」有到期任务：${d.title}${d.date ? `（${d.date}）` : ''}，请帮我查看并给出处理建议。`);
      closeDrawer();
    };
    row.append(btn);
    if (d.pid !== null) row.append(calLink(d.pid));
    dueEl.append(row);
  }
}
function applyLibrary(m) {
  libraryLoaded = true;
  plants = Array.isArray(m.plants) ? m.plants.filter(p => p && Number.isInteger(p.id)) : [];
  due = Array.isArray(m.due) ? m.due : [];
  vision = typeof m.vision === 'boolean' ? m.vision : null;
  visionInfo = m.visionInfo && typeof m.visionInfo === 'object' ? m.visionInfo : null;
  if (selectedPlantId !== null && !plants.some(p => p.id === selectedPlantId)) {
    if (!busy) {
      if (historyEnabled) switchPlantScope(null);
      else {
        dropPlantThreads(selectedPlantId);
        selectedPlantId = null;
        thread.replaceChildren();
        intro.hidden = false;
      }
    }
  }
  renderVision();
  renderPlants();
  renderDue();
  updateContextChip();
  if (!photo) resetHint();
  update();
  syncBoot();
}
function reconcileSelection() {
  if (selectedPlantId !== null && !plants.some(p => p.id === selectedPlantId)) {
    if (historyEnabled) {
      switchPlantScope(null);
      return;
    }
    dropPlantThreads(selectedPlantId);
    selectedPlantId = null;
    thread.replaceChildren();
    intro.hidden = false;
    renderPlants();
    updateContextChip();
  }
}
function switchPlantScope(next) {
  saveDraft();
  selectedPlantId = next;
  prefs.plants[modeKey()] = next;
  savePrefs();
  renderPlants();
  updateContextChip();
  enterCurrentScope();
}
function selectPlant(id, opts = {}) {
  if (busy || historyLoading) return;
  const next = Number.isInteger(id) && plants.some(p => p.id === id) ? id : null;
  if (next !== selectedPlantId) {
    if (historyEnabled) {
      switchPlantScope(next);
    } else {
      threads.set(threadKey(selectedPlantId), [...thread.childNodes]);
      selectedPlantId = next;
      thread.replaceChildren(...(threads.get(threadKey(selectedPlantId)) || []));
      intro.hidden = thread.childNodes.length > 0;
      renderPlants();
      updateContextChip();
      mainEl.scrollTop = mainEl.scrollHeight;
    }
  }
  if (!opts.keepDrawer) closeDrawer();
  update();
}

/* ---------- history UI & transport ---------- */
function normalizeConversations(list) {
  if (!Array.isArray(list)) return [];
  const out = [];
  for (const c of list) {
    if (!c || typeof c.id !== 'string' || !c.id) continue;
    const title = typeof c.title === 'string' && c.title.trim() ? c.title.trim() : '未命名对话';
    out.push({ id: c.id, title, updatedAt: c.updatedAt });
  }
  return out;
}
function renderHistory() {
  if (!historyListEl) return;
  if (!ready || !current) {
    historyListEl.replaceChildren(el('div', 'history-empty', '正在读取对话记录…'));
    return;
  }
  if (!historyEnabled) {
    historyListEl.replaceChildren(el('div', 'history-empty', '当前服务未启用历史记录，请重启新版服务'));
    return;
  }
  if (!conversations.length) {
    historyListEl.replaceChildren(el('div', 'history-empty', historyLoading ? '正在读取对话记录…' : '暂无历史对话'));
    return;
  }
  const locked = busy || saving || historyLoading || !ready;
  const frag = document.createDocumentFragment();
  for (const c of conversations) {
    const active = c.id === activeConversationId;
    const row = el('div', 'history-row' + (active ? ' active' : ''));
    row.dataset.id = c.id;
    const open = el('button', 'history-open', c.title);
    open.type = 'button';
    open.title = c.title;
    if (active) open.setAttribute('aria-current', 'true');
    open.disabled = locked;
    open.onclick = () => openConversation(c.id);
    const del = el('button', 'history-delete', '删除');
    del.type = 'button';
    del.title = `删除对话：${c.title}`;
    del.disabled = locked;
    del.onclick = () => deleteConversation(c.id);
    row.append(open, del);
    frag.append(row);
  }
  historyListEl.replaceChildren(frag);
}
function enterCurrentScope() {
  invalidateHistory();
  clearThreadView();
  activeConversationId = savedConversation();
  conversations = [];
  renderHistory();
  restoreDraft();
  update();
  if (canHistory()) requestHistory(activeConversationId);
}
function requestHistory(conversationId) {
  if (!canHistory()) { renderHistory(); return; }
  const requestId = ++historyReqSeq;
  pendingHistory = {
    kind: 'history', requestId, scopeKey: scopeKey(),
    plantId: selectedPlantId, provider: current.provider,
    conversationId: conversationId ?? null
  };
  historyLoading = true;
  renderHistory();
  update();
  if (!sendMsg({ type: 'history', plantId: selectedPlantId, conversationId: conversationId ?? null, requestId })) {
    pendingHistory = null;
    historyLoading = false;
    renderHistory();
    update();
  }
}
function openConversation(id) {
  if (!historyEnabled || busy || saving || historyLoading || !ready || !current) return;
  if (id === activeConversationId) { closeDrawer(); return; }
  saveDraft();
  activeConversationId = id;
  prefs.convs[scopeKey()] = id;
  savePrefs();
  clearThreadView();
  restoreDraft();
  renderHistory();
  update();
  closeDrawer();
  requestHistory(id);
}
function deleteConversation(id) {
  if (!historyEnabled || busy || saving || historyLoading || !ready || !current) return;
  const conv = conversations.find(c => c.id === id);
  const title = conv?.title || '这条对话';
  if (!window.confirm(`确定删除对话「${title}」吗？删除后无法恢复，档案不会被删除。`)) return;
  const requestId = ++historyReqSeq;
  pendingHistory = {
    kind: 'delete', requestId, deletingId: id, scopeKey: scopeKey(),
    plantId: selectedPlantId, provider: current.provider
  };
  historyLoading = true;
  renderHistory();
  update();
  if (!sendMsg({ type: 'deleteHistory', plantId: selectedPlantId, conversationId: id, requestId })) {
    pendingHistory = null;
    historyLoading = false;
    renderHistory();
    update();
  }
}
function onHistorySaved(m) {
  if (!historyEnabled) return;
  const provider = typeof m.provider === 'string' ? m.provider : '';
  const plantId = m.plantId ?? null;
  if (!current || provider !== current.provider || plantId !== selectedPlantId) return;
  const cid = typeof m.conversationId === 'string' && m.conversationId ? m.conversationId : null;
  if (cid) {
    activeConversationId = cid;
    prefs.convs[scopeKey()] = cid;
    savePrefs();
  }
  conversations = normalizeConversations(m.conversations);
  renderHistory();
  update();
}
function onHistory(m) {
  if (!historyEnabled) return;
  const p = pendingHistory;
  if (!p || m.requestId !== p.requestId) return;
  pendingHistory = null;
  historyLoading = false;
  const sameScope = p.scopeKey === scopeKey()
    && p.plantId === selectedPlantId
    && p.provider === current?.provider
    && (m.provider ?? '') === p.provider
    && (m.plantId ?? null) === p.plantId;
  if (!sameScope) {
    renderHistory();
    update();
    if (canHistory() && !pendingHistory) requestHistory(activeConversationId);
    return;
  }
  conversations = normalizeConversations(m.conversations);
  if (p.kind === 'delete') {
    if (p.deletingId === activeConversationId) {
      drafts.delete(`${scopeKey()}#${p.deletingId}`);
      activeConversationId = null;
      delete prefs.convs[scopeKey()];
      savePrefs();
      restoreDraft();
      renderHistory();
      renderHistoryTurns([]);
      update();
      return;
    }
    if (activeConversationId) {
      renderHistory();
      update();
      requestHistory(activeConversationId);
      return;
    }
    delete prefs.convs[scopeKey()];
    savePrefs();
    renderHistory();
    renderHistoryTurns([]);
    update();
    return;
  }
  const cid = typeof m.conversationId === 'string' && m.conversationId ? m.conversationId : null;
  const requested = p.conversationId ?? null;
  activeConversationId = cid;
  if (cid) prefs.convs[scopeKey()] = cid;
  else delete prefs.convs[scopeKey()];
  savePrefs();
  if (cid !== requested) {
    if (requested) drafts.delete(`${scopeKey()}#${requested}`);
    restoreDraft();
  }
  renderHistory();
  renderHistoryTurns(Array.isArray(m.turns) ? m.turns : []);
  update();
}
function renderHistoryTurns(turns) {
  clearThreadView();
  if (!Array.isArray(turns) || !turns.length) {
    intro.hidden = false;
    mainEl.scrollTop = 0;
    return;
  }
  for (const t of turns) {
    if (!t || typeof t !== 'object') continue;
    replayTurn(t);
  }
  intro.hidden = true;
  mainEl.scrollTop = mainEl.scrollHeight;
}
function replayTurn(t) {
  const text = typeof t.text === 'string' ? t.text : '';
  const photoUrl = typeof t.photo === 'string' ? safeUrl(t.photo) : '';
  count = 0;
  started = performance.now();
  toolCards.clear();
  confirmIds.clear();
  startTurn(text, photoUrl || null);
  const events = Array.isArray(t.events) ? t.events : [];
  for (const ev of events) {
    if (!ev || typeof ev !== 'object') continue;
    if (ev.type === 'plan') showPlan(ev.text);
    else if (ev.type === 'text') appendAnswer(ev.text);
    else if (ev.type === 'calling') onCalling(ev);
    else if (ev.type === 'tool') onTool(ev);
    else if (ev.type === 'confirm') onConfirm(ev, { history: true });
  }
  const state = t.status === 'aborted' ? '已停止' : t.status === 'failed' ? '未完成' : '已完成';
  const ms = Number(t.elapsed);
  finalizeTurn(state, Number.isFinite(ms) ? ms : null);
}
function tryRestoreModel(models) {
  const saved = prefs.models[modeKey()];
  if (!saved || typeof saved !== 'object' || typeof saved.provider !== 'string' || typeof saved.id !== 'string') {
    bootModelSettled = true;
    return false;
  }
  const list = Array.isArray(models) ? models : [];
  const idx = list.findIndex(m => m && m.provider === saved.provider && m.id === saved.id);
  if (idx < 0) {
    bootModelSettled = true;
    return false;
  }
  const curIdx = list.findIndex(m => m && m.current);
  const cur = list[curIdx];
  if (idx !== curIdx) {
    if (!sendMsg({ type: 'change', index: idx })) { bootModelSettled = true; return false; }
    return true;
  }
  const thinking = Array.isArray(cur?.thinking) ? cur.thinking : [];
  const level = typeof saved.level === 'string' && thinking.includes(saved.level) ? saved.level : null;
  if (level && level !== cur.thinkingLevel) {
    if (!sendMsg({ type: 'change', index: idx, level })) { bootModelSettled = true; return false; }
    return true;
  }
  bootModelSettled = true;
  return false;
}
function saveCurrentModel() {
  if (!historyEnabled || !current) return;
  prefs.models[modeKey()] = {
    provider: current.provider,
    id: current.id,
    level: levelSel.value || current.thinkingLevel || 'auto'
  };
  savePrefs();
}
function applySavedPlant() {
  bootPlantSettled = true;
  const saved = prefs.plants[modeKey()];
  const next = Number.isInteger(saved) && plants.some(p => p.id === saved) ? saved : null;
  if (next !== selectedPlantId) {
    selectedPlantId = next;
    renderPlants();
    updateContextChip();
  }
  activeConversationId = savedConversation();
  conversations = [];
  renderHistory();
}
function syncBoot() {
  if (!historyEnabled || !ready || !connected || !current) return;
  if (!bootModelSettled || !libraryLoaded) return;
  if (!bootPlantSettled) applySavedPlant();
  if (!bootHistoryStarted) {
    bootHistoryStarted = true;
    requestHistory(activeConversationId);
  }
}
function newConversation() {
  if (!historyEnabled) { resetConnection(); return; }
  if (busy || saving || historyLoading) return;
  if (!connected || !ready || !current) { resetConnection(); return; }
  saveDraft();
  invalidateHistory();
  activeConversationId = null;
  delete prefs.convs[scopeKey()];
  savePrefs();
  drafts.delete(`${scopeKey()}#`);
  clearThreadView();
  restoreDraft();
  renderHistory();
  update();
  closeDrawer();
  if (canHistory()) requestHistory(null);
}

/* ---------- prompt helpers ---------- */
function autoGrow() {
  input.style.height = 'auto';
  input.style.height = Math.min(input.scrollHeight, 140) + 'px';
}
function fillPrompt(text) {
  input.value = text;
  autoGrow();
  update();
  input.focus();
}
function removePhoto() {
  photo = '';
  preview.hidden = true;
  thumb.removeAttribute('src');
}

/* ---------- turn rendering ---------- */
function startTurn(text, imageData) {
  intro.hidden = true;
  const userMsg = el('div', 'msg user');
  if (imageData) {
    const img = el('img');
    img.src = imageData;
    img.alt = '待诊断的叶片照片';
    userMsg.append(img);
  }
  userMsg.append(el('div', 'bubble', text));
  thread.append(userMsg);

  const asst = el('div', 'msg assistant');
  const head = el('div', 'agent-head');
  head.append(el('span', 'agent-name', 'GreenWise'));
  timingEl = el('span', 'timing', '正在分析…');
  head.append(timingEl);
  const body = el('div', 'turn-body');
  asst.append(head, body);
  thread.append(asst);
  turn = { body, answerEl: null, planBox: null, abortedNote: false, outOfScopeReason: '' };
}
function renderBold(node) {
  const raw = node.textContent || '';
  if (!raw.includes('**')) return;
  const frag = document.createDocumentFragment();
  let i = 0;
  while (i < raw.length) {
    const start = raw.indexOf('**', i);
    if (start < 0) { frag.append(document.createTextNode(raw.slice(i))); break; }
    const end = raw.indexOf('**', start + 2);
    if (end < 0) { frag.append(document.createTextNode(raw.slice(i))); break; }
    if (end === start + 2) {
      frag.append(document.createTextNode(raw.slice(i, end + 2)));
      i = end + 2;
      continue;
    }
    if (start > i) frag.append(document.createTextNode(raw.slice(i, start)));
    const strong = document.createElement('strong');
    strong.textContent = raw.slice(start + 2, end);
    frag.append(strong);
    i = end + 2;
  }
  node.replaceChildren(frag);
}
function suppressDuplicateReason(turn, reason) {
  const norm = s => String(s || '').replace(/\s+/g, ' ').trim();
  const target = norm(reason);
  if (!target) return;
  for (const node of turn.body.querySelectorAll('.answer-text')) {
    const text = norm(node.textContent);
    if (!text) continue;
    if (text === target || (target.includes(text) && text.length >= 8)) { node.remove(); continue; }
    const at = text.indexOf(target);
    if (at >= 0) {
      const rest = norm(text.slice(0, at) + ' ' + text.slice(at + target.length));
      if (rest) node.textContent = rest; else node.remove();
    }
  }
}
function appendAnswer(text) {
  if (!turn || typeof text !== 'string' || !text) return;
  if (!turn.answerEl || turn.answerEl.parentNode !== turn.body || turn.body.lastElementChild !== turn.answerEl) {
    turn.answerEl = el('div', 'answer-text');
    turn.body.append(turn.answerEl);
  }
  turn.answerEl.append(text);
}
function appendNotice(text, cls) {
  if (!turn) return;
  turn.body.append(el('div', 'notice ' + (cls || ''), text));
  turn.answerEl = null;
}
function parsePlanSteps(text) {
  if (typeof text !== 'string') return [];
  let lines = text.split(/\r?\n/).map(s => s.trim()).filter(Boolean);
  if (lines.length === 1 && /[；;→]/.test(lines[0])) {
    lines = lines[0].split(/\s*(?:；|;|→)\s*/).map(s => s.trim()).filter(Boolean);
  }
  return lines
    .map(s => s.replace(/^(?:\d+[.、)）]|[-•*·])\s*/, '').trim())
    .filter(Boolean);
}
function showPlan(text) {
  if (!turn) return;
  const steps = parsePlanSteps(text);
  if (!steps.length) return;
  if (!turn.planBox) {
    turn.planBox = el('div', 'plan-box');
    turn.body.prepend(turn.planBox);
  }
  turn.planBox.replaceChildren(el('span', 'plan-title', '执行计划'));
  if (steps.length === 1) {
    turn.planBox.append(el('p', '', steps[0]));
  } else {
    const list = el('ol');
    for (const s of steps) list.append(el('li', '', s));
    turn.planBox.append(list);
  }
}

/* ---------- tool cards ---------- */
function createToolCard(id, label, name) {
  const card = el('div', 'tool-card');
  const head = el('div', 'tool-head');
  head.append(el('span', 'tool-dot'), el('span', 'tool-title', label));
  if (name) head.append(el('code', 'tool-name', name));
  const state = el('span', 'tool-state', '执行中…');
  head.append(state);
  const body = el('div', 'tool-body');
  card.append(head, body);
  if (turn) {
    turn.body.append(card);
    turn.answerEl = null;
  }
  const item = { card, body, state, label, name, id };
  toolCards.set(id, item);
  return item;
}
function ensureToolCard(id, label, name) {
  return toolCards.get(id) || createToolCard(id, label, name);
}
function onCalling(m) {
  if (!turn) return;
  count++;
  const id = m.id != null ? String(m.id) : `call-${count}`;
  const label = m.label || m.name || '工具调用';
  const name = typeof m.name === 'string' ? m.name : '';
  const item = createToolCard(id, label, name);
  const argsWrap = el('details', 'tool-args');
  argsWrap.append(el('summary', '', '查看参数'));
  let argsText;
  try {
    argsText = m.args === undefined || m.args === null ? '（无参数）' : JSON.stringify(m.args, null, 2);
  } catch {
    argsText = String(m.args);
  }
  argsWrap.append(el('pre', '', argsText));
  item.card.insertBefore(argsWrap, item.body);
  if (timingEl) timingEl.textContent = `正在调用 ${label}…`;
}
function onTool(m) {
  if (!turn) return;
  const id = m.id != null ? String(m.id) : '';
  const item = ensureToolCard(id, m.label || m.name || '工具结果', typeof m.name === 'string' ? m.name : '');
  toolCards.delete(id);
  item.card.classList.add(m.isError ? 'failed' : 'done');
  const elapsed = fmtElapsed(m.elapsed);
  item.state.textContent = `${m.isError ? '失败' : '完成'}${elapsed ? ' · ' + elapsed : ''}`;
  renderToolResult(item, m);
  if (timingEl) {
    timingEl.textContent = toolCards.size ? `仍有 ${toolCards.size} 项调用中…` : '已调用工具，正在整理…';
  }
}
function renderToolResult(item, m) {
  const { body, name } = item;
  body.replaceChildren();
  const raw = typeof m.result === 'string' ? m.result : m.result == null ? '' : JSON.stringify(m.result);
  const data = parseData(m.result);
  if (m.isError) {
    let msg = '';
    if (data && typeof data === 'object' && !Array.isArray(data)) {
      if (typeof data.error === 'string') msg = data.error;
      else if (typeof data.message === 'string') msg = data.message;
    } else if (typeof data === 'string') msg = data;
    body.append(el('div', 'tool-error', msg || raw || '工具调用失败'));
    return;
  }
  if (name === 'diagnose' && data && typeof data === 'object' && !Array.isArray(data) && (data.label || data.out_of_scope === true)) {
    renderDiagnose(body, data);
    return;
  }
  if (name === 'similar' && data && typeof data === 'object' && Array.isArray(data.matches)) {
    renderSimilar(body, data.matches);
    return;
  }
  if (name === 'knowledge_search') {
    const list = Array.isArray(data) ? data : data && Array.isArray(data.results) ? data.results : null;
    if (list) {
      renderSources(body, list);
      return;
    }
  }
  if (data && typeof data === 'object' && !Array.isArray(data)) {
    const link = safeUrl(data.url);
    if (link && (typeof data.title === 'string' || name === 'report')) {
      renderLinkCard(body, link, typeof data.title === 'string' && data.title.trim() ? data.title.trim() : name === 'report' ? '查看养护报告' : '打开链接');
      return;
    }
    if (name === 'quality' && typeof data.pass === 'boolean') {
      renderQuality(body, data);
      return;
    }
    if (data.cancelled === true && typeof data.message === 'string') {
      body.append(el('div', 'notice muted', data.message));
      return;
    }
    if (typeof data.error === 'string' && Object.keys(data).length <= 2) {
      body.append(el('div', 'tool-error', data.error));
      return;
    }
  }
  const text = data === null ? raw : typeof data === 'string' ? data : JSON.stringify(data, null, 2);
  body.append(el('pre', 'tool-pre', text || '（无返回内容）'));
}
function renderOutOfScope(body, data) {
  const wrap = el('div', 'diag-refuse');
  const head = el('div', 'refuse-head');
  head.append(el('span', 'badge warn', '超出当前支持范围'));
  head.append(el('strong', '', '本次不做病害判断'));
  wrap.append(head);
  const reason = typeof data.reason === 'string' && data.reason.trim()
    ? data.reason.trim()
    : '这张照片未落入当前支持的作物与识别类别范围。';
  if (turn) turn.outOfScopeReason = reason;
  wrap.append(el('p', 'refuse-reason', reason));
  const crops = visionInfo && Array.isArray(visionInfo.crops) ? visionInfo.crops.length : 0;
  const count = visionInfo && Number.isFinite(visionInfo.classes) ? visionInfo.classes : 0;
  const scopeText = isScoped() && crops && count
    ? `${crops} 种作物的 ${count} 个识别类别（含健康）`
    : '支持作物';
  wrap.append(el('p', 'refuse-next', `请确认拍摄的是${scopeText}的单叶照片，或改选已知作物、补拍清晰叶片后重试；本次不生成候选、相似病例或保存建议。`));
  body.append(wrap);
}
function renderDiagnose(body, data) {
  if (data.out_of_scope === true || (isScoped() && typeof data.label === 'string' && !knownLabel(data.label))) {
    renderOutOfScope(body, data);
    return;
  }
  const wrap = el('div', 'diag');
  const grid = el('div', 'diag-grid');
  const main = el('div', 'diag-main');
  const labelRow = el('div', 'diag-label');
  labelRow.append(document.createTextNode(labelName(data.label)));
  if (typeof data.label === 'string') labelRow.append(el('code', '', data.label));
  main.append(labelRow);
  const conf = el('div', 'diag-conf', isScoped() ? '模型置信度（26 类全局）' : data.crop ? '模型置信度（全局）' : '模型置信度');
  conf.append(el('strong', '', pct(data.confidence)));
  main.append(conf);
  if (data.crop && Number.isFinite(data.conditional_confidence)) {
    const conditional = el('div', 'diag-conf', isScoped() ? '所选作物内条件概率（受选择影响）' : '仅在所选作物内的概率');
    conditional.append(el('strong', '', pct(data.conditional_confidence)));
    main.append(conditional);
  }
  const badges = el('div', 'diag-badges');
  badges.append(el('span', 'badge info', '本地 CNN 初筛 · 非确诊'));
  if (data.uncertain === true) {
    badges.append(el('span', 'badge', '结果不确定 · 建议补拍清晰叶片或咨询农技人员'));
  }
  if (data.crop && data.crop.warning) {
    badges.append(el('span', 'badge', String(data.crop.warning)));
  }
  main.append(badges);
  const top3 = (Array.isArray(data.top3) ? data.top3.filter(x => x && typeof x === 'object') : [])
    .filter(t => typeof t.label !== 'string' || knownLabel(t.label));
  if (top3.length) {
    const bars = el('div', 'bars');
    for (const t of top3.slice(0, 3)) {
      const v = Number(t.confidence ?? t.score ?? t.prob ?? 0);
      const row = el('div', 'bar-row');
      row.append(el('span', 'bar-name', labelName(t.label)));
      const track = el('span', 'bar-track');
      const fill = el('span', 'bar-fill');
      const width = Math.max(2, Math.min(100, Number.isFinite(v) ? (v <= 1 ? v * 100 : v) : 0));
      fill.style.width = width + '%';
      track.append(fill);
      row.append(track, el('span', 'bar-val', pct(v)));
      bars.append(row);
    }
    main.append(bars);
  }
  grid.append(main);
  const heat = safeUrl(data.heatmap);
  if (heat) {
    const fig = el('figure', 'diag-heat');
    const img = el('img');
    img.src = heat;
    img.alt = 'Grad-CAM 关注区域热力图（模型关注区域，非确诊病斑）';
    img.loading = 'lazy';
    img.onerror = () => fig.remove();
    fig.append(img, el('figcaption', '', '热力图 · 模型关注区域'));
    grid.append(fig);
  }
  wrap.append(grid);
  if (data.similar && Array.isArray(data.similar.matches) && data.similar.matches.length) {
    wrap.append(el('div', 'disclaimer', '相似标注病例（来自训练集，仅作对照）：'));
    renderSimilar(wrap, data.similar.matches);
  } else if (typeof data.similar_error === 'string' && data.similar_error) {
    wrap.append(el('div', 'disclaimer', '相似病例暂不可用：' + data.similar_error));
  }
  wrap.append(el('div', 'disclaimer', '以上为本地 CNN 初筛结果，仅作养护参考，不能替代专业诊断；热力图显示模型关注区域（非确诊病斑），相似病例为训练集标注样本，相似度不等于置信度。诊断结果不会自动写入档案。'));
  body.append(wrap);
}
function renderSimilar(body, matches) {
  const list = matches.filter(x => x && typeof x === 'object' && (typeof x.label !== 'string' || knownLabel(x.label)));
  if (!list.length) {
    body.append(el('pre', 'tool-pre', '没有找到相似病例。'));
    return;
  }
  const grid = el('div', 'matches');
  for (const mt of list) {
    const card = el('div', 'match');
    const src = safeUrl(mt.image);
    if (src) {
      const img = el('img');
      img.src = src;
      img.alt = `相似病例：${labelName(mt.label)}`;
      img.loading = 'lazy';
      img.onerror = () => img.remove();
      card.append(img);
    }
    const meta = el('div', 'match-meta');
    meta.append(el('strong', '', labelName(mt.label)));
    meta.append(el('small', '', `相似度 ${pct(mt.score)}`));
    card.append(meta);
    grid.append(card);
  }
  body.append(grid);
}
function renderSources(body, list) {
  const items = list.filter(x => x && typeof x === 'object');
  if (!items.length) {
    body.append(el('pre', 'tool-pre', '知识库未返回相关条目。'));
    return;
  }
  const wrap = el('div', 'sources');
  for (const it of items) {
    const card = el('div', 'source');
    const url = safeUrl(it.url);
    const titleText = typeof it.title === 'string' && it.title.trim() ? it.title.trim() : '未命名来源';
    if (url) {
      const a = el('a', 'source-title');
      a.href = url;
      a.target = '_blank';
      a.rel = 'noopener noreferrer';
      a.append(document.createTextNode(titleText), el('span', 'arrow', '↗'));
      card.append(a);
    } else {
      card.append(el('span', 'source-title', titleText));
    }
    if (typeof it.text === 'string' && it.text.trim()) appendSourceText(card, it.text.trim());
    const foot = el('div', 'source-foot');
    if (url) {
      const a = el('a', '', '打开来源');
      a.href = url;
      a.target = '_blank';
      a.rel = 'noopener noreferrer';
      foot.append(a);
    }
    if (typeof it.score === 'number' && Number.isFinite(it.score)) {
      foot.append(el('span', '', `相关度 ${it.score.toFixed(2)}`));
    }
    if (foot.childNodes.length) card.append(foot);
    wrap.append(card);
  }
  body.append(wrap);
}
function appendSourceText(card, text) {
  const limit = 90;
  if (text.length <= limit) {
    card.append(el('p', 'source-text', text));
    return;
  }
  const summary = el('p', 'source-text', text.slice(0, 72).replace(/\s+/g, ' ').trim() + '…');
  const full = el('p', 'source-text source-full', text);
  full.hidden = true;
  const toggle = el('button', 'source-toggle', '展开全文');
  toggle.type = 'button';
  toggle.setAttribute('aria-expanded', 'false');
  toggle.onclick = () => {
    const open = full.hidden;
    full.hidden = !open;
    summary.hidden = open;
    toggle.textContent = open ? '收起' : '展开全文';
    toggle.setAttribute('aria-expanded', String(open));
  };
  card.append(summary, full, toggle);
}
function renderLinkCard(body, url, title) {
  const a = el('a', 'link-card');
  a.href = url;
  a.target = '_blank';
  a.rel = 'noopener';
  const text = el('span', 'link-text');
  text.append(el('strong', '', String(title)), el('small', '', url));
  a.append(el('span', 'link-icon', '↗'), text);
  body.append(a);
}
function renderQuality(body, data) {
  const row = el('div', 'quality' + (data.pass ? '' : ' fail'));
  row.append(el('span', 'q-tag', data.pass ? '质量通过' : '质量未通过'));
  const reason = typeof data.reason === 'string' && data.reason.trim()
    ? data.reason.trim()
    : data.pass ? '照片清晰度满足诊断要求。' : '照片质量不足，请补拍清晰叶片。';
  row.append(el('span', '', reason));
  body.append(row);
}
function onConfirm(m, opts = {}) {
  if (!turn) return;
  const history = !!(opts && opts.history === true);
  if (m.id === undefined || m.id === null) {
    if (!history) return;
  } else {
    const key = String(m.id);
    if (confirmIds.has(key)) return;
    confirmIds.add(key);
  }

  const card = el('div', 'confirm-card');
  const head = el('div', 'confirm-head');
  head.append(el('span', 'c-icon', '!'), el('strong', '', m.label || '需要你确认'), el('span', 'c-tag', '写操作确认'));
  card.append(head);
  if (m.args !== undefined && m.args !== null && !(typeof m.args === 'object' && !Array.isArray(m.args) && !Object.keys(m.args).length)) {
    const pre = el('pre', 'confirm-args');
    try { pre.textContent = typeof m.args === 'string' ? m.args : JSON.stringify(m.args, null, 2); } catch { pre.textContent = String(m.args); }
    card.append(pre);
  }
  const actions = el('div', 'confirm-actions');
  const ok = el('button', 'btn-confirm', '确认执行');
  const no = el('button', 'btn-cancel', '取消');
  ok.type = 'button';
  no.type = 'button';
  const state = el('span', 'confirm-state', '等待确认');
  actions.append(ok, no, state);
  card.append(actions);
  if (history) {
    const allow = m.allow === true;
    ok.disabled = no.disabled = true;
    card.classList.add(allow ? 'allowed' : 'denied');
    state.textContent = allow ? '已确认' : '已取消';
    turn.body.append(card);
    turn.answerEl = null;
    return;
  }
  const decide = allow => {
    if (ok.disabled) return;
    ok.disabled = no.disabled = true;
    const sent = sendMsg({ type: 'confirm', id: m.id, allow });
    card.classList.add(allow ? 'allowed' : 'denied');
    state.textContent = sent ? (allow ? '已确认' : '已取消') : '连接已断开';
  };
  ok.onclick = () => decide(true);
  no.onclick = () => decide(false);
  turn.body.append(card);
  turn.answerEl = null;
}

/* ---------- finish ---------- */
function finalizeTurn(state, elapsedMs) {
  for (const item of toolCards.values()) {
    item.card.classList.add('failed');
    item.state.textContent = '未完成';
  }
  toolCards.clear();
  if (turn) {
    for (const card of turn.body.querySelectorAll('.confirm-card:not(.allowed):not(.denied)')) {
      card.classList.add('denied');
      const state = card.querySelector('.confirm-state');
      if (state) state.textContent = '已结束';
      card.querySelectorAll('button').forEach(b => { b.disabled = true; });
    }
    if (turn.outOfScopeReason) suppressDuplicateReason(turn, turn.outOfScopeReason);
    for (const node of turn.body.querySelectorAll('.answer-text')) renderBold(node);
    const hasAnswer = [...turn.body.querySelectorAll('.answer-text')].some(n => n.textContent.trim());
    const hasError = !!turn.body.querySelector('.notice.error');
    if (state === '已停止' && !hasAnswer && !hasError && !turn.abortedNote) {
      turn.abortedNote = true;
      appendNotice('已停止生成。', 'muted');
    }
    if (state === '未完成' && !hasError) appendNotice('请求未完成，请稍后重试。', 'error');
  }
  if (timingEl) {
    const ms = elapsedMs != null ? elapsedMs : performance.now() - started;
    timingEl.textContent = `${state} · ${count} 次工具调用 · ${(ms / 1000).toFixed(2)} 秒`;
  }
  turn = null;
}
function finish(state) {
  finalizeTurn(state);
  busy = false;
  reconcileSelection();
  update();
  scrollEnd();
}

/* ---------- ws messages ---------- */
function settings(models) {
  const list = Array.isArray(models) ? models : [];
  const next = list.find(m => m.current) || list[0];
  if (!next) return;
  const prevProvider = current?.provider;
  current = next;
  if (saving) {
    saving = false;
    if (keybox.open) keybox.close();
    threads.clear();
    toolCards.clear();
    confirmIds.clear();
    turn = null;
    thread.replaceChildren();
    intro.hidden = false;
    if (historyEnabled) {
      const oldScope = scopeKey();
      delete prefs.convs[oldScope];
      prefs.plants[modeKey()] = null;
      savePrefs();
      drafts.clear();
      activeConversationId = null;
      conversations = [];
      invalidateHistory();
      bootPlantSettled = true;
      bootHistoryStarted = false;
      bootModelSettled = true;
      renderHistory();
    }
    selectedPlantId = null;
    updateContextChip();
    renderPlants();
    setHint(current.configured ? '已保存到本机，首次发送时验证密钥。' : '已删除本机密钥。');
  } else if (!historyEnabled && prevProvider && prevProvider !== current.provider && !busy) {
    threads.set(threadKey(selectedPlantId, prevProvider), [...thread.childNodes]);
    thread.replaceChildren(...(threads.get(threadKey(selectedPlantId, current.provider)) || []));
    intro.hidden = thread.childNodes.length > 0;
    mainEl.scrollTop = mainEl.scrollHeight;
  }
  keysBtn.textContent = current.configured ? '管理密钥' : '设置密钥';
  keysBtn.classList.toggle('configured', !!current.configured);
  modelSel.replaceChildren();
  levelSel.replaceChildren();
  const providerNames = { tongji: '同济', 'zhipu-coding': '智谱 Coding Plan', omp: 'OMP 本地网关' };
  list.forEach((m, i) => {
    modelSel.add(new Option(`${providerNames[m.provider] || m.provider} / ${m.id}`, i, false, !!m.current));
    if (m.current) {
      for (const key of Array.isArray(m.thinking) ? m.thinking : []) {
        levelSel.add(new Option(`${LEVELS[key] || key} · ${key}`, key, false, key === m.thinkingLevel));
      }
    }
  });
  if (!levelSel.length) levelSel.add(new Option('不支持', ''));
  modelSel.title = modelSel.selectedOptions[0]?.text || '';
  update();
}
function handleMessage(m) {
  if (!m || typeof m !== 'object') return;
  if (m.type === 'ready') {
    const prevProvider = current?.provider;
    if (historyEnabled && bootPlantSettled && !saving) saveDraft();
    demo = m.demo === true;
    document.body.classList.toggle('demo', demo);
    demoNote.hidden = !demo;
    historyEnabled = m.historyEnabled === true;
    settings(m.models);
    if (!historyEnabled) {
      bootModelSettled = true;
      bootPlantSettled = true;
      bootHistoryStarted = true;
      ready = true;
      renderHistory();
      if (!photo) resetHint();
      update();
      return;
    }
    if (!bootModelSettled && tryRestoreModel(m.models)) {
      ready = false;
      renderHistory();
      update();
      return;
    }
    saveCurrentModel();
    ready = true;
    if (!photo) resetHint();
    if (bootPlantSettled && prevProvider && prevProvider !== current?.provider) enterCurrentScope();
    syncBoot();
    if (!bootHistoryStarted) renderHistory();
    update();
    return;
  }
  if (m.type === 'library') {
    applyLibrary(m);
    return;
  }
  if (m.type === 'history') {
    onHistory(m);
    return;
  }
  if (m.type === 'historySaved') {
    onHistorySaved(m);
    return;
  }
  if (m.type === 'error' && saving) {
    saving = false;
    keyError.textContent = m.text || '密钥保存失败，请重试。';
    update();
    return;
  }
  if (m.type === 'error' && historyLoading && !busy) {
    invalidateHistory();
    renderHistory();
    update();
    setHint(m.text || '对话记录读取失败，请稍后重试。', 'error');
    return;
  }
  if (!busy) {
    if (m.type === 'error') setHint(m.text || '请求未完成，请稍后重试。', 'error');
    return;
  }
  switch (m.type) {
    case 'plan': showPlan(m.text); break;
    case 'text': appendAnswer(m.text); break;
    case 'calling': onCalling(m); break;
    case 'tool': onTool(m); break;
    case 'confirm': onConfirm(m); break;
    case 'error':
      appendNotice(m.text || '请求未完成，请稍后重试。', 'error');
      finish('未完成');
      break;
    case 'done':
      finish(m.status === 'aborted' ? '已停止' : '已完成');
      break;
  }
  scrollEnd();
}
function connect() {
  bootModelSettled = false;
  bootPlantSettled = false;
  bootHistoryStarted = false;
  libraryLoaded = false;
  historyEnabled = false;
  invalidateHistory();
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  const ws = (socket = new WebSocket(`${proto}://${location.host}/chat`));
  update();
  ws.onopen = () => {
    if (ws !== socket) return;
    connected = true;
    update();
  };
  ws.onclose = () => {
    if (ws !== socket) return;
    connected = false;
    ready = false;
    invalidateHistory();
    if (busy) finish('连接中断');
    renderHistory();
    update();
    setHint('连接已断开，请点击「新对话」重新连接。', 'error');
  };
  ws.onmessage = event => {
    if (ws !== socket) return;
    let m;
    try { m = JSON.parse(event.data); } catch { return; }
    handleMessage(m);
  };
}

/* ---------- key dialog ---------- */
 keysBtn.onclick = () => {
   if (!current) return;
   $('#keyTitle').textContent = current.provider === 'omp' ? `${current.id} · OMP 网关令牌（可选）` : `${current.id} · API Key`;
   $('#keyInfo').textContent = current.provider === 'tongji'
     ? '使用同济 AGI 平台密钥，发送至 agi.tongji.edu.cn。'
     : current.provider === 'omp'
       ? '通过本机 omp auth-gateway 调用；已接入全部 omp 角色与模型（含 GPT）。测试请只用非 GPT 条目，GPT 条目可能产生费用。网关启用认证时填写 omp auth-gateway token；使用 --no-auth 时留空即可。'
       : '使用智谱 Coding Plan 专用密钥。官方限定支持的客户端，自建网页可能被拒绝。不会回退到标准计费接口。';
  $('#forget').hidden = !current.configured;
  keyError.textContent = '';
  keybox.showModal();
  secret.focus();
};
keybox.onclose = () => { secret.value = ''; };
$('#cancel').onclick = () => keybox.close();
function storeKey(key) {
  if (!ready || saving || historyLoading || !current) return;
  if (key !== null && !/^[!-~]{1,512}$/.test(key)) {
    keyError.textContent = '请填写不含空格的 API Key。';
    return;
  }
  saving = true;
  secret.value = '';
  keyError.textContent = '';
  update();
  if (!sendMsg({ type: 'key', provider: current.provider, key })) {
    saving = false;
    keyError.textContent = '连接已断开，请重新连接后再试。';
    update();
  }
}
$('#save').onclick = () => storeKey(secret.value.trim());
$('#forget').onclick = () => storeKey(null);
secret.onkeydown = e => {
  if (e.key === 'Enter') {
    e.preventDefault();
    storeKey(secret.value.trim());
  }
};

/* ---------- model / thinking ---------- */
function changeSetting(e) {
  if (!ready || busy || saving || historyLoading) return;
  ready = false;
  update();
  statusEl.textContent = '切换中';
  const payload = { type: 'change', index: Number(modelSel.value) };
  if (e && e.target === levelSel && levelSel.value !== '') payload.level = levelSel.value;
  if (!sendMsg(payload)) {
    ready = true;
    update();
  }
}
modelSel.onchange = changeSetting;
levelSel.onchange = changeSetting;

/* ---------- composer ---------- */
composer.onsubmit = e => {
  e.preventDefault();
  if (busy) {
    if (sendMsg({ stop: true }) && timingEl) timingEl.textContent = '正在停止…';
    return;
  }
  if (!ready || saving || historyLoading || !current) return;
  const text = input.value.trim() || (photo ? '请根据照片给出养护建议。' : '');
  if (!text) return;
  if (!current.configured && !demo) {
    keysBtn.click();
    return;
  }
  const image = photo;
  busy = true;
  count = 0;
  started = performance.now();
  toolCards.clear();
  confirmIds.clear();
  startTurn(text, image);
  const payload = { text, plantId: selectedPlantId };
  if (historyEnabled) payload.conversationId = activeConversationId;
  if (image) payload.image = image;
  if (image && cropSel.value) payload.crop = cropSel.value;
  if (!sendMsg(payload)) {
    appendNotice('连接已断开，请点击「新对话」重新连接。', 'error');
    finish('连接中断');
    return;
  }
  if (historyEnabled) drafts.delete(`${scopeKey()}#${activeConversationId || ''}`);
  input.value = '';
  removePhoto();
  autoGrow();
  resetHint();
  update();
  scrollEnd();
  input.focus();
};
input.oninput = () => {
  autoGrow();
  update();
};
input.onkeydown = e => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    if (!busy) composer.requestSubmit();
  }
};
attachBtn.onclick = () => {
  if (!attachBtn.disabled) photoInput.click();
};
photoInput.onchange = async e => {
  const file = e.target.files && e.target.files[0];
  if (!file) return;
  e.target.value = '';
  try {
    if (file.size > 12e6) throw new Error('size');
    const bitmap = await createImageBitmap(file);
    const scale = Math.min(1, 900 / Math.max(bitmap.width, bitmap.height));
    const c = document.createElement('canvas');
    c.width = Math.max(1, Math.round(bitmap.width * scale));
    c.height = Math.max(1, Math.round(bitmap.height * scale));
    c.getContext('2d').drawImage(bitmap, 0, 0, c.width, c.height);
    bitmap.close();
    const url = c.toDataURL('image/jpeg', 0.78);
    if (url.length > 950000) throw new Error('large');
    photo = url;
    thumb.src = photo;
    preview.hidden = false;
    resetHint();
    if (vision === false) setHint('本地 CNN 尚未就绪，照片可能无法诊断；仍可发送文字咨询。', 'warn');
    update();
  } catch {
    setHint('无法读取照片，请选择 12 MB 以内的 JPG、PNG 或 WebP，且压缩后不超过大小限制。', 'warn');
  }
};
$('#remove').onclick = () => {
  removePhoto();
  resetHint();
  update();
  input.focus();
};
cropSel.onchange = () => {
  updateCropInfo();
};

/* ---------- examples / drawer / reset ---------- */
document.querySelectorAll('.intro-examples button').forEach(b => {
  b.onclick = () => fillPrompt(b.dataset.prompt || b.textContent);
});
libExamples.querySelectorAll('button').forEach(b => {
  b.onclick = () => {
    if (busy || !ready) return;
    fillPrompt(b.dataset.prompt || b.textContent);
    closeDrawer();
  };
});
newPlantBtn.onclick = () => {
  if (busy || !ready) return;
  fillPrompt('帮我建一份植物档案：名称「」，品种「」，摆放位置「」，养护习惯「」。');
  closeDrawer();
};
contextChip.onclick = () => {
  if (isMobile()) openDrawer();
  else {
    const target = plantsEl.querySelector('.plant-row.selected .plant-main') || plantsEl.querySelector('.plant-main');
    target?.focus();
  }
};
menuBtn.onclick = () => {
  if (document.body.classList.contains('drawer-open')) closeDrawer();
  else openDrawer();
};
backdrop.onclick = closeDrawer;
document.addEventListener('keydown', e => {
  if (e.key === 'Escape' && document.body.classList.contains('drawer-open') && !keybox.open) closeDrawer();
});
const desktopQuery = window.matchMedia('(max-width: 900px)');
if (desktopQuery.addEventListener) desktopQuery.addEventListener('change', e => { if (!e.matches) closeDrawer(); });
function resetConnection() {
  if (socket) socket.close();
  threads.clear();
  selectedPlantId = null;
  clearThreadView();
  ready = false;
  busy = false;
  saving = false;
  connected = false;
  input.value = '';
  removePhoto();
  drafts.clear();
  invalidateHistory();
  activeConversationId = null;
  conversations = [];
  closeDrawer();
  updateContextChip();
  renderPlants();
  resetHint();
  autoGrow();
  renderHistory();
  update();
  connect();
}
resetBtn.onclick = () => newConversation();
if (historyNewBtn) historyNewBtn.onclick = () => newConversation();

/* ---------- boot ---------- */
removePhoto();
renderVision();
renderPlants();
renderDue();
updateContextChip();
resetHint();
autoGrow();
renderHistory();
update();
connect();
