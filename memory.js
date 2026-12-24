import { Database } from 'bun:sqlite';
import { mkdirSync, readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';

// Keep legacy tomato codes readable, and accept both V2 multi-crop and V3 field canonical codes.
const LEGACY_ZH = {
  bacterial_spot: '细菌性斑点病', early_blight: '早疫病', late_blight: '晚疫病', leaf_mold: '叶霉病',
  septoria: '斑枯病', mites: '二斑叶螨', target_spot: '靶斑病', yellow_curl: '黄化曲叶病毒病',
  mosaic: '花叶病毒病', healthy: '健康'
};
const LEGACY_LABELS = Object.keys(LEGACY_ZH);
function classEntries(filename) {
  try {
    const data = JSON.parse(readFileSync(join(import.meta.dir, 'data', filename), 'utf8'));
    return (data.classes || [])
      .filter(item => item && typeof item.code === 'string' && item.code)
      .map(item => [item.code, typeof item.zh === 'string' && item.zh ? item.zh : item.code]);
  } catch { return []; }
}
const fullEntries = classEntries('full_classes.json');
const fieldEntries = classEntries('field_classes.json');
export const LABEL_ZH = Object.fromEntries([...Object.entries(LEGACY_ZH), ...fullEntries, ...fieldEntries]);
const LABELS = [...new Set([...LEGACY_LABELS, ...fullEntries.map(([code]) => code), ...fieldEntries.map(([code]) => code)])];
const LABEL_SET = new Set(LABELS);
const RECORD_KINDS = ['watering', 'fertilizing', 'pruning', 'repotting', 'observation', 'other'];
const RECORD_KIND_SET = new Set(RECORD_KINDS);
const PLAN_STATUSES = ['pending', 'done'];
const CONFIDENCE_NOTE = '置信度只表示模型对该分类的确定程度，不代表病害严重程度，不能据此判断病情轻重或好转。';
const SHANGHAI_DATE = new Intl.DateTimeFormat('sv-SE', { timeZone: 'Asia/Shanghai' });
const ACTIONS = {
  plant_profile: ['create', 'list', 'get', 'update', 'delete'],
  care_record: ['add', 'list', 'get'],
  compare_visits: ['list', 'get'],
  care_plan: ['create', 'list', 'get', 'complete', 'delete']
};
const TOOL_NAMES = new Set(Object.keys(ACTIONS));

const shanghaiToday = () => SHANGHAI_DATE.format(new Date());
const round4 = n => Math.round(n * 10000) / 10000;

function idOf(value, field = 'plantId') {
  if (!Number.isInteger(value) || value < 1) throw new Error(`${field} 必须是正整数`);
  return value;
}

function intIn(value, field, min, max) {
  if (!Number.isInteger(value) || value < min || value > max) throw new Error(`${field} 需为 ${min} 到 ${max} 的整数`);
  return value;
}

function text(value, field, { required = false, max = 200 } = {}) {
  if (value === undefined || value === null) {
    if (required) throw new Error(`${field} 不能为空`);
    return '';
  }
  if (typeof value !== 'string') throw new Error(`${field} 必须是文本`);
  const s = value.trim();
  if (required && !s) throw new Error(`${field} 不能为空`);
  if (s.length > max) throw new Error(`${field} 不能超过 ${max} 个字符`);
  if (/[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]/.test(s)) throw new Error(`${field} 包含无效字符`);
  return s;
}

// Photos and heatmaps are stored as URL strings only, never as inline blobs.
function imageUrl(value, field) {
  if (value === undefined || value === null) return '';
  if (typeof value !== 'string') throw new Error(`${field} 必须是 URL 字符串`);
  const s = value.trim();
  if (!s) return '';
  if (s.length > 2_000_000) throw new Error(`${field} 过长`);
  if (/[\u0000-\u0020\u007f]/.test(s)) throw new Error(`${field} 不是有效的 URL`);
  const scheme = /^([a-z][a-z0-9+.-]*):/i.exec(s)?.[1]?.toLowerCase();
  if (scheme && !['http', 'https', 'data'].includes(scheme)) throw new Error(`${field} 需为图片 URL`);
  if (scheme === 'data' && !/^data:image\//i.test(s)) throw new Error(`${field} 需为图片 URL`);
  return s;
}

function parseDate(value, field) {
  if (typeof value !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(value)) throw new Error(`${field} 需为 YYYY-MM-DD 格式的日期`);
  const [y, m, d] = value.split('-').map(Number);
  if (y < 1900 || y > 2200) throw new Error(`${field} 超出有效范围`);
  const dt = new Date(Date.UTC(y, m - 1, d));
  if (dt.getUTCFullYear() !== y || dt.getUTCMonth() !== m - 1 || dt.getUTCDate() !== d) throw new Error(`${field} 不是有效日期`);
  return value;
}

function addDays(date, days) {
  const [y, m, d] = date.split('-').map(Number);
  return new Date(Date.UTC(y, m - 1, d + days)).toISOString().slice(0, 10);
}

function daysBetween(from, to) {
  const [y1, m1, d1] = from.split('-').map(Number);
  const [y2, m2, d2] = to.split('-').map(Number);
  return Math.round((Date.UTC(y2, m2 - 1, d2) - Date.UTC(y1, m1 - 1, d1)) / 86400000);
}

function normalizeTop3(value, fallbackLabel, fallbackConfidence) {
  const fallback = () => [{ label: fallbackLabel, confidence: fallbackConfidence }];
  if (value === undefined || value === null) return fallback();
  if (!Array.isArray(value) || value.length > 3) throw new Error('top3 需为最多 3 项的数组');
  if (!value.length) return fallback();
  return value.map(item => {
    if (Array.isArray(item) && item.length === 2) item = { label: item[0], confidence: item[1] };
    if (typeof item === 'string') {
      if (!LABEL_SET.has(item)) throw new Error('top3 包含不支持的标签');
      return { label: item, confidence: null };
    }
    if (!item || typeof item !== 'object') throw new Error('top3 每项需包含 label 和 confidence');
    if (typeof item.label !== 'string' || !LABEL_SET.has(item.label)) throw new Error('top3 包含不支持的标签');
    let confidence = item.confidence ?? item.score ?? item.prob ?? item.probability ?? null;
    if (confidence !== null && (typeof confidence !== 'number' || !Number.isFinite(confidence) || confidence < 0 || confidence > 1)) {
      throw new Error('top3 的 confidence 需为 0 到 1 之间的数字');
    }
    return { label: item.label, confidence };
  });
}

function normalizeDiagnosis(diagnosis) {
  if (!diagnosis || typeof diagnosis !== 'object' || Array.isArray(diagnosis)) throw new Error('诊断结果格式不正确');
  const { label, confidence } = diagnosis;
  if (typeof label !== 'string' || !LABEL_SET.has(label)) throw new Error(`label 不支持，可选：${LABELS.join('、')}`);
  if (typeof confidence !== 'number' || !Number.isFinite(confidence) || confidence < 0 || confidence > 1) throw new Error('confidence 需为 0 到 1 之间的数字');
  const uncertain = diagnosis.uncertain === undefined ? false : diagnosis.uncertain;
  if (typeof uncertain !== 'boolean') throw new Error('uncertain 需为布尔值');
  const photo = imageUrl(diagnosis.photo, 'photo');
  const heatmap = imageUrl(diagnosis.heatmap, 'heatmap');
  const top3 = normalizeTop3(diagnosis.top3, label, confidence);
  return { label, confidence, uncertain, photo, heatmap, top3 };
}

const plantFromRow = r => ({
  id: r.id, name: r.name, species: r.species, location: r.location, notes: r.notes,
  createdAt: r.created_at, updatedAt: r.updated_at
});
const compactPlant = r => ({ id: r.id, name: r.name, species: r.species, location: r.location, notes: r.notes });
const recordFromRow = r => ({
  id: r.id, plantId: r.plant_id, plantName: r.plant_name, kind: r.kind, note: r.note,
  date: r.date, createdAt: r.created_at
});
const visitFromRow = r => ({
  id: r.id, plantId: r.plant_id, date: r.date, label: r.label, confidence: r.confidence,
  uncertain: !!r.uncertain, photo: r.photo, heatmap: r.heatmap, top3: JSON.parse(r.top3), createdAt: r.created_at
});
const planFromRow = (r, today = shanghaiToday()) => ({
  id: r.id, plantId: r.plant_id, plantName: r.plant_name, title: r.title, dueDate: r.due_date,
  note: r.note, status: r.status, createdAt: r.created_at, completedAt: r.completed_at,
  due: r.status === 'pending' && r.due_date <= today
});

const HISTORY_EVENT_TYPES = new Set(['plan', 'text', 'calling', 'tool', 'confirm']);
const HISTORY_STATUSES = new Set(['completed', 'aborted', 'failed']);
const HISTORY_IMAGE_FIELDS = new Set(['heatmap', 'image', 'photo']);
const HISTORY_IMAGE_URL = /^\/images\/([\w-]+\.jpe?g)$/i;
const HISTORY_TITLE_MAX = 30;
const DATA_URL = /data:image\/[^;]+;base64,[\w+/=]+/gi;

const scrubDataUrls = value => typeof value === 'string' && /data:image\//i.test(value)
  ? value.replace(DATA_URL, '[图片]')
  : value;

// Deep copy through JSON so only plain data is stored; reasoning fields and inline image data never persist.
function cleanJson(value) {
  if (value === undefined) return undefined;
  const json = JSON.stringify(value, (key, item) => {
    if (key === 'reasoning' || key === 'reasoning_content') return undefined;
    return typeof item === 'string' ? scrubDataUrls(item) : item;
  });
  return json === undefined ? undefined : JSON.parse(json);
}

function historyImageName(url) {
  const match = typeof url === 'string' ? HISTORY_IMAGE_URL.exec(url) : null;
  return match ? match[1] : null;
}

// Only structured image fields count; arbitrary paths inside prose or tool arguments are ignored.
function collectHistoryImages(value, out, field = null) {
  if (typeof value === 'string') {
    if (field && HISTORY_IMAGE_FIELDS.has(field)) {
      const name = historyImageName(value);
      if (name) out.add(name);
    }
    return;
  }
  if (Array.isArray(value)) {
    for (const item of value) collectHistoryImages(item, out, field);
    return;
  }
  if (value && typeof value === 'object') {
    for (const [key, item] of Object.entries(value)) collectHistoryImages(item, out, key);
  }
}

function collectToolResultImages(result, out) {
  let value = result;
  if (typeof value === 'string') {
    const raw = value.trim();
    if (!raw || (raw[0] !== '{' && raw[0] !== '[')) return;
    try { value = JSON.parse(raw); } catch { return; }
  }
  collectHistoryImages(value, out, null);
}

function historyTurnImages(turn) {
  const out = new Set();
  const photo = historyImageName(turn.photo);
  if (photo) out.add(photo);
  for (const event of turn.events) {
    if (event.type === 'tool') collectToolResultImages(event.result, out);
  }
  return out;
}

function historyTitle(text) {
  const clean = String(text ?? '').replace(/[\u0000-\u001f\u007f]/g, ' ').replace(/\s+/g, ' ').trim();
  if (!clean) return '新对话';
  const chars = [...clean];
  return chars.length > HISTORY_TITLE_MAX ? chars.slice(0, HISTORY_TITLE_MAX - 1).join('') + '…' : clean;
}

function historyTurn(value) {
  const turn = value && typeof value === 'object' && !Array.isArray(value) ? value : {};
  const events = [];
  if (Array.isArray(turn.events)) {
    for (const raw of turn.events) {
      if (!raw || typeof raw !== 'object' || Array.isArray(raw) || !HISTORY_EVENT_TYPES.has(raw.type)) continue;
      const event = cleanJson(raw);
      if (!event || typeof event !== 'object') continue;
      if (event.type === 'confirm') event.allow = raw.allow === true;
      events.push(event);
    }
  }
  const rawPhoto = typeof turn.photo === 'string' ? turn.photo.trim() : '';
  const photo = historyImageName(rawPhoto);
  const crop = typeof turn.crop === 'string' ? turn.crop.trim().slice(0, 30) : '';
  const elapsed = typeof turn.elapsed === 'number' && Number.isFinite(turn.elapsed) && turn.elapsed >= 0 ? turn.elapsed : 0;
  const status = HISTORY_STATUSES.has(turn.status) ? turn.status : 'completed';
  return {
    text: scrubDataUrls(typeof turn.text === 'string' ? turn.text : ''),
    photo: photo ? `/images/${photo}` : null,
    crop,
    events,
    elapsed,
    status
  };
}

function historyMemory(value) {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return { turns: [], summary: '' };
  const clean = cleanJson(value) || {};
  return {
    turns: Array.isArray(clean.turns) ? clean.turns : [],
    summary: typeof clean.summary === 'string' ? clean.summary : ''
  };
}

function historyScope(provider, plantId) {
  if (typeof provider !== 'string' || !provider.trim()) throw new Error('provider 无效');
  const clean = provider.trim();
  if (clean.length > 100) throw new Error('provider 过长');
  if (plantId === null || plantId === undefined) return { provider: clean, plantId: null };
  return { provider: clean, plantId: idOf(plantId) };
}

function historyConversationId(value) {
  if (value === null || value === undefined) return null;
  if (typeof value !== 'string') throw new Error('conversationId 无效');
  const id = value.trim();
  if (!id || id.length > 100 || /[\u0000-\u001f\u007f]/.test(id)) throw new Error('conversationId 无效');
  return id;
}

export function openMemory(filename = ':memory:') {
  if (typeof filename !== 'string' || !filename) throw new Error('记忆数据库文件名无效');
  const memory = filename === ':memory:';
  if (!memory) mkdirSync(dirname(filename), { recursive: true });
  const db = new Database(filename);
  db.exec('PRAGMA foreign_keys = ON');
  if (!memory) {
    db.exec('PRAGMA journal_mode = WAL');
    db.exec('PRAGMA busy_timeout = 5000');
  }
  db.exec(`
    CREATE TABLE IF NOT EXISTS plants (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      name TEXT NOT NULL COLLATE NOCASE UNIQUE,
      species TEXT NOT NULL DEFAULT '',
      location TEXT NOT NULL DEFAULT '',
      notes TEXT NOT NULL DEFAULT '',
      created_at TEXT NOT NULL,
      updated_at TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS records (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      plant_id INTEGER NOT NULL REFERENCES plants(id) ON DELETE CASCADE,
      kind TEXT NOT NULL,
      note TEXT NOT NULL,
      date TEXT NOT NULL,
      created_at TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_records_plant_date ON records(plant_id, date DESC, id DESC);
    CREATE TABLE IF NOT EXISTS visits (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      plant_id INTEGER NOT NULL REFERENCES plants(id) ON DELETE CASCADE,
      date TEXT NOT NULL,
      label TEXT NOT NULL,
      confidence REAL NOT NULL,
      uncertain INTEGER NOT NULL DEFAULT 0,
      photo TEXT NOT NULL DEFAULT '',
      heatmap TEXT NOT NULL DEFAULT '',
      top3 TEXT NOT NULL,
      created_at TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_visits_plant_date ON visits(plant_id, date DESC, id DESC);
    CREATE TABLE IF NOT EXISTS plans (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      plant_id INTEGER NOT NULL REFERENCES plants(id) ON DELETE CASCADE,
      title TEXT NOT NULL,
      due_date TEXT NOT NULL,
      note TEXT NOT NULL DEFAULT '',
      status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'done')),
      created_at TEXT NOT NULL,
      completed_at TEXT
    );
    CREATE INDEX IF NOT EXISTS idx_plans_plant_due ON plans(plant_id, status, due_date);
    CREATE INDEX IF NOT EXISTS idx_plans_due ON plans(status, due_date);
    CREATE TABLE IF NOT EXISTS conversations (
      id TEXT PRIMARY KEY,
      provider TEXT NOT NULL,
      plant_id INTEGER REFERENCES plants(id) ON DELETE CASCADE,
      title TEXT NOT NULL,
      created_at TEXT NOT NULL,
      updated_at TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_conversations_scope ON conversations(provider, plant_id, updated_at DESC);
    CREATE TABLE IF NOT EXISTS conversation_turns (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
      data TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_conversation_turns ON conversation_turns(conversation_id, id);
    CREATE TABLE IF NOT EXISTS conversation_memory (
      conversation_id TEXT PRIMARY KEY REFERENCES conversations(id) ON DELETE CASCADE,
      data TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS conversation_images (
      conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
      name TEXT NOT NULL,
      PRIMARY KEY (conversation_id, name)
    );
    CREATE INDEX IF NOT EXISTS idx_conversation_images_name ON conversation_images(name);
  `);

  const recordSelect = 'SELECT r.*, p.name AS plant_name FROM records r JOIN plants p ON p.id = r.plant_id';
  const planSelect = 'SELECT p.*, pl.name AS plant_name FROM plans p JOIN plants pl ON pl.id = p.plant_id';
  const q = {
    plants: db.query('SELECT * FROM plants ORDER BY id ASC'),
    plantById: db.query('SELECT * FROM plants WHERE id = ?'),
    plantByName: db.query('SELECT * FROM plants WHERE name = ? COLLATE NOCASE'),
    plantNameOther: db.query('SELECT * FROM plants WHERE name = ? COLLATE NOCASE AND id != ?'),
    insertPlant: db.query('INSERT INTO plants (name, species, location, notes, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)'),
    updatePlant: db.query('UPDATE plants SET name = ?, species = ?, location = ?, notes = ?, updated_at = ? WHERE id = ?'),
    deletePlant: db.query('DELETE FROM plants WHERE id = ?'),

    recordById: db.query(`${recordSelect} WHERE r.id = ?`),
    recordDup: db.query(`${recordSelect} WHERE r.plant_id = ? AND r.kind = ? AND r.note = ? AND r.date = ? LIMIT 1`),
    recordsByPlant: db.query(`${recordSelect} WHERE r.plant_id = ? AND (? IS NULL OR r.kind = ?) ORDER BY r.date DESC, r.id DESC LIMIT ?`),
    recentRecords: db.query(`${recordSelect} WHERE r.plant_id = ? ORDER BY r.date DESC, r.id DESC LIMIT ?`),
    allRecords: db.query(`${recordSelect} WHERE r.plant_id = ? ORDER BY r.date DESC, r.id DESC`),
    insertRecord: db.query('INSERT INTO records (plant_id, kind, note, date, created_at) VALUES (?, ?, ?, ?, ?)'),

    visitById: db.query('SELECT * FROM visits WHERE id = ?'),
    visitCount: db.query('SELECT COUNT(*) AS n FROM visits WHERE plant_id = ?'),
    visitsByPlant: db.query('SELECT * FROM visits WHERE plant_id = ? ORDER BY date DESC, id DESC LIMIT ?'),
    allVisitsByPlant: db.query('SELECT * FROM visits WHERE plant_id = ? ORDER BY date DESC, id DESC'),
    insertVisit: db.query('INSERT INTO visits (plant_id, date, label, confidence, uncertain, photo, heatmap, top3, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)'),

    planById: db.query(`${planSelect} WHERE p.id = ?`),
    pendingPlanDup: db.query(`${planSelect} WHERE p.plant_id = ? AND p.title = ? AND p.due_date = ? AND p.status = 'pending' LIMIT 1`),
    plansByPlant: db.query(`${planSelect} WHERE p.plant_id = ? AND (? IS NULL OR p.status = ?) ORDER BY CASE p.status WHEN 'pending' THEN 0 ELSE 1 END, p.due_date ASC, p.id DESC LIMIT ?`),
    pendingPlans: db.query(`${planSelect} WHERE p.plant_id = ? AND p.status = 'pending' ORDER BY p.due_date ASC, p.id ASC`),
    allPlans: db.query(`${planSelect} WHERE p.plant_id = ? ORDER BY CASE p.status WHEN 'pending' THEN 0 ELSE 1 END, p.due_date ASC, p.id DESC`),
    duePlans: db.query(`${planSelect} WHERE p.status = 'pending' AND p.due_date <= ? ORDER BY p.due_date ASC, p.id ASC`),
    insertPlan: db.query('INSERT INTO plans (plant_id, title, due_date, note, status, created_at, completed_at) VALUES (?, ?, ?, ?, ?, ?, ?)'),
    completePlan: db.query("UPDATE plans SET status = 'done', completed_at = ? WHERE id = ?"),
    deletePlan: db.query('DELETE FROM plans WHERE id = ?'),

    conversationById: db.query('SELECT * FROM conversations WHERE id = ?'),
    conversationsByScope: db.query('SELECT id, title, updated_at FROM conversations WHERE provider = ? AND plant_id IS ? ORDER BY updated_at DESC, rowid DESC'),
    latestConversationUpdate: db.query('SELECT updated_at FROM conversations WHERE provider = ? AND plant_id IS ? ORDER BY updated_at DESC LIMIT 1'),
    insertConversation: db.query('INSERT INTO conversations (id, provider, plant_id, title, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)'),
    touchConversation: db.query('UPDATE conversations SET updated_at = ? WHERE id = ?'),
    deleteConversation: db.query('DELETE FROM conversations WHERE id = ? AND provider = ? AND plant_id IS ?'),
    conversationTurns: db.query('SELECT data FROM conversation_turns WHERE conversation_id = ? ORDER BY id ASC'),
    insertConversationTurn: db.query('INSERT INTO conversation_turns (conversation_id, data) VALUES (?, ?)'),
    conversationMemory: db.query('SELECT data FROM conversation_memory WHERE conversation_id = ?'),
    upsertConversationMemory: db.query('INSERT INTO conversation_memory (conversation_id, data) VALUES (?, ?) ON CONFLICT(conversation_id) DO UPDATE SET data = excluded.data'),
    insertConversationImage: db.query('INSERT OR IGNORE INTO conversation_images (conversation_id, name) VALUES (?, ?)'),
    conversationImageNames: db.query('SELECT DISTINCT name FROM conversation_images')
  };

  function requirePlant(value) {
    const id = idOf(value);
    const row = q.plantById.get(id);
    if (!row) throw new Error(`植物档案不存在（id=${id}）`);
    return row;
  }

  function requirePlanRow(planId, plantId) {
    const id = idOf(planId, 'planId');
    const plant = requirePlant(plantId);
    const row = q.planById.get(id);
    if (!row || row.plant_id !== plant.id) throw new Error('复查计划不存在或不属于当前植物');
    return row;
  }

  function plantProfile(args) {
    const { action } = args;
    if (action === 'list') {
      const plants = q.plants.all().map(plantFromRow);
      return { count: plants.length, plants };
    }
    if (action === 'create') {
      const name = text(args.name, 'name', { required: true, max: 30 });
      const species = text(args.species, 'species', { max: 30 });
      const location = text(args.location, 'location', { max: 50 });
      const notes = text(args.notes, 'notes', { max: 500 });
      const existing = q.plantByName.get(name);
      if (existing) throw new Error(`已存在同名植物「${existing.name}」（id=${existing.id}），请直接查看或编辑`);
      const now = new Date().toISOString();
      const info = q.insertPlant.run(name, species, location, notes, now, now);
      return { plant: plantFromRow(q.plantById.get(Number(info.lastInsertRowid))) };
    }
    const plant = requirePlant(args.plantId);
    if (action === 'get') return { plant: plantFromRow(plant) };
    if (action === 'update') {
      const next = { name: plant.name, species: plant.species, location: plant.location, notes: plant.notes };
      let changed = false;
      if (args.name !== undefined && args.name !== null) {
        next.name = text(args.name, 'name', { required: true, max: 30 });
        const duplicate = q.plantNameOther.get(next.name, plant.id);
        if (duplicate) throw new Error(`已存在同名植物「${duplicate.name}」（id=${duplicate.id}）`);
        changed = changed || next.name !== plant.name;
      }
      for (const [field, max] of [['species', 30], ['location', 50], ['notes', 500]]) {
        if (args[field] !== undefined && args[field] !== null) {
          next[field] = text(args[field], field, { max });
          changed = changed || next[field] !== plant[field];
        }
      }
      if (!changed) return { plant: plantFromRow(plant) };
      q.updatePlant.run(next.name, next.species, next.location, next.notes, new Date().toISOString(), plant.id);
      return { plant: plantFromRow(q.plantById.get(plant.id)) };
    }
    q.deletePlant.run(plant.id);
    return { deleted: true, id: plant.id, name: plant.name };
  }

  function careRecord(args) {
    const { action } = args;
    const plant = requirePlant(args.plantId);
    if (action === 'add') {
      const kind = args.kind === undefined || args.kind === null ? 'observation' : args.kind;
      if (typeof kind !== 'string' || !RECORD_KIND_SET.has(kind)) throw new Error(`kind 不支持，可选：${RECORD_KINDS.join('、')}`);
      const note = text(args.note, 'note', { required: true, max: 500 });
      const today = shanghaiToday();
      let date = today;
      if (args.date !== undefined && args.date !== null) {
        date = parseDate(args.date, 'date');
        if (date > today) throw new Error('记录日期不能晚于今天（上海时间）');
      }
      const duplicate = q.recordDup.get(plant.id, kind, note, date);
      if (duplicate) return { record: recordFromRow(duplicate), duplicate: true };
      const info = q.insertRecord.run(plant.id, kind, note, date, new Date().toISOString());
      return { record: recordFromRow(q.recordById.get(Number(info.lastInsertRowid))), duplicate: false };
    }
    if (action === 'list') {
      let kind = null;
      if (args.kind !== undefined && args.kind !== null) {
        if (typeof args.kind !== 'string' || !RECORD_KIND_SET.has(args.kind)) throw new Error(`kind 不支持，可选：${RECORD_KINDS.join('、')}`);
        kind = args.kind;
      }
      const limit = args.limit === undefined || args.limit === null ? 20 : intIn(args.limit, 'limit', 1, 100);
      const records = q.recordsByPlant.all(plant.id, kind, kind, limit).map(recordFromRow);
      return { plantId: plant.id, count: records.length, records };
    }
    const recordId = idOf(args.recordId, 'recordId');
    const row = q.recordById.get(recordId);
    if (!row || row.plant_id !== plant.id) throw new Error('养护记录不存在或不属于当前植物');
    return { record: recordFromRow(row) };
  }

  function compareVisits(args) {
    const plant = requirePlant(args.plantId);
    if (args.action === 'list') {
      const limit = args.limit === undefined || args.limit === null ? 20 : intIn(args.limit, 'limit', 1, 50);
      const visits = q.visitsByPlant.all(plant.id, limit).map(visitFromRow);
      return { plantId: plant.id, plantName: plant.name, total: q.visitCount.get(plant.id).n, count: visits.length, visits };
    }
    const visits = q.allVisitsByPlant.all(plant.id).map(visitFromRow);
    let currentIndex = 0;
    if (args.visitId !== undefined && args.visitId !== null) {
      const visitId = idOf(args.visitId, 'visitId');
      currentIndex = visits.findIndex(v => v.id === visitId);
      if (currentIndex < 0) throw new Error('诊断记录不存在或不属于当前植物');
    }
    let previousIndex = -1;
    if (args.previousId !== undefined && args.previousId !== null) {
      const previousId = idOf(args.previousId, 'previousId');
      previousIndex = visits.findIndex(v => v.id === previousId);
      if (previousIndex < 0) throw new Error('用于对比的诊断记录不存在或不属于当前植物');
      if (previousIndex === currentIndex) throw new Error('对比的两条诊断记录不能相同');
    } else if (currentIndex + 1 < visits.length) {
      previousIndex = currentIndex + 1;
    }
    const current = visits[currentIndex] ?? null;
    const previous = previousIndex >= 0 ? visits[previousIndex] : null;
    return {
      plantId: plant.id,
      plantName: plant.name,
      current,
      previous,
      changed: previous ? current.label !== previous.label : null,
      labelChange: previous ? { from: previous.label, to: current.label } : null,
      confidenceDelta: previous ? round4(current.confidence - previous.confidence) : null,
      daysBetween: previous ? daysBetween(previous.date, current.date) : null,
      disclaimer: CONFIDENCE_NOTE
    };
  }

  function carePlan(args) {
    const { action } = args;
    if (action === 'create') {
      const plant = requirePlant(args.plantId);
      const title = text(args.title, 'title', { required: true, max: 60 });
      const note = text(args.note, 'note', { max: 300 });
      const hasDueDate = args.dueDate !== undefined && args.dueDate !== null;
      const hasDays = args.days !== undefined && args.days !== null;
      if (hasDueDate && hasDays) throw new Error('dueDate 和 days 只能提供一个');
      if (!hasDueDate && !hasDays) throw new Error('请提供 dueDate 或 days');
      const today = shanghaiToday();
      let dueDate;
      if (hasDueDate) {
        dueDate = parseDate(args.dueDate, 'dueDate');
        if (dueDate < today) throw new Error('复查日期不能早于今天（上海时间）');
      } else {
        dueDate = addDays(today, intIn(args.days, 'days', 0, 365));
      }
      const duplicate = q.pendingPlanDup.get(plant.id, title, dueDate);
      if (duplicate) return { plan: planFromRow(duplicate, today), duplicate: true };
      const info = q.insertPlan.run(plant.id, title, dueDate, note, 'pending', new Date().toISOString(), null);
      return { plan: planFromRow(q.planById.get(Number(info.lastInsertRowid)), today), duplicate: false };
    }
    if (action === 'list') {
      const plant = requirePlant(args.plantId);
      const today = shanghaiToday();
      let status = null;
      if (args.status !== undefined && args.status !== null) {
        if (typeof args.status !== 'string' || !PLAN_STATUSES.includes(args.status)) throw new Error('status 只能是 pending 或 done');
        status = args.status;
      }
      const limit = args.limit === undefined || args.limit === null ? 50 : intIn(args.limit, 'limit', 1, 100);
      const plans = q.plansByPlant.all(plant.id, status, status, limit).map(row => planFromRow(row, today));
      return { plantId: plant.id, count: plans.length, plans };
    }
    const row = requirePlanRow(args.planId, args.plantId);
    const today = shanghaiToday();
    if (action === 'get') return { plan: planFromRow(row, today) };
    if (action === 'complete') {
      if (row.status === 'done') return { plan: planFromRow(row, today) };
      q.completePlan.run(new Date().toISOString(), row.id);
      return { plan: planFromRow(q.planById.get(row.id), today) };
    }
    q.deletePlan.run(row.id);
    return { deleted: true, id: row.id, title: row.title };
  }

  function run(name, args) {
    if (typeof name !== 'string' || !TOOL_NAMES.has(name)) throw new Error('未知工具');
    if (!args || typeof args !== 'object' || Array.isArray(args)) throw new Error('工具参数不正确');
    const schema = memoryTools.find(tool => tool.name === name).parameters;
    for (const key of Object.keys(args)) {
      if (!Object.hasOwn(schema.properties, key)) throw new Error(`不支持的参数：${key}`);
    }
    if (typeof args.action !== 'string' || !ACTIONS[name].includes(args.action)) {
      throw new Error(`${name} 的 action 不支持，可选：${ACTIONS[name].join('、')}`);
    }
    if (name === 'plant_profile') return plantProfile(args);
    if (name === 'care_record') return careRecord(args);
    if (name === 'compare_visits') return compareVisits(args);
    return carePlan(args);
  }

  // Only the given plant's compact long-term memory is exposed; task plans stay in their own table.
  function context(plantId) {
    const plant = requirePlant(plantId);
    const today = shanghaiToday();
    return {
      plant: compactPlant(plant),
      records: q.recentRecords.all(plant.id, 5).map(recordFromRow),
      visits: q.visitsByPlant.all(plant.id, 5).map(visitFromRow),
      plans: q.pendingPlans.all(plant.id).map(row => planFromRow(row, today))
    };
  }

  function list() {
    return q.plants.all().map(compactPlant);
  }

  function report(plantId) {
    const plant = requirePlant(plantId);
    const today = shanghaiToday();
    return {
      plant: plantFromRow(plant),
      records: q.allRecords.all(plant.id).map(recordFromRow),
      visits: q.allVisitsByPlant.all(plant.id).map(visitFromRow),
      plans: q.allPlans.all(plant.id).map(row => planFromRow(row, today))
    };
  }

  function due() {
    const today = shanghaiToday();
    return q.duePlans.all(today).map(row => planFromRow(row, today));
  }

  function record(plantId, diagnosis) {
    const plant = requirePlant(plantId);
    const data = normalizeDiagnosis(diagnosis);
    const info = q.insertVisit.run(
      plant.id, shanghaiToday(), data.label, data.confidence, data.uncertain ? 1 : 0,
      data.photo, data.heatmap, JSON.stringify(data.top3), new Date().toISOString()
    );
    return visitFromRow(q.visitById.get(Number(info.lastInsertRowid)));
  }

  function parseConversationMemory(data) {
    const parsed = data ? JSON.parse(data) : {};
    return {
      turns: Array.isArray(parsed.turns) ? parsed.turns : [],
      summary: typeof parsed.summary === 'string' ? parsed.summary : ''
    };
  }

  function nextConversationTime(scope) {
    const row = q.latestConversationUpdate.get(scope.provider, scope.plantId);
    const previous = row ? Date.parse(row.updated_at) : NaN;
    return new Date(Math.max(Date.now(), Number.isFinite(previous) ? previous + 1 : 0)).toISOString();
  }

  function findConversation(scope, id) {
    if (typeof id !== 'string' || !id) return null;
    const row = q.conversationById.get(id);
    if (!row || row.provider !== scope.provider || row.plant_id !== scope.plantId) return null;
    return row;
  }

  function historyList(provider, plantId) {
    const scope = historyScope(provider, plantId);
    return q.conversationsByScope.all(scope.provider, scope.plantId)
      .map(row => ({ id: row.id, title: row.title, updatedAt: row.updated_at }));
  }

  function historyGet(provider, plantId, id) {
    const scope = historyScope(provider, plantId);
    const row = findConversation(scope, id);
    if (!row) return null;
    const turns = q.conversationTurns.all(row.id).map(item => JSON.parse(item.data));
    const memory = q.conversationMemory.get(row.id);
    return { turns, memory: parseConversationMemory(memory?.data) };
  }

  function historyGetMemory(provider, plantId, id) {
    const scope = historyScope(provider, plantId);
    const row = findConversation(scope, id);
    if (!row) return null;
    return parseConversationMemory(q.conversationMemory.get(row.id)?.data);
  }

  function historyAppend(provider, plantId, idOrNull, turn, memory) {
    const scope = historyScope(provider, plantId);
    if (scope.plantId !== null && !q.plantById.get(scope.plantId)) throw new Error(`植物档案不存在（id=${scope.plantId}）`);
    const data = historyTurn(turn);
    const mem = historyMemory(memory);
    let id = historyConversationId(idOrNull);
    if (id && !findConversation(scope, id)) throw new Error('会话不存在或不属于当前范围');
    const images = historyTurnImages(data);
    const write = db.transaction(() => {
      const updatedAt = nextConversationTime(scope);
      if (id) {
        q.touchConversation.run(updatedAt, id);
      } else {
        id = crypto.randomUUID();
        q.insertConversation.run(id, scope.provider, scope.plantId, historyTitle(data.text), new Date().toISOString(), updatedAt);
      }
      q.insertConversationTurn.run(id, JSON.stringify(data));
      q.upsertConversationMemory.run(id, JSON.stringify(mem));
      for (const name of images) q.insertConversationImage.run(id, name);
    });
    write();
    return id;
  }

  function historyRemove(provider, plantId, id) {
    const scope = historyScope(provider, plantId);
    if (typeof id !== 'string' || !id) return false;
    return q.deleteConversation.run(id, scope.provider, scope.plantId).changes > 0;
  }

  function historyImageNames() {
    return new Set(q.conversationImageNames.all().map(row => row.name));
  }

  return {
    run, context, list, report, due, record,
    history: {
      list: historyList,
      get: historyGet,
      getMemory: historyGetMemory,
      append: historyAppend,
      remove: historyRemove,
      imageNames: historyImageNames
    },
    close() { db.close(); }
  };
}

export const memoryTools = [
  {
    name: 'plant_profile',
    label: '植物档案',
    description: '管理植物的长期档案，数据跨对话保存在本地。action=create 新建档案（name 必填，同名植物不可重复创建）；list 列出全部植物；get 查看单个档案（plantId 必填）；update 编辑名称、品种、位置或备注（plantId 必填，可传 name、species、location、notes 中任意字段）；delete 删除档案及其全部养护记录、诊断历史和复查计划（plantId 必填）。create、update、delete 是写入操作，执行前必须先征得用户确认。',
    parameters: {
      type: 'object',
      properties: {
        action: { type: 'string', enum: ['create', 'list', 'get', 'update', 'delete'], description: '要执行的操作' },
        plantId: { type: 'integer', minimum: 1, description: '植物档案编号；get、update、delete 必填' },
        name: { type: 'string', minLength: 1, maxLength: 30, description: '植物名称；create 必填' },
        species: { type: 'string', maxLength: 30, description: '品种，例如番茄、绿萝、多肉、龟背竹' },
        location: { type: 'string', maxLength: 50, description: '摆放位置，例如南阳台' },
        notes: { type: 'string', maxLength: 500, description: '长期备注，例如浇水习惯、盆土情况' }
      },
      required: ['action'],
      additionalProperties: false
    }
  },
  {
    name: 'care_record',
    label: '养护与观察记录',
    description: '新增或查询指定植物的养护与观察记录。action=add 新增记录（plantId、note 必填；kind 默认 observation，可选 watering、fertilizing、pruning、repotting、observation、other；date 为上海日期 YYYY-MM-DD，默认今天，不能晚于今天）；list 查询该植物的记录（可按 kind 过滤，默认按日期倒序返回最近 20 条）；get 查看单条记录（plantId、recordId 必填）。add 是写入操作，执行前必须先征得用户确认；同一植物同类型同日期同内容的记录不会重复保存。',
    parameters: {
      type: 'object',
      properties: {
        action: { type: 'string', enum: ['add', 'list', 'get'], description: '要执行的操作' },
        plantId: { type: 'integer', minimum: 1, description: '植物档案编号；由系统按当前选中的档案自动填入，只操作该植物' },
        kind: { type: 'string', enum: RECORD_KINDS, description: '记录类型：浇水、施肥、修剪、换盆、观察、其他；add 默认 observation，list 可选过滤' },
        note: { type: 'string', minLength: 1, maxLength: 500, description: '记录内容；add 必填' },
        date: { type: 'string', pattern: '^\\d{4}-\\d{2}-\\d{2}$', description: '记录日期（上海时间 YYYY-MM-DD），add 可选，默认今天' },
        recordId: { type: 'integer', minimum: 1, description: '记录编号；get 必填' },
        limit: { type: 'integer', minimum: 1, maximum: 100, description: 'list 返回条数，默认 20' }
      },
      required: ['action'],
      additionalProperties: false
    }
  },
  {
    name: 'compare_visits',
    label: '诊断历史对比',
    description: '查看和对比指定植物的病害诊断历史及照片。action=list 按时间倒序列出该植物的诊断记录（plantId 必填，可用 limit 限制条数）；get 对比两次诊断，默认对比最近两次（plantId 必填，可用 visitId 指定较新的一次、previousId 指定较早的一次）。返回的 photo、heatmap 均为字符串 URL。注意：confidence 只是模型对分类的置信度，不是病害严重程度，不能据此判断病情加重或好转；对比只反映分类标签、置信度和日期的变化。',
    parameters: {
      type: 'object',
      properties: {
        action: { type: 'string', enum: ['list', 'get'], description: 'list 查看历史，get 对比两次诊断' },
        plantId: { type: 'integer', minimum: 1, description: '植物档案编号；由系统按当前选中的档案自动填入，只操作该植物' },
        visitId: { type: 'integer', minimum: 1, description: 'get 可选：作为当前项的诊断记录编号，默认最新一条' },
        previousId: { type: 'integer', minimum: 1, description: 'get 可选：作为对比项的诊断记录编号，默认当前项的前一条' },
        limit: { type: 'integer', minimum: 1, maximum: 50, description: 'list 返回条数，默认 20' }
      },
      required: ['action'],
      additionalProperties: false
    }
  },
  {
    name: 'care_plan',
    label: '复查计划',
    description: '管理指定植物的复查计划（待办任务），日期按上海时间计算。action=create 创建计划（plantId、title 必填，dueDate 或 days 二选一：dueDate 为 YYYY-MM-DD 且不能早于今天，days 为今天起 0 到 365 天后）；list 查询该植物的计划（可按 status 过滤，默认全部，未完成在前并按到期日排序）；get 查看单个计划（plantId、planId 必填）；complete 标记计划完成（plantId、planId 必填）；delete 删除计划（plantId、planId 必填）。create、complete、delete 是写入操作，执行前必须先征得用户确认；同一植物同名同到期日的未完成计划不会重复创建。',
    parameters: {
      type: 'object',
      properties: {
        action: { type: 'string', enum: ['create', 'list', 'get', 'complete', 'delete'], description: '要执行的操作' },
        plantId: { type: 'integer', minimum: 1, description: '植物档案编号；由系统按当前选中的档案自动填入，只操作该植物' },
        planId: { type: 'integer', minimum: 1, description: '复查计划编号；get、complete、delete 必填' },
        title: { type: 'string', minLength: 1, maxLength: 60, description: '计划标题，例如复查叶斑；create 必填' },
        dueDate: { type: 'string', pattern: '^\\d{4}-\\d{2}-\\d{2}$', description: '到期日期（上海时间 YYYY-MM-DD），create 时与 days 二选一' },
        days: { type: 'integer', minimum: 0, maximum: 365, description: '今天起多少天后到期，create 时与 dueDate 二选一' },
        note: { type: 'string', maxLength: 300, description: '计划备注' },
        status: { type: 'string', enum: PLAN_STATUSES, description: 'list 可选：按状态过滤' },
        limit: { type: 'integer', minimum: 1, maximum: 100, description: 'list 返回条数，默认 50' }
      },
      required: ['action'],
      additionalProperties: false
    }
  }
];
