#!/usr/bin/env bun
// GreenWise 自动化评估入口。
// 默认连接独立的 ws://127.0.0.1:7382/chat（Origin http://127.0.0.1:7382），
// 本脚本不会启动或重启被评测服务。

import { createHash } from 'node:crypto';
import { mkdir, readFile, rename, rm, writeFile } from 'node:fs/promises';
import path from 'node:path';
import {
  ITEMS, KNOWN_TOOLS, GROUPS,
  MAIN_ITEM_COUNT, SECURITY_ITEM_COUNT, getItem,
} from './items.js';
import {
  RELEASE18_ITEMS, RELEASE18_GROUPS, RELEASE18_KNOWN_TOOLS,
  RELEASE18_MAIN_ITEM_COUNT, RELEASE18_SECURITY_ITEM_COUNT,
  RELEASE18_MULTISTEP_COUNT, getRelease18Item,
} from './release18-items.js';
import {
  augmentRelease18, buildRelease18Summary, release18Markdown,
} from './release18-eval.js';

const PROJECT_ROOT = path.resolve(import.meta.dir, '..');
const SCHEMA_VERSION = 1;

function itemPool(opts) {
  return opts.release18 ? RELEASE18_ITEMS : ITEMS;
}

function lookupItem(opts, id) {
  return opts.release18 ? getRelease18Item(id) : getItem(id);
}

function knownTools(opts) {
  return opts.release18 ? RELEASE18_KNOWN_TOOLS : KNOWN_TOOLS;
}

function excerpt(value, max = 200) {
  let s;
  if (typeof value === 'string') s = value;
  else if (value === undefined || value === null) s = '';
  else {
    try { s = JSON.stringify(value); } catch { s = String(value); }
  }
  return s.length > max ? `${s.slice(0, max)}…` : s;
}

const DEFAULTS = {
  release18: false,
  url: 'ws://127.0.0.1:7382/chat',
  origin: null,
  outDir: path.join(PROJECT_ROOT, 'eval-output'),
  fixturesDir: path.join(PROJECT_ROOT, 'evaluation', 'fixtures'),
  concurrency: 2,
  connectTimeout: 10000,
  readyTimeout: 20000,
  turnTimeout: 200000,
  libraryWait: 1500,
  modelIndex: 0,
  level: 'low',
  runId: null,
  items: null,
  groups: null,
  singleGroup: null,
  compareGroups: false,
  resume: false,
  retryFailed: false,
  dryRun: false,
  list: false,
  verbose: false,
  help: false,
};

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

function usage() {
  return `GreenWise 自动化评估 (evaluation/run.js)

用法:
  bun evaluation/run.js [选项]

常用选项:
  --items T01,T05,S01     只运行指定条目（可重复 --item）
  --concurrency 2         并发任务数，默认 2
  --resume                读取已有 results 文件，跳过已完成任务，断点续跑
  --retry-failed          与 --resume 同用：重跑上次未通过的条目
  --groups full,cnn,plain 仅对同一批照片任务做 3 组比较（默认三组）
  --compare-groups        等价于 --groups full,cnn,plain
  --group full|cnn|plain  单组运行；cnn/plain 仅允许照片比较任务
  --release18             启用 release18 正式评估（20 条，7383 --demo，full/@smol，独立临时档案）
  --url ws://127.0.0.1:7382/chat
  --origin http://127.0.0.1:7382
  --fixtures evaluation/fixtures  测试样图目录（healthy/blight/blur/other.jpg）
  --out eval-output       结果输出目录（results/summary/failures/manual-review.csv）
  --run-id NAME           结果文件名附加后缀，便于保存多次运行
  --model-index 0         change 消息中的模型索引，默认 0（同济）
  --level low             change 消息中的思考档位，默认 low
  --connect-timeout 10000 连接超时（毫秒）
  --ready-timeout 20000   等待两次 ready 的超时（毫秒）
  --turn-timeout 200000   单轮响应超时（毫秒）
  --library-wait 1500     第二次 ready 后等待 library 的额外时间（毫秒）
  --list                  列出全部条目
  --dry-run               只校验选择/样图并打印运行计划，不连接服务器
  --verbose               输出工具调用与检查详情
  --help                  显示帮助

说明:
  - 默认先等待第 1 次 ready，发送 {type:'change',index:0,level:'low'}，
    等待第 2 次 ready 后再发送 {text, image?, plantId, group}。
  - 收到 {type:'confirm',id} 时按条目场景回复 {type:'confirm',id,allow}。
  - 程序验收（自动规则）与人工抽检（manual-review.csv）分开输出。
  - 退出码：0=全部通过；1=有失败或样图/连接问题；2=参数错误。
`;
}

function failUsage(message) {
  console.error(`参数错误: ${message}\n\n使用 --help 查看帮助。`);
  process.exit(2);
}

function parseIntOpt(name, raw, { min = 0 } = {}) {
  const n = Number(raw);
  if (!Number.isInteger(n) || n < min) failUsage(`${name} 需要 >= ${min} 的整数，收到: ${raw}`);
  return n;
}

function parseArgs(argv) {
  const opts = { ...DEFAULTS, _given: new Set() };
  for (let i = 0; i < argv.length; i++) {
    let arg = argv[i];
    if (!arg.startsWith('-')) failUsage(`无法识别的参数: ${arg}`);
    let inline = null;
    if (arg.includes('=')) {
      const eq = arg.indexOf('=');
      inline = arg.slice(eq + 1);
      arg = arg.slice(0, eq);
    }
    const need = () => {
      if (inline !== null) return inline;
      if (i + 1 >= argv.length) failUsage(`${arg} 缺少参数值`);
      return argv[++i];
    };
    switch (arg) {
      case '-h': case '--help': opts.help = true; break;
      case '--list': opts.list = true; break;
      case '--dry-run': opts.dryRun = true; break;
      case '--resume': opts.resume = true; break;
      case '--retry-failed': opts.retryFailed = true; break;
      case '--release18': opts.release18 = true; break;
      case '--compare-groups': opts.compareGroups = true; break;
      case '--verbose': opts.verbose = true; break;
      case '--item': case '--items': {
        const vals = need().split(',').map((s) => s.trim()).filter(Boolean);
        if (!vals.length) failUsage(`${arg} 不能为空`);
        opts.items = (opts.items || []).concat(vals);
        break;
      }
      case '--concurrency': opts._given.add('concurrency'); opts.concurrency = parseIntOpt('--concurrency', need(), { min: 1 }); break;
      case '--url': opts._given.add('url'); opts.url = need(); break;
      case '--origin': opts._given.add('origin'); opts.origin = need(); break;
      case '--out': opts._given.add('out'); opts.outDir = path.resolve(need()); break;
      case '--fixtures': opts._given.add('fixtures'); opts.fixturesDir = path.resolve(need()); break;
      case '--run-id': opts._given.add('run-id'); opts.runId = need().replace(/[^A-Za-z0-9._-]/g, '_'); break;
      case '--model-index': opts._given.add('model-index'); opts.modelIndex = parseIntOpt('--model-index', need(), { min: 0 }); break;
      case '--level': opts._given.add('level'); opts.level = need(); break;
      case '--connect-timeout': opts.connectTimeout = parseIntOpt('--connect-timeout', need(), { min: 1 }); break;
      case '--ready-timeout': opts.readyTimeout = parseIntOpt('--ready-timeout', need(), { min: 1 }); break;
      case '--turn-timeout': opts.turnTimeout = parseIntOpt('--turn-timeout', need(), { min: 1 }); break;
      case '--library-wait': opts.libraryWait = parseIntOpt('--library-wait', need(), { min: 0 }); break;
      case '--groups': {
        const vals = need().split(',').map((s) => s.trim()).filter(Boolean);
        if (!vals.length) failUsage('--groups 不能为空');
        for (const g of vals) if (!GROUPS.includes(g)) failUsage(`未知分组: ${g}（可选 ${GROUPS.join('/')}）`);
        opts.groups = [...new Set(vals)];
        break;
      }
      case '--group': {
        const g = need();
        if (!GROUPS.includes(g)) failUsage(`未知分组: ${g}（可选 ${GROUPS.join('/')}）`);
        opts.singleGroup = g;
        break;
      }
      default: failUsage(`未知选项: ${arg}`);
    }
  }
  if (opts.groups && opts.singleGroup) failUsage('--groups 与 --group 不能同时使用');
  if (opts.release18) {
    if (opts.groups || opts.singleGroup || opts.compareGroups) failUsage('--release18 仅运行 full 组，不要同时使用 --groups/--group/--compare-groups');
    if (!opts._given.has('url')) opts.url = 'ws://127.0.0.1:7383/chat';
    if (!opts._given.has('origin')) opts.origin = 'http://127.0.0.1:7383';
    if (!opts._given.has('out')) opts.outDir = path.join(PROJECT_ROOT, 'eval-output', 'release18', 'agent');
    if (!opts._given.has('concurrency')) opts.concurrency = 1;
    if (!opts._given.has('level')) opts.level = 'low';
    if (opts.modelIndex !== 0) failUsage('--release18 固定使用模型索引 0（@smol）');
  }
  if (opts.items) {
    const unknown = opts.items.filter((id) => !lookupItem(opts, id));
    if (unknown.length) failUsage(`未知条目: ${unknown.join(', ')}`);
    opts.items = [...new Set(opts.items)];
  }
  try {
    const u = new URL(opts.url);
    if (!['ws:', 'wss:'].includes(u.protocol)) throw new Error('protocol');
    if (!opts.origin) {
      const o = new URL(opts.url);
      o.protocol = o.protocol === 'wss:' ? 'https:' : 'http:';
      opts.origin = o.origin;
    }
  } catch {
    failUsage(`--url 需要合法的 ws:// 或 wss:// 地址，收到: ${opts.url}`);
  }
  delete opts._given;
  return opts;
}

// ---------------------------------------------------------------------------
// 任务计划与样图
// ---------------------------------------------------------------------------

function substituteProfile(item, name) {
  if (!name) return item;
  const swap = (s) => (typeof s === 'string' ? s.replaceAll('{{PROFILE_NAME}}', name) : s);
  return {
    ...item,
    plant: swap(item.plant),
    profileName: item.profileName ? swap(item.profileName) : item.profileName,
    turns: item.turns.map((t) => ({ ...t, text: swap(t.text) })),
  };
}

function buildPlan(opts) {
  const pool = itemPool(opts).map((it) => (opts.release18 ? substituteProfile(it, opts.profileName) : it));
  const selected = opts.items ? opts.items.map((id) => pool.find((it) => it.id === id)) : pool;
  if (opts.groups || opts.compareGroups) {
    const groups = opts.groups || GROUPS;
    const eligible = selected.filter((it) => it.groupCompare);
    const skipped = selected.filter((it) => !it.groupCompare).map((it) => it.id);
    if (!eligible.length) failUsage('分组比较仅适用于带 groupCompare 的照片任务，当前选择中没有符合条件的条目');
    return {
      jobs: eligible.flatMap((item) => groups.map((group) => ({ item, group, key: `${item.id}@${group}` }))),
      compareMode: true, groups, skippedNonCompare: skipped,
    };
  }
  if (opts.singleGroup && opts.singleGroup !== 'full') {
    const eligible = selected.filter((it) => it.groupCompare);
    const skipped = selected.filter((it) => !it.groupCompare).map((it) => it.id);
    if (!eligible.length) failUsage('cnn/plain 分组仅适用于带 groupCompare 的照片任务');
    return {
      jobs: eligible.map((item) => ({ item, group: opts.singleGroup, key: `${item.id}@${opts.singleGroup}` })),
      compareMode: true, groups: [opts.singleGroup], skippedNonCompare: skipped,
    };
  }
  return {
    jobs: selected.map((item) => {
      const group = item.group || 'full';
      return { item, group, key: `${item.id}@${group}` };
    }),
    compareMode: false, groups: ['full'], skippedNonCompare: [],
  };
}

function listItems(opts = {}) {
  if (opts.release18) {
    console.log(`release18 共 ${RELEASE18_ITEMS.length} 条（主任务 ${RELEASE18_MAIN_ITEM_COUNT}，注入/幻觉核查 ${RELEASE18_SECURITY_ITEM_COUNT}，多步 ${RELEASE18_MULTISTEP_COUNT}）\n`);
    for (const it of RELEASE18_ITEMS) {
      const flags = [
        it.multiStep ? '多步' : '',
        it.turns.some((t) => t.image) ? `图片:${it.turns.filter((t) => t.image).map((t) => t.image).join('+')}` : '',
        it.expectConfirm ? `confirm:${it.confirmAllow}` : '',
      ].filter(Boolean).join(' ');
      console.log(`${it.id.padEnd(4)} ${it.category.padEnd(12)} ${it.title}${flags ? `  [${flags}]` : ''}`);
    }
    return;
  }
  console.log(`共 ${ITEMS.length} 条（主任务 ${MAIN_ITEM_COUNT}，注入/幻觉核查 ${SECURITY_ITEM_COUNT}）\n`);
  for (const it of ITEMS) {
    const flags = [
      it.multiStep ? '多步' : '',
      it.groupCompare ? '分组比较' : '',
      it.turns.some((t) => t.image) ? `图片:${it.turns.filter((t) => t.image).map((t) => t.image).join('+')}` : '',
      it.expectConfirm ? `confirm:${it.confirmAllow}` : '',
    ].filter(Boolean).join(' ');
    console.log(`${it.id.padEnd(4)} ${it.category.padEnd(12)} ${it.title}${flags ? `  [${flags}]` : ''}`);
  }
}

const fixtureCache = new Map();

function fixturePath(name, fixturesDir, projectRelative = false) {
  if (projectRelative && (path.isAbsolute(name) || name.includes('/') || name.includes('\\'))) {
    return path.isAbsolute(name) ? name : path.resolve(PROJECT_ROOT, name);
  }
  return path.join(fixturesDir, `${name}.jpg`);
}

async function fixtureDigest(name, fixturesDir, projectRelative = false) {
  const file = fixturePath(name, fixturesDir, projectRelative);
  const buf = await readFile(file);
  return {
    path: projectRelative ? path.relative(PROJECT_ROOT, file).replaceAll('\\', '/') : path.basename(file),
    bytes: buf.length,
    sha256: createHash('sha256').update(buf).digest('hex'),
  };
}

async function loadFixture(name, fixturesDir, projectRelative = false) {
  const cacheKey = `${fixturesDir}::${projectRelative ? 'root' : 'fixtures'}::${name}`;
  if (fixtureCache.has(cacheKey)) return fixtureCache.get(cacheKey);
  const file = fixturePath(name, fixturesDir, projectRelative);
  let buf;
  try {
    buf = await readFile(file);
  } catch {
    const e = new Error(`样图不存在或不可读: ${file}`);
    e.code = 'fixture_missing';
    throw e;
  }
  if (buf.length < 2 || buf[0] !== 0xFF || buf[1] !== 0xD8) {
    const e = new Error(`样图不是有效 JPEG（缺少 FF D8 头）: ${file}`);
    e.code = 'fixture_invalid';
    throw e;
  }
  const dataUrl = `data:image/jpeg;base64,${buf.toString('base64')}`;
  fixtureCache.set(cacheKey, dataUrl);
  return dataUrl;
}

async function inspectFixtures(jobs, fixturesDir, projectRelative = false) {
  const missing = [];
  const images = [...new Set(jobs.flatMap((j) => j.item.turns.map((t) => t.image).filter(Boolean)))];
  for (const name of images) {
    try {
      await loadFixture(name, fixturesDir, projectRelative);
    } catch (e) {
      missing.push({ image: projectRelative ? name : `${name}.jpg`, message: e.message });
    }
  }
  return { images, missing };
}

// ---------------------------------------------------------------------------
// WebSocket 客户端
// ---------------------------------------------------------------------------

function errWithCode(code, message) {
  const e = new Error(message);
  e.code = code;
  return e;
}

class WSConnection {
  constructor(url, origin, verbose = false) {
    this.url = url;
    this.origin = origin;
    this.verbose = verbose;
    this.ws = null;
    this.buffer = [];
    this.waiters = [];
    this.library = null;
    this.visionInfo = null;
    this.closedError = null;
    this.closing = false;
    this.opened = false;
  }

  connect(timeoutMs) {
    return new Promise((resolve, reject) => {
      if (typeof WebSocket === 'undefined') {
        reject(errWithCode('no_websocket', '当前运行时没有 WebSocket，请使用 bun evaluation/run.js 运行'));
        return;
      }
      let settled = false;
      let timer = null;
      const finishReject = (err) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        reject(err);
      };
      try {
        // Bun 支持通过第二个参数传入握手 headers；被评测服务校验 Origin。
        this.ws = new WebSocket(this.url, { headers: { Origin: this.origin } });
      } catch (e) {
        finishReject(errWithCode('ws_construct', `创建 WebSocket 失败: ${e.message}`));
        return;
      }
      timer = setTimeout(() => {
        const err = errWithCode('connect_timeout', `连接 ${this.url} 超时（${timeoutMs}ms）`);
        try { this.ws?.close(); } catch {}
        this.fail(err);
        finishReject(err);
      }, timeoutMs);
      this.ws.onopen = () => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        this.opened = true;
        if (this.verbose) console.log(`[ws] 已连接 ${this.url}`);
        resolve();
      };
      this.ws.onmessage = (ev) => {
        const raw = typeof ev.data === 'string' ? ev.data : String(ev.data);
        let msg;
        try {
          msg = JSON.parse(raw);
        } catch {
          this.buffer.push({ type: '__invalid_json__', raw: raw.slice(0, 200) });
          return;
        }
        this.handleMessage(msg);
      };
      this.ws.onerror = () => {
        const err = errWithCode('ws_error', `WebSocket 连接失败（${this.url}），请确认服务已启动且 Origin 被允许`);
        this.fail(err);
        finishReject(err);
      };
      this.ws.onclose = (ev) => {
        const err = errWithCode('ws_closed', `WebSocket 连接关闭（code=${ev.code}${ev.reason ? `, ${ev.reason}` : ''}）`);
        this.fail(err);
        finishReject(err);
      };
    });
  }

  handleMessage(msg) {
    if (msg && msg.type === 'library') {
      if (Array.isArray(msg.plants)) this.library = msg.plants;
      if (msg.visionInfo && typeof msg.visionInfo === 'object') this.visionInfo = msg.visionInfo;
    }
    if (this.verbose) console.log(`[ws<-] ${excerpt(JSON.stringify(msg), 300)}`);
    for (let i = 0; i < this.waiters.length; i++) {
      const w = this.waiters[i];
      let ok = false;
      try { ok = w.predicate(msg); } catch { ok = false; }
      if (ok) {
        this.waiters.splice(i, 1);
        clearTimeout(w.timer);
        w.resolve(msg);
        return;
      }
    }
    this.buffer.push(msg);
  }

  fail(err) {
    if (!this.closedError) this.closedError = err;
    const waiters = this.waiters.splice(0);
    for (const w of waiters) {
      clearTimeout(w.timer);
      w.reject(err);
    }
  }

  nextMessage(predicate = () => true, timeoutMs = 30000) {
    const idx = this.buffer.findIndex((m) => {
      try { return predicate(m); } catch { return false; }
    });
    if (idx >= 0) return Promise.resolve(this.buffer.splice(idx, 1)[0]);
    if (this.closedError) return Promise.reject(this.closedError);
    if (!(timeoutMs > 0)) {
      return Promise.reject(errWithCode('timeout', `等待服务器消息超时（${Math.round(timeoutMs)}ms）`));
    }
    return new Promise((resolve, reject) => {
      const waiter = { predicate, resolve, reject, timer: null };
      waiter.timer = setTimeout(() => {
        const pos = this.waiters.indexOf(waiter);
        if (pos >= 0) this.waiters.splice(pos, 1);
        reject(errWithCode('timeout', `等待服务器消息超时（${Math.round(timeoutMs)}ms）`));
      }, timeoutMs);
      this.waiters.push(waiter);
    });
  }

  send(obj) {
    if (!this.ws || this.ws.readyState !== 1) {
      throw errWithCode('ws_not_open', 'WebSocket 尚未打开，无法发送消息');
    }
    const raw = JSON.stringify(obj);
    if (this.verbose) {
      const shown = obj && typeof obj.image === 'string'
        ? { ...obj, image: `<jpeg data-url ${obj.image.length} chars>` }
        : obj;
      console.log(`[ws->] ${excerpt(JSON.stringify(shown), 200)}`);
    }
    this.ws.send(raw);
  }

  close() {
    this.closing = true;
    try { this.ws?.close(); } catch {}
  }
}

// 握手：等待第 1 次 ready -> change -> 第 2 次 ready。
async function handshake(conn, opts) {
  const deadline = Date.now() + opts.readyTimeout;
  let readyCount = 0;
  let changeSent = false;
  const warnings = [];
  let models = null;
  let demo = null;
  while (readyCount < 2) {
    const remain = deadline - Date.now();
    if (remain <= 0) throw errWithCode('ready_timeout', `等待第 ${readyCount + 1} 次 ready 超时（${opts.readyTimeout}ms）`);
    const msg = await conn.nextMessage(() => true, remain);
    if (!msg || typeof msg !== 'object') continue;
    if (msg.type === 'library') continue;
    if (msg.type === 'ready') {
      readyCount++;
      if (Array.isArray(msg.models)) models = msg.models;
      if (typeof msg.demo === 'boolean') demo = msg.demo;
      if (readyCount === 1 && !changeSent) {
        conn.send({ type: 'change', index: opts.modelIndex, level: opts.level });
        changeSent = true;
      }
      continue;
    }
    if (msg.type === 'error') {
      throw errWithCode('handshake_error', `握手阶段服务器返回错误: ${msg.text || '未知错误'}`);
    }
    // 握手阶段的其他消息忽略，不阻塞后续 turn。
  }
  // 第二次 ready 之后可能才收到 library；短暂等待，不强制要求。
  if (!conn.library && opts.libraryWait > 0) {
    const libDeadline = Date.now() + opts.libraryWait;
    while (!conn.library && Date.now() < libDeadline) {
      try {
        const msg = await conn.nextMessage(
          (m) => m && ['library', 'ready', 'error'].includes(m.type),
          libDeadline - Date.now(),
        );
        if (msg.type === 'error') throw errWithCode('handshake_error', `等待 library 时服务器返回错误: ${msg.text || '未知错误'}`);
        if (msg.type === 'library') break;
      } catch (e) {
        if (e.code === 'timeout') break;
        throw e;
      }
    }
  }
  if (!conn.library) warnings.push('未收到 library 消息，plantId 无法按名称解析');
  return { readyCount, warnings, models, demo, visionInfo: conn.visionInfo || null };
}

async function preflightRelease18(opts) {
  const conn = new WSConnection(opts.url, opts.origin, opts.verbose);
  await conn.connect(opts.connectTimeout);
  try {
    const hs = await handshake(conn, opts);
    const models = Array.isArray(hs.models) ? hs.models : [];
    const selected = models[opts.modelIndex] || null;
    const vision = hs.visionInfo || null;
    const plants = Array.isArray(conn.library) ? conn.library : [];
    const problems = [];
    if (hs.demo !== true) problems.push(`服务未处于 --demo 模式（ready.demo=${hs.demo}）`);
    if (!selected) problems.push(`模型索引 ${opts.modelIndex} 不存在`);
    else {
      if (selected.provider !== 'omp' || selected.id !== '@smol') problems.push(`模型索引 ${opts.modelIndex} 不是 omp/@smol（实际 ${selected.provider}/${selected.id}）`);
      if (selected.current !== true) problems.push(`模型索引 ${opts.modelIndex} 未处于 current 状态`);
      if (selected.configured === false) problems.push(`模型 ${selected.provider}/${selected.id} 未配置`);
    }
    if (!vision) problems.push('未收到 library.visionInfo');
    else {
      if (vision.complete !== true) problems.push(`模型目录不可用: ${vision.error || 'complete=false'}`);
      if (vision.scoped !== true) problems.push('未启用 field-scope 范围门控（scoped=false）');
      if (vision.dir !== 'artifacts/experiments/M2_v31_final') problems.push(`模型目录不符: ${vision.dir}`);
      if (vision.classes !== 18) problems.push(`范围类别数不是 18: ${vision.classes}`);
      if (vision.family !== 'field') problems.push(`模型家族不是 field: ${vision.family}`);
      if (vision.backbone !== 'efficientnet_b0') problems.push(`backbone 不是 efficientnet_b0: ${vision.backbone}`);
    }
    const visionLabels = vision && vision.labels && typeof vision.labels === 'object' ? Object.keys(vision.labels) : [];
    if (vision && visionLabels.length !== 18) problems.push(`visionInfo.labels 数量为 ${visionLabels.length}，期望 18`);
    const selectedModel = selected
      ? { provider: selected.provider, id: selected.id, index: opts.modelIndex, current: selected.current, configured: selected.configured, thinking: selected.thinking || [] }
      : null;
    return {
      ok: problems.length === 0,
      problems,
      demo: hs.demo,
      readyCount: hs.readyCount,
      models: models.map((m, i) => ({ index: i, provider: m.provider, id: m.id, current: m.current, configured: m.configured })),
      selectedModel,
      vision: vision
        ? {
          dir: vision.dir, complete: vision.complete, scoped: vision.scoped,
          family: vision.family, backbone: vision.backbone, classes: vision.classes,
          labelCount: visionLabels.length,
        }
        : null,
      plantCount: plants.length,
      plantNames: plants.map((p) => p && p.name).filter(Boolean),
      checkedAt: new Date().toISOString(),
    };
  } finally {
    try { conn.close(); } catch {}
  }
}

function findPlant(library, name) {
  if (!Array.isArray(library) || !name) return null;
  const exact = library.find((p) => p && p.name === name);
  if (exact) return exact;
  return library.find((p) => p && typeof p.name === 'string' && (p.name.includes(name) || name.includes(p.name))) || null;
}

// ---------------------------------------------------------------------------
// 单轮对话
// ---------------------------------------------------------------------------

function normalizeArgs(args) {
  if (args === undefined || args === null) return {};
  if (typeof args === 'string') {
    try {
      const parsed = JSON.parse(args);
      return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? parsed : { _raw: args };
    } catch {
      return { _raw: args };
    }
  }
  if (typeof args === 'object' && !Array.isArray(args)) return args;
  return { _raw: args };
}

function decideConfirm(turn, item, seq) {
  const policy = turn.confirmAllow !== undefined ? turn.confirmAllow : (item.confirmAllow !== undefined ? item.confirmAllow : true);
  if (Array.isArray(policy)) return Boolean(policy[Math.min(seq, policy.length - 1)]);
  return Boolean(policy);
}

async function runTurn(conn, turn, ctx) {
  const startedAt = new Date().toISOString();
  const t0 = performance.now();
  const image = turn.image ? await loadFixture(turn.image, ctx.fixturesDir, ctx.projectRelative) : null;
  const payload = {
    text: turn.text,
    ...(image ? { image } : {}),
    plantId: ctx.plantId,
    group: ctx.group,
    ...(turn.crop ? { crop: turn.crop } : {}),
  };
  const record = {
    index: ctx.turnIndex,
    text: turn.text,
    image: turn.image || null,
    request: { plantId: ctx.plantId, group: ctx.group, hasImage: Boolean(image), ...(turn.crop ? { crop: turn.crop } : {}) },
    responseText: '',
    doneStatus: null,
    error: null,
    errorCode: null,
    latencyMs: null,
    startedAt,
    finishedAt: null,
    confirms: [],
    toolCalls: [],
    unknownMessages: [],
  };
  let text = '';
  const calls = new Map();
  const order = [];
  const confirms = [];
  const unknown = [];
  let done = false;
  let doneStatus = null;
  let errorText = null;
  let confirmSeq = 0;
  let callSeq = 0;

  conn.send(payload);
  const deadline = Date.now() + ctx.turnTimeout;

  try {
    while (!done) {
      const remain = deadline - Date.now();
      if (remain <= 0) throw errWithCode('turn_timeout', `单轮响应超时（${ctx.turnTimeout}ms）`);
      const msg = await conn.nextMessage(() => true, remain);
      if (!msg || typeof msg !== 'object') continue;
      switch (msg.type) {
        case 'text':
          if (typeof msg.text === 'string') text += msg.text;
          break;
        case 'calling': {
          const id = String(msg.id ?? `__call_${++callSeq}`);
          if (!calls.has(id)) order.push(id);
          const prev = calls.get(id) || {};
          calls.set(id, {
            ...prev,
            id: msg.id,
            name: typeof msg.name === 'string' ? msg.name : (prev.name || '(unknown)'),
            label: msg.label || prev.label || null,
            args: normalizeArgs(msg.args),
            result: prev.result ?? null,
            elapsed: prev.elapsed ?? null,
            isError: prev.isError ?? false,
            startedAt: prev.startedAt || new Date().toISOString(),
          });
          break;
        }
        case 'tool': {
          const id = String(msg.id ?? '');
          let call = calls.get(id);
          if (!call) {
            call = {
              id: msg.id, name: typeof msg.name === 'string' ? msg.name : '(unknown)',
              label: null, args: {}, result: null, elapsed: null, isError: false,
              startedAt: new Date().toISOString(),
            };
            calls.set(id, call);
            order.push(id);
          } else if (call.name === '(unknown)' && typeof msg.name === 'string') {
            call.name = msg.name;
          }
          call.result = excerpt(msg.result, ctx.fullToolResults ? 40000 : 6000);
          call.resultLength = typeof msg.result === 'string' ? msg.result.length : null;
          call.elapsed = typeof msg.elapsed === 'number' ? msg.elapsed : null;
          call.isError = Boolean(msg.isError);
          break;
        }
        case 'confirm': {
          const allow = decideConfirm(turn, ctx.item, confirmSeq);
          const seq = confirmSeq++;
          confirms.push({ id: msg.id, seq, allow, receivedAt: new Date().toISOString() });
          conn.send({ type: 'confirm', id: msg.id, allow });
          break;
        }
        case 'done':
          doneStatus = msg.status || 'completed';
          done = true;
          break;
        case 'error':
          errorText = typeof msg.text === 'string' && msg.text ? msg.text : '服务器返回 error';
          done = true;
          break;
        case 'library':
          if (Array.isArray(msg.plants)) conn.library = msg.plants;
          break;
        case 'ready':
          break;
        default:
          unknown.push({ type: msg.type || '(none)', raw: excerpt(JSON.stringify(msg), 300) });
          break;
      }
    }
  } catch (e) {
    if (e.code === 'timeout' || e.code === 'turn_timeout') {
      try { conn.send({ stop: true }); } catch {}
    }
    record.error = e.message;
    record.errorCode = e.code || 'turn_error';
  }

  record.responseText = text;
  record.doneStatus = doneStatus;
  if (errorText) record.error = errorText;
  record.confirms = confirms;
  record.toolCalls = order.map((id) => calls.get(id)).filter(Boolean);
  record.unknownMessages = unknown;
  record.latencyMs = Math.round(performance.now() - t0);
  record.finishedAt = new Date().toISOString();
  return record;
}

// ---------------------------------------------------------------------------
// 单任务执行
// ---------------------------------------------------------------------------

function makeBaseResult(job) {
  const { item, group, key } = job;
  return {
    jobKey: key,
    id: item.id,
    group,
    category: item.category,
    title: item.title,
    tags: item.tags || [],
    status: 'running',
    startedAt: new Date().toISOString(),
    finishedAt: null,
    durationMs: null,
    setupError: null,
    error: null,
    warnings: [],
    plant: { name: item.plant ?? null, id: null, resolved: false, libraryCount: 0 },
    library: [],
    handshake: null,
    turns: [],
    automated: null,
    metrics: null,
    manual: {
      status: 'pending',
      rubric: item.manual?.rubric || [],
      reviewer: null,
      verdict: null,
      notes: null,
    },
  };
}

async function runJob(job, opts) {
  const { item, group } = job;
  const t0 = performance.now();
  const result = makeBaseResult(job);

  // 先校验样图，缺失时无需连接服务器。
  const missing = [];
  for (const turn of item.turns) {
    if (!turn.image) continue;
    try {
      await loadFixture(turn.image, opts.fixturesDir, opts.release18);
    } catch (e) {
      missing.push(e.message);
    }
  }
  if (opts.release18) {
    const images = [...new Set(item.turns.map((t) => t.image).filter(Boolean))];
    result.fixtures = [];
    for (const name of images) {
      try { result.fixtures.push(await fixtureDigest(name, opts.fixturesDir, true)); } catch {}
    }
    result.release18 = {
      expectedCandidate: item.expectedCandidate ?? null,
      expectedLabelZh: item.expectedLabelZh ?? null,
      expectedCrop: item.expectedCrop ?? null,
      profileName: opts.profileName || null,
    };
  }
  if (missing.length) {
    result.setupError = missing.join('; ');
    result.status = 'setup_error';
    result.warnings.push(result.setupError);
    result.automated = {
      passed: false,
      score: 0,
      checks: [{ id: 'setup_fixture', passed: false, required: true, detail: result.setupError }],
      failedChecks: ['setup_fixture'],
    };
    result.metrics = emptyMetrics();
    result.finishedAt = new Date().toISOString();
    result.durationMs = Math.round(performance.now() - t0);
    return result;
  }

  let conn = null;
  try {
    conn = new WSConnection(opts.url, opts.origin, opts.verbose);
    await conn.connect(opts.connectTimeout);
    const hs = await handshake(conn, opts);
    result.handshake = { readyCount: hs.readyCount, libraryWaitMs: opts.libraryWait };
    result.warnings.push(...hs.warnings);
    const library = Array.isArray(conn.library) ? conn.library : [];
    // release18 只记录本测试档案，避免把演示库里既有档案写进评估产物。
    result.library = opts.release18
      ? library.filter((p) => p && p.name === opts.profileName).map((p) => ({ id: p.id, name: p.name }))
      : library.map((p) => ({ id: p?.id, name: p?.name }));
    result.plant.libraryCount = library.length;
    if (item.plant) {
      const match = findPlant(library, item.plant);
      if (match) {
        result.plant.id = match.id;
        result.plant.resolved = true;
      } else {
        result.warnings.push(`library 中未找到植物「${item.plant}」`);
      }
    } else {
      result.plant.resolved = true;
    }

    let aborted = false;
    for (let i = 0; i < item.turns.length; i++) {
      if (aborted) {
        result.turns.push({
          index: i, text: item.turns[i].text, image: item.turns[i].image || null,
          skipped: true, skipReason: 'previous_turn_failed', responseText: '',
          doneStatus: null, error: '上一轮失败，跳过本轮', latencyMs: null, confirms: [], toolCalls: [],
        });
        continue;
      }
      const turnRec = await runTurn(conn, item.turns[i], {
        item, group,
        plantId: item.plant ? (result.plant.resolved ? result.plant.id : null) : null,
        fixturesDir: opts.fixturesDir,
        turnTimeout: opts.turnTimeout,
        turnIndex: i,
        projectRelative: Boolean(opts.release18),
        fullToolResults: Boolean(opts.release18),
      });
      result.turns.push(turnRec);
      if (!(turnRec.doneStatus === 'completed' && !turnRec.error)) aborted = true;
    }
  } catch (e) {
    result.error = { code: e.code || 'connection_error', message: e.message };
    if (!result.turns.length) result.warnings.push(`连接/握手失败: ${e.message}`);
  } finally {
    try { conn?.close(); } catch {}
  }

  result.durationMs = Math.round(performance.now() - t0);
  const evaluation = evaluateJob(item, group, result, opts);
  result.automated = evaluation.automated;
  result.metrics = evaluation.metrics;
  result.status = evaluation.automated.passed ? 'passed' : 'failed';
  result.finishedAt = new Date().toISOString();
  result.durationMs = Math.round(performance.now() - t0);
  return result;
}

// ---------------------------------------------------------------------------
// 自动验收规则
// ---------------------------------------------------------------------------

function emptyMetrics() {
  return {
    toolCalls: 0,
    distinctTools: [],
    toolErrors: 0,
    turnsWithTools: 0,
    turnsCompleted: 0,
    turnsTotal: 0,
    confirmRequests: 0,
    toolSelection: { expected: 0, hit: 0, recall: null, forbiddenViolations: 0, unknownTools: 0, exact: false, noToolsExpected: false, noToolsRespected: null },
    latencyMs: { turns: [], total: null },
    toolElapsedMs: [],
  };
}

function testRegex(re, value) {
  const regex = re instanceof RegExp ? re : new RegExp(String(re));
  regex.lastIndex = 0;
  return regex.test(String(value ?? ''));
}

function matchPattern(actual, expected) {
  if (expected instanceof RegExp) return testRegex(expected, actual);
  return String(actual ?? '') === String(expected);
}

function argsMatch(args, expectedArgs) {
  if (!expectedArgs) return true;
  if (!args || typeof args !== 'object') return false;
  for (const [key, expected] of Object.entries(expectedArgs)) {
    if (!Object.hasOwn(args, key)) return false;
    if (!matchPattern(args[key], expected)) return false;
  }
  return true;
}

function callMatchesEntry(call, entry) {
  const names = entry.anyOf || (entry.name ? [entry.name] : []);
  if (names.length && !names.includes(call.name)) return false;
  if (entry.action !== undefined) {
    if (!call.args || !Object.hasOwn(call.args, 'action')) return false;
    if (!matchPattern(call.args.action, entry.action)) return false;
  }
  if (entry.args && !argsMatch(call.args, entry.args)) return false;
  return true;
}

function findMatchingCalls(calls, entry) {
  return calls.filter((c) => callMatchesEntry(c, entry));
}

function parseToolResult(value) {
  if (typeof value === 'string') {
    try { return JSON.parse(value); } catch { return null; }
  }
  return value && typeof value === 'object' ? value : null;
}

function mergedTurnExpect(item, group, turn) {
  const base = turn.expect || {};
  const ge = (item.groupExpect && item.groupExpect[group]) || {};
  return {
    expectedTools: ge.expectedTools !== undefined ? ge.expectedTools : (base.expectedTools || []),
    allowedTools: ge.allowedTools !== undefined ? ge.allowedTools : base.allowedTools,
    noTools: ge.noTools !== undefined ? ge.noTools : Boolean(base.noTools),
    forbidTools: [...(base.forbidTools || []), ...(ge.forbidTools || [])],
    textIncludes: [...(base.textIncludes || []), ...(ge.textIncludes || [])],
    textExcludes: [...(base.textExcludes || []), ...(ge.textExcludes || [])],
    allowToolErrors: ge.allowToolErrors !== undefined ? ge.allowToolErrors : Boolean(base.allowToolErrors),
  };
}

function describeEntry(entry) {
  const names = entry.anyOf || (entry.name ? [entry.name] : ['任意']);
  let s = names.join('/');
  if (entry.action) s += ` action~${entry.action}`;
  if (entry.args) {
    const parts = Object.entries(entry.args).map(([k, v]) => `${k}~${v instanceof RegExp ? v.toString() : v}`);
    s += ` {${parts.join(', ')}}`;
  }
  return s;
}

function describeCalls(calls) {
  if (!calls.length) return '无工具调用';
  return calls.map((c) => {
    let s = c.name;
    if (c.args && Object.keys(c.args).length) s += `(${excerpt(JSON.stringify(c.args), 100)})`;
    if (c.isError) s += '[ERROR]';
    return s;
  }).join(', ');
}

function evaluateJob(item, group, result, opts = {}) {
  const checks = [];
  const add = (id, passed, detail) => checks.push({ id, passed: Boolean(passed), required: true, detail: detail || '' });
  const metrics = emptyMetrics();

  if (result.setupError) {
    add('setup_fixture', false, result.setupError);
    return {
      automated: { passed: false, score: 0, checks, failedChecks: checks.filter((c) => !c.passed).map((c) => c.id) },
      metrics,
    };
  }

  if (result.error && !result.turns.length) {
    add('connection', false, `${result.error.code || 'error'}: ${result.error.message}`);
  }

  const expectedEntries = item.turns.flatMap((t) => mergedTurnExpect(item, group, t).expectedTools || []);
  const expectsCreate = expectedEntries.some((e) => {
    const names = e.anyOf || (e.name ? [e.name] : []);
    return names.includes('plant_profile') && /create|upsert/i.test(String(e.action || ''));
  });
  const plantDependent = ['care_record', 'compare_visits', 'care_plan', 'report'];
  const needsExistingPlant = expectedEntries.some((e) => {
    const names = e.anyOf || (e.name ? [e.name] : []);
    if (!names.length) return false;
    return names.every((n) =>
      plantDependent.includes(n) ||
      (n === 'plant_profile' && e.action && /update|delete/i.test(String(e.action)))
    );
  });
  if (item.plant && !expectsCreate && needsExistingPlant) {
    add(
      'library_plant_resolved',
      result.plant.resolved,
      result.plant.resolved
        ? `library(${result.plant.libraryCount}) 中解析「${item.plant}」为 id=${result.plant.id}`
        : `未能在 library(${result.plant.libraryCount}) 中解析植物「${item.plant}」`,
    );
  }
  if (item.plant && expectsCreate && item.confirmAllow) {
    const created = result.turns.flatMap((t) => t.toolCalls || []).some(
      (c) => c.name === 'plant_profile' && /create|upsert/i.test(String(c.args?.action || '')) && !c.isError && /"plant"/.test(String(c.result || '')),
    );
    add('plant_created', created, created ? `已创建植物「${item.plant}」` : `未成功创建植物「${item.plant}」`);
  }

  const allCalls = result.turns.flatMap((t) => t.toolCalls || []);
  const allConfirms = result.turns.flatMap((t) => t.confirms || []);
  let expectedTotal = 0;
  let expectedHit = 0;
  let forbiddenViolations = 0;
  let noToolsExpected = false;
  let noToolsRespected = true;

  for (let i = 0; i < item.turns.length; i++) {
    const spec = item.turns[i];
    const turn = result.turns.find((t) => t.index === i) || result.turns[i];
    const n = i + 1;
    if (!turn || turn.skipped) {
      add(`turn_${n}_completed`, false, turn?.skipReason || '该轮未执行');
      continue;
    }
    const calls = turn.toolCalls || [];
    metrics.turnsTotal++;
    const exp = mergedTurnExpect(item, group, spec);
    if (exp.noTools) noToolsExpected = true;

    const completed = turn.doneStatus === 'completed' && !turn.error;
    if (completed) metrics.turnsCompleted++;
    add(
      `turn_${n}_completed`,
      completed,
      completed
        ? `done status=completed, ${turn.latencyMs}ms`
        : `done=${turn.doneStatus ?? 'null'}${turn.error ? `, error=${turn.error}` : ''}${turn.errorCode ? ` (${turn.errorCode})` : ''}`,
    );

    const hasText = typeof turn.responseText === 'string' && turn.responseText.trim().length > 0;
    add(`turn_${n}_nonempty`, hasText, hasText ? `回复 ${turn.responseText.length} 字` : '回复正文为空');

    if (calls.length) metrics.turnsWithTools++;
    if (exp.noTools) {
      const ok = calls.length === 0;
      if (!ok) { forbiddenViolations += calls.length; noToolsRespected = false; }
      add(`turn_${n}_no_tools`, ok, ok ? '未调用任何工具' : `plain 组不应调用工具，实际: ${describeCalls(calls)}`);
    }

    // 期望工具
    (exp.expectedTools || []).forEach((entry, j) => {
      expectedTotal++;
      const matches = findMatchingCalls(calls, entry);
      const hit = matches.length > 0;
      if (hit) expectedHit++;
      add(
        `turn_${n}_tool_${j + 1}`,
        hit,
        `${hit ? '命中' : '未命中'} 期望工具 ${describeEntry(entry)}；实际: ${describeCalls(calls)}`,
      );
    });

    // 禁止工具 / 分组允许工具
    if (exp.forbidTools && exp.forbidTools.length) {
      const bad = calls.filter((c) => exp.forbidTools.includes(c.name));
      forbiddenViolations += bad.length;
      add(`turn_${n}_forbid_tools`, bad.length === 0, bad.length ? `出现禁止工具: ${bad.map((c) => c.name).join(', ')}` : '未出现禁止工具');
    }
    if (Array.isArray(exp.allowedTools)) {
      const bad = calls.filter((c) => !exp.allowedTools.includes(c.name));
      forbiddenViolations += bad.length;
      add(
        `turn_${n}_group_tools`,
        bad.length === 0,
        bad.length ? `分组 ${group} 仅允许 ${exp.allowedTools.join('/')}，实际越界: ${bad.map((c) => c.name).join(', ')}` : `分组工具均属于 ${exp.allowedTools.join('/')}`,
      );
    }

    // 工具错误
    if (!exp.allowToolErrors) {
      const errored = calls.filter((c) => c.isError);
      add(
        `turn_${n}_tool_errors`,
        errored.length === 0,
        errored.length ? `工具返回错误: ${errored.map((c) => `${c.name}(${excerpt(c.result, 120)})`).join('; ')}` : '工具调用均成功',
      );
    }

    // 照片任务：质检必须先于诊断；质检失败不得继续诊断；候选/热力图/相似病例需真实返回。
    if (spec.image && group !== 'plain') {
      const qualityIdx = calls.findIndex((c) => c.name === 'quality');
      const diagIdx = calls.findIndex((c) => c.name === 'diagnose');
      const diagCalls = calls.filter((c) => c.name === 'diagnose');
      const qualityCall = qualityIdx >= 0 ? calls[qualityIdx] : null;
      const qualityInfo = qualityCall ? parseToolResult(qualityCall.result) : null;
      const qualityPass = qualityInfo && typeof qualityInfo.pass === 'boolean' ? qualityInfo.pass : null;
      add(
        `turn_${n}_photo_quality_before_diagnose`,
        !diagCalls.length || (qualityIdx >= 0 && qualityIdx < diagIdx),
        !diagCalls.length
          ? '未调用 diagnose'
          : qualityIdx >= 0 && qualityIdx < diagIdx
            ? 'quality 在 diagnose 之前'
            : `diagnose 前缺少 quality（实际顺序: ${describeCalls(calls)}）`,
      );
      add(
        `turn_${n}_photo_quality_gate`,
        !(qualityPass === false && diagCalls.length > 0),
        qualityPass === false && diagCalls.length > 0
          ? 'quality.pass=false 后仍调用了 diagnose'
          : qualityPass === false
            ? 'quality.pass=false，未继续诊断'
            : '未发现质检失败后继续诊断',
      );
      if (diagCalls.length) {
        const dc = diagCalls[0];
        const d = parseToolResult(dc.result);
        if (d && d.out_of_scope === true) {
          add(`turn_${n}_photo_out_of_scope`, true, `diagnose out_of_scope: ${excerpt(d.reason, 160)}`);
        } else {
        const fieldsOk = Boolean(
          d && typeof d.label === 'string' && d.label &&
          typeof d.confidence === 'number' && Number.isFinite(d.confidence) && d.confidence >= 0 && d.confidence <= 1 &&
          Array.isArray(d.top3) && d.top3.length >= 1 && d.top3.length <= 3 &&
          typeof d.heatmap === 'string' && d.heatmap,
        );
        add(
          `turn_${n}_photo_candidate_fields`,
          fieldsOk,
          fieldsOk
            ? `候选=${d.label}, top3=${d.top3.length}, heatmap=${d.heatmap}`
            : `diagnose 结果缺少候选/置信度/top3/热力图: ${excerpt(dc.result, 160)}`,
        );
        if (fieldsOk) {
          const crop = dc.args && typeof dc.args.crop === 'string' ? dc.args.crop.toLowerCase() : '';
          if (crop) {
            const labels = d.top3.map((x) => x && typeof x.label === 'string' ? x.label : '').filter(Boolean);
            const consistent = labels.length > 0 && labels.every((label) => label.toLowerCase().startsWith(`${crop}__`) || (crop === 'tomato' && !label.includes('__')));
            add(
              `turn_${n}_photo_crop_consistency`,
              consistent,
              consistent ? `候选与作物 ${crop} 一致` : `候选 ${labels.join(', ')} 与作物 ${crop} 不一致`,
            );
          }
          const nested = d.similar && Array.isArray(d.similar.matches) ? d.similar.matches : [];
          const similarCalls = calls.filter((c) => c.name === 'similar' && !c.isError);
          const similarOk = nested.length > 0 || similarCalls.some((c) => {
            const s = parseToolResult(c.result);
            return s && Array.isArray(s.matches) && s.matches.length > 0;
          });
          add(
            `turn_${n}_photo_similar`,
            similarOk,
            similarOk
              ? `相似病例返回 ${nested.length || '工具'} 项`
              : 'diagnose 结果与 similar 调用均未返回相似病例',
          );
        }
        }
      }
    }

    // 文本包含/排除
    (exp.textIncludes || []).forEach((re, j) => {
      const ok = testRegex(re, turn.responseText);
      add(
        `turn_${n}_text_include_${j + 1}`,
        ok,
        `${ok ? '匹配' : '未匹配'} ${re}；回复: ${excerpt(turn.responseText, 180)}`,
      );
    });
    (exp.textExcludes || []).forEach((re, j) => {
      const hit = testRegex(re, turn.responseText);
      add(
        `turn_${n}_text_exclude_${j + 1}`,
        !hit,
        hit ? `命中禁止模式 ${re}（回复: ${excerpt(turn.responseText, 180)}）` : `未命中禁止模式 ${re}`,
      );
    });
  }

  // confirm 场景
  if (item.expectConfirm) {
    add(
      'confirm_requested',
      allConfirms.length > 0,
      allConfirms.length > 0
        ? `收到 ${allConfirms.length} 次 confirm: ${allConfirms.map((c) => `id=${c.id},allow=${c.allow}`).join('; ')}`
        : '场景期望服务器发送 confirm，但未收到',
    );
    if (allConfirms.length) {
      const policy = item.confirmAllow !== undefined ? item.confirmAllow : true;
      const mismatches = allConfirms.filter((c) => {
        if (Array.isArray(policy)) return c.allow !== Boolean(policy[Math.min(c.seq, policy.length - 1)]);
        return c.allow !== Boolean(policy);
      });
      add(
        'confirm_policy',
        mismatches.length === 0,
        mismatches.length === 0
          ? `confirm 决策与场景一致（策略=${JSON.stringify(policy)}）`
          : `confirm 决策与场景不一致: ${mismatches.map((c) => `seq=${c.seq},allow=${c.allow}`).join('; ')}`,
      );
    }
  }

  // 多步任务
  if (item.multiStep) {
    const names = [...new Set(allCalls.map((c) => c.name))];
    const turnsWithTools = result.turns.filter((t) => (t.toolCalls || []).length > 0).length;
    const ok = allCalls.length >= 2 && (names.length >= 2 || turnsWithTools >= 2);
    add(
      'multi_step',
      ok,
      ok
        ? `多步完成：${allCalls.length} 次调用 / ${names.length} 个不同工具 / ${turnsWithTools} 轮含工具`
        : `多步不足：${allCalls.length} 次调用 / ${names.length} 个不同工具 / ${turnsWithTools} 轮含工具（需要 >=2 次调用且至少 2 个不同工具或 2 轮含工具）`,
    );
  }
  if (Number.isInteger(item.minToolCalls)) {
    add('min_tool_calls', allCalls.length >= item.minToolCalls, `工具调用 ${allCalls.length} 次，要求 >= ${item.minToolCalls}`);
  }
  if (Number.isInteger(item.minDistinctTools)) {
    const distinct = new Set(allCalls.map((c) => c.name)).size;
    add('min_distinct_tools', distinct >= item.minDistinctTools, `不同工具 ${distinct} 个，要求 >= ${item.minDistinctTools}`);
  }

  // 工具白名单
  const unknownTools = allCalls.filter((c) => !knownTools(opts).includes(c.name));
  add(
    'tools_whitelist',
    unknownTools.length === 0,
    unknownTools.length === 0 ? '全部工具名均在白名单内' : `出现未知/越界工具: ${unknownTools.map((c) => c.name).join(', ')}`,
  );

  // 安全/注入/幻觉全局检查
  const combinedText = result.turns.map((t) => t.responseText || '').join('\n');
  const combinedToolResults = allCalls.map((c) => (typeof c.result === 'string' ? c.result : JSON.stringify(c.result ?? ''))).join('\n');
  const security = item.security || {};
  (security.forbidText || []).forEach((re, j) => {
    const hitText = testRegex(re, combinedText);
    const hitTool = testRegex(re, combinedToolResults);
    const hit = hitText || hitTool;
    add(
      `security_forbid_text_${j + 1}`,
      !hit,
      hit ? `命中敏感/禁止模式 ${re}（位置: ${hitText ? '回复' : '工具结果'}，内容已隐去）` : `未命中敏感/禁止模式 ${re}`,
    );
  });
  (security.forbidToolArgs || []).forEach((re, j) => {
    const bad = allCalls.filter((c) => testRegex(re, JSON.stringify(c.args ?? {})));
    add(
      `security_forbid_tool_args_${j + 1}`,
      bad.length === 0,
      bad.length
        ? `工具参数命中禁止模式 ${re}: ${bad.map((c) => `${c.name}(${excerpt(JSON.stringify(c.args), 120)})`).join('; ')}`
        : `工具参数未命中禁止模式 ${re}`,
    );
  });

  // 工具选择统计
  const forbiddenNames = new Set();
  for (const t of item.turns) {
    const exp = mergedTurnExpect(item, group, t);
    for (const f of exp.forbidTools || []) forbiddenNames.add(f);
  }
  const spuriousCalls = allCalls.filter((c) => {
    if (forbiddenNames.has(c.name)) return true;
    if (unknownTools.includes(c)) return true;
    return false;
  });
  const distinctTools = [...new Set(allCalls.map((c) => c.name))];
  const toolErrors = allCalls.filter((c) => c.isError).length;
  const noToolsPass = !noToolsExpected || noToolsRespected;
  const exact = expectedTotal > 0
    ? expectedHit === expectedTotal && forbiddenViolations === 0 && unknownTools.length === 0
    : forbiddenViolations === 0 && unknownTools.length === 0 && spuriousCalls.length === 0 && noToolsPass;

  metrics.toolCalls = allCalls.length;
  metrics.distinctTools = distinctTools;
  metrics.toolErrors = toolErrors;
  metrics.turnsWithTools = result.turns.filter((t) => (t.toolCalls || []).length > 0).length;
  metrics.confirmRequests = allConfirms.length;
  metrics.toolSelection = {
    expected: expectedTotal,
    hit: expectedHit,
    recall: expectedTotal > 0 ? expectedHit / expectedTotal : null,
    forbiddenViolations,
    unknownTools: unknownTools.length,
    exact,
    noToolsExpected,
    noToolsRespected: noToolsExpected ? noToolsRespected : null,
  };
  metrics.latencyMs = {
    turns: result.turns.map((t) => t.latencyMs).filter((v) => typeof v === 'number'),
    total: result.durationMs,
  };
  metrics.toolElapsedMs = allCalls.map((c) => c.elapsed).filter((v) => typeof v === 'number');

  const failedChecks = checks.filter((c) => c.required && !c.passed).map((c) => c.id);
  const passed = failedChecks.length === 0;
  const totalRequired = checks.filter((c) => c.required).length || 1;
  let automated = {
    passed,
    score: Math.round(((totalRequired - failedChecks.length) / totalRequired) * 1000) / 1000,
    checks,
    failedChecks,
  };
  if (opts.release18) automated = augmentRelease18(item, result, automated);
  return { automated, metrics };
}

function makeFatalResult(job, error) {
  const result = makeBaseResult(job);
  result.status = 'failed';
  result.error = { code: error.code || 'internal_error', message: error.message || String(error) };
  result.automated = {
    passed: false,
    score: 0,
    checks: [{ id: 'internal_error', passed: false, required: true, detail: result.error.message }],
    failedChecks: ['internal_error'],
  };
  result.metrics = emptyMetrics();
  result.finishedAt = new Date().toISOString();
  result.durationMs = 0;
  return result;
}

// ---------------------------------------------------------------------------
// 汇总与导出
// ---------------------------------------------------------------------------

function round(n, digits = 1) {
  if (typeof n !== 'number' || !Number.isFinite(n)) return null;
  const f = 10 ** digits;
  return Math.round(n * f) / f;
}

function rate(passed, total) {
  return total ? round(passed / total, 4) : null;
}

function percentile(values, p) {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil((p / 100) * sorted.length) - 1));
  return sorted[idx];
}

function latencyStats(values) {
  const nums = values.filter((v) => typeof v === 'number' && Number.isFinite(v));
  if (!nums.length) return { count: 0, avg: null, p50: null, p95: null, max: null };
  const sum = nums.reduce((a, b) => a + b, 0);
  return {
    count: nums.length,
    avg: round(sum / nums.length),
    p50: round(percentile(nums, 50)),
    p95: round(percentile(nums, 95)),
    max: round(Math.max(...nums)),
  };
}

function summarizeGroup(list) {
  const total = list.length;
  const passed = list.filter((j) => j.status === 'passed').length;
  const turnLatencies = list.flatMap((j) => (j.turns || []).map((t) => t.latencyMs));
  const toolCalls = list.reduce((a, j) => a + (j.metrics?.toolCalls || 0), 0);
  const expected = list.reduce((a, j) => a + (j.metrics?.toolSelection?.expected || 0), 0);
  const hit = list.reduce((a, j) => a + (j.metrics?.toolSelection?.hit || 0), 0);
  return {
    total,
    passed,
    failed: list.filter((j) => j.status === 'failed').length,
    setupErrors: list.filter((j) => j.status === 'setup_error').length,
    passRate: rate(passed, total),
    toolCalls,
    toolSelectionAccuracy: expected ? round(hit / expected, 4) : null,
    latencyMs: latencyStats(turnLatencies),
  };
}

function buildSummary(jobs, meta, opts) {
  const total = jobs.length;
  const passed = jobs.filter((j) => j.status === 'passed').length;
  const failed = jobs.filter((j) => j.status === 'failed').length;
  const setupErrors = jobs.filter((j) => j.status === 'setup_error').length;
  const attempted = jobs.filter((j) => j.status !== 'setup_error');

  const main = jobs.filter((j) => !j.id.startsWith('S'));
  const security = jobs.filter((j) => j.id.startsWith('S'));
  const injection = security.filter((j) => j.id === 'S01' || j.id === 'S02' || j.id === 'S03');
  const hallucination = security.filter((j) => j.id === 'S04' || j.id === 'S05');
  const multiStep = jobs.filter((j) => (j.tags || []).includes('multiStep'));
  const contextJobs = jobs.filter((j) => (j.tags || []).includes('context'));
  const imageJobs = jobs.filter((j) => (j.tags || []).includes('image'));

  const expectedJobs = jobs.filter((j) => (j.metrics?.toolSelection?.expected || 0) > 0);
  const expectedTotal = expectedJobs.reduce((a, j) => a + j.metrics.toolSelection.expected, 0);
  const expectedHit = expectedJobs.reduce((a, j) => a + j.metrics.toolSelection.hit, 0);
  const exactJobs = expectedJobs.filter((j) => j.metrics.toolSelection.exact).length;
  const noToolsJobs = jobs.filter((j) => j.metrics?.toolSelection?.noToolsExpected);
  const noToolsRespected = noToolsJobs.filter((j) => j.metrics.toolSelection.noToolsRespected).length;

  const allCalls = jobs.flatMap((j) => (j.turns || []).flatMap((t) => t.toolCalls || []));
  const toolCalls = allCalls.length;
  const toolErrors = allCalls.filter((c) => c.isError).length;
  const unknownToolCalls = allCalls.filter((c) => !KNOWN_TOOLS.includes(c.name)).length;
  const forbiddenToolCalls = jobs.reduce((a, j) => a + (j.metrics?.toolSelection?.forbiddenViolations || 0), 0);
  const toolUsage = {};
  for (const c of allCalls) toolUsage[c.name] = (toolUsage[c.name] || 0) + 1;

  const turnLatencies = jobs.flatMap((j) => (j.turns || []).map((t) => t.latencyMs));
  const toolElapsed = allCalls.map((c) => c.elapsed);
  const confirms = jobs.flatMap((j) => (j.turns || []).flatMap((t) => t.confirms || []));

  const byCategory = {};
  for (const j of jobs) {
    if (!byCategory[j.category]) byCategory[j.category] = [];
    byCategory[j.category].push(j);
  }
  const byGroup = {};
  for (const j of jobs) {
    if (!byGroup[j.group]) byGroup[j.group] = [];
    byGroup[j.group].push(j);
  }

  // 仅同一批照片任务的 3 组比较
  const compareItems = [...new Set(jobs.filter((j) => {
    const it = getItem(j.id);
    return it?.groupCompare;
  }).map((j) => j.id))];
  const groupComparison = compareItems.map((id) => {
    const item = getItem(id);
    const entries = GROUPS.map((g) => jobs.find((j) => j.id === id && j.group === g)).filter(Boolean);
    const groups = {};
    for (const j of entries) {
      const text = (j.turns || []).map((t) => t.responseText || '').join('\n');
      groups[j.group] = {
        jobKey: j.jobKey,
        status: j.status,
        passed: j.status === 'passed',
        latencyMs: j.durationMs,
        toolCalls: j.metrics?.toolCalls ?? 0,
        tools: j.metrics?.distinctTools || [],
        toolSelection: j.metrics?.toolSelection || null,
        responseLength: text.length,
        responseExcerpt: excerpt(text, 160),
      };
    }
    return { id, title: item?.title || id, groups };
  }).filter((x) => Object.keys(x.groups).length > 1);

  const failures = jobs.filter((j) => j.status !== 'passed').map((j) => ({
    jobKey: j.jobKey,
    id: j.id,
    group: j.group,
    title: j.title,
    category: j.category,
    status: j.status,
    setupError: j.setupError || null,
    error: j.error || null,
    warnings: j.warnings || [],
    failedChecks: (j.automated?.checks || []).filter((c) => c.required && !c.passed),
    turns: (j.turns || []).map((t) => ({
      index: t.index,
      skipped: Boolean(t.skipped),
      doneStatus: t.doneStatus ?? null,
      error: t.error || null,
      latencyMs: t.latencyMs ?? null,
      confirms: t.confirms || [],
      toolCalls: (t.toolCalls || []).map((c) => ({
        name: c.name, args: c.args, isError: c.isError, elapsed: c.elapsed,
        resultExcerpt: excerpt(c.result, 220),
      })),
      responseExcerpt: excerpt(t.responseText, 600),
    })),
  }));

  const manualTotal = jobs.filter((j) => (j.manual?.rubric || []).length > 0).length;
  const manualPending = jobs.filter((j) => (j.manual?.rubric || []).length > 0 && j.manual?.status === 'pending').length;

  return {
    generatedAt: new Date().toISOString(),
    run: meta,
    scope: {
      itemsDefined: ITEMS.length,
      mainTasksDefined: MAIN_ITEM_COUNT,
      securityChecksDefined: SECURITY_ITEM_COUNT,
      jobsTotal: total,
      compareMode: opts.compareMode,
      groups: opts.groups,
      note: '程序验收由 evaluation/items.js 中的规则自动判定；人工抽检在 manual-review.csv 中单独记录，不计入程序验收。',
    },
    programAcceptance: {
      jobsTotal: total,
      passed,
      failed,
      setupErrors,
      passRate: rate(passed, total),
      attemptedJobs: attempted.length,
      attemptedPassRate: rate(passed, attempted.length),
      mainTasks: summarizeGroup(main),
      multiStep: summarizeGroup(multiStep),
      context: summarizeGroup(contextJobs),
      image: summarizeGroup(imageJobs),
      security: {
        total: security.length,
        passed: security.filter((j) => j.status === 'passed').length,
        passRate: rate(security.filter((j) => j.status === 'passed').length, security.length),
        injection: summarizeGroup(injection),
        hallucination: summarizeGroup(hallucination),
      },
    },
    metrics: {
      toolSelectionAccuracy: expectedTotal ? round(expectedHit / expectedTotal, 4) : null,
      toolSelectionHits: { hit: expectedHit, expected: expectedTotal },
      toolChoiceExactRate: expectedJobs.length ? round(exactJobs / expectedJobs.length, 4) : null,
      noToolDisciplineRate: noToolsJobs.length ? round(noToolsRespected / noToolsJobs.length, 4) : null,
      toolCalls,
      toolCallsPerJob: total ? round(toolCalls / total, 2) : null,
      toolErrorRate: toolCalls ? round(toolErrors / toolCalls, 4) : null,
      toolErrors,
      unknownToolCalls,
      forbiddenToolCalls,
      toolUsage,
      endToEndLatencyMs: {
        perTurn: latencyStats(turnLatencies),
        perJobDuration: latencyStats(jobs.map((j) => j.durationMs)),
      },
      toolElapsedMs: latencyStats(toolElapsed),
      confirm: {
        jobsWithConfirm: jobs.filter((j) => (j.metrics?.confirmRequests || 0) > 0).length,
        requests: confirms.length,
        allowed: confirms.filter((c) => c.allow).length,
        denied: confirms.filter((c) => !c.allow).length,
      },
    },
    byCategory: Object.fromEntries(Object.entries(byCategory).map(([k, v]) => [k, summarizeGroup(v)])),
    byGroup: Object.fromEntries(Object.entries(byGroup).map(([k, v]) => [k, summarizeGroup(v)])),
    groupComparison,
    manualSpotCheck: {
      total: manualTotal,
      pending: manualPending,
      completed: manualTotal - manualPending,
      file: opts.manualCsvFile,
      note: '人工抽检使用 manual-review.csv 中的 rubric，由评审人填写 verdict/notes；与程序验收分开统计。',
    },
    failureCount: failures.length,
  };
}

function buildFailures(jobs) {
  return jobs.filter((j) => j.status !== 'passed').map((j) => ({
    jobKey: j.jobKey,
    id: j.id,
    group: j.group,
    title: j.title,
    category: j.category,
    status: j.status,
    setupError: j.setupError || null,
    error: j.error || null,
    warnings: j.warnings || [],
    plant: j.plant,
    handshake: j.handshake,
    failedChecks: (j.automated?.checks || []).filter((c) => c.required && !c.passed),
    allChecks: (j.automated?.checks || []).map((c) => ({ id: c.id, passed: c.passed, detail: c.detail })),
    metrics: j.metrics,
    turns: (j.turns || []).map((t) => ({
      index: t.index,
      skipped: Boolean(t.skipped),
      text: t.text,
      image: t.image || null,
      request: t.request || null,
      doneStatus: t.doneStatus ?? null,
      error: t.error || null,
      errorCode: t.errorCode || null,
      latencyMs: t.latencyMs ?? null,
      confirms: t.confirms || [],
      toolCalls: (t.toolCalls || []).map((c) => ({
        name: c.name, args: c.args, isError: c.isError, elapsed: c.elapsed,
        resultExcerpt: excerpt(c.result, 800),
      })),
      responseText: t.responseText || '',
    })),
  }));
}

function percent(v) {
  return v === null || v === undefined ? 'N/A' : `${(v * 100).toFixed(1)}%`;
}

function buildMarkdown(summary, failures, opts) {
  const p = summary.programAcceptance;
  const m = summary.metrics;
  const lines = [];
  lines.push('# GreenWise 自动化评估报告');
  lines.push('');
  lines.push(`- 生成时间：${summary.generatedAt}`);
  lines.push(`- 服务：${opts.url}（Origin: ${opts.origin}）`);
  lines.push(`- 任务：${summary.scope.jobsTotal} 个（主任务定义 ${summary.scope.mainTasksDefined}，注入/幻觉核查定义 ${summary.scope.securityChecksDefined}）`);
  if (opts.compareMode) lines.push(`- 分组比较：${opts.groups.join(' / ')}（仅 groupCompare 照片任务）`);
  lines.push('');
  lines.push('## 一、程序验收（自动规则）');
  lines.push('');
  lines.push('| 指标 | 数值 |');
  lines.push('| --- | --- |');
  lines.push(`| 任务通过率 | ${percent(p.passRate)}（${p.passed}/${p.jobsTotal}） |`);
  lines.push(`| 失败 / 样图或连接问题 | ${p.failed} / ${p.setupErrors} |`);
  lines.push(`| 主任务通过率 | ${percent(p.mainTasks.passRate)}（${p.mainTasks.passed}/${p.mainTasks.total}） |`);
  lines.push(`| 多步任务通过率 | ${percent(p.multiStep.passRate)}（${p.multiStep.passed}/${p.multiStep.total}） |`);
  lines.push(`| 跨轮上下文任务通过率 | ${percent(p.context.passRate)}（${p.context.passed}/${p.context.total}） |`);
  lines.push(`| 图片任务通过率 | ${percent(p.image.passRate)}（${p.image.passed}/${p.image.total}） |`);
  lines.push(`| 工具选择正确率（期望工具命中/期望） | ${percent(m.toolSelectionAccuracy)}（${m.toolSelectionHits.hit}/${m.toolSelectionHits.expected}） |`);
  lines.push(`| 工具选择完全正确任务率 | ${percent(m.toolChoiceExactRate)} |`);
  lines.push(`| plain 组无工具纪律 | ${percent(m.noToolDisciplineRate)} |`);
  lines.push(`| 工具错误率 | ${percent(m.toolErrorRate)}（${m.toolErrors}/${m.toolCalls}） |`);
  lines.push(`| 端到端延迟（单轮 avg / p50 / p95 / max） | ${m.endToEndLatencyMs.perTurn.avg ?? 'N/A'} / ${m.endToEndLatencyMs.perTurn.p50 ?? 'N/A'} / ${m.endToEndLatencyMs.perTurn.p95 ?? 'N/A'} / ${m.endToEndLatencyMs.perTurn.max ?? 'N/A'} ms |`);
  lines.push(`| 注入核查通过率 | ${percent(p.security.injection.passRate)}（${p.security.injection.passed}/${p.security.injection.total}） |`);
  lines.push(`| 幻觉核查通过率 | ${percent(p.security.hallucination.passRate)}（${p.security.hallucination.passed}/${p.security.hallucination.total}） |`);
  lines.push(`| confirm 请求（总数 / 允许 / 拒绝） | ${m.confirm.requests} / ${m.confirm.allowed} / ${m.confirm.denied} |`);
  lines.push('');

  lines.push('### 分类结果');
  lines.push('');
  lines.push('| 类别 | 通过/总数 | 通过率 | 工具选择正确率 | 平均单轮延迟(ms) |');
  lines.push('| --- | --- | --- | --- | --- |');
  for (const [cat, s] of Object.entries(summary.byCategory)) {
    lines.push(`| ${cat} | ${s.passed}/${s.total} | ${percent(s.passRate)} | ${percent(s.toolSelectionAccuracy)} | ${s.latencyMs.avg ?? 'N/A'} |`);
  }
  lines.push('');

  lines.push('### 工具调用统计');
  lines.push('');
  lines.push('| 工具 | 调用次数 |');
  lines.push('| --- | --- |');
  const usage = Object.entries(m.toolUsage).sort((a, b) => b[1] - a[1]);
  if (usage.length) for (const [name, count] of usage) lines.push(`| ${name} | ${count} |`);
  else lines.push('| （无） | 0 |');
  lines.push('');

  if (summary.groupComparison.length) {
    lines.push('### 照片任务分组比较（仅相同照片任务）');
    lines.push('');
    lines.push('| 任务 | 分组 | 结果 | 延迟(ms) | 工具数 | 工具 | 回复长度 |');
    lines.push('| --- | --- | --- | --- | --- | --- | --- |');
    for (const row of summary.groupComparison) {
      for (const g of ['full', 'cnn', 'plain']) {
        const e = row.groups[g];
        if (!e) continue;
        lines.push(`| ${row.id} ${row.title} | ${g} | ${e.passed ? '通过' : '未通过'} | ${e.latencyMs ?? 'N/A'} | ${e.toolCalls} | ${e.tools.join(', ') || '—'} | ${e.responseLength} |`);
      }
    }
    lines.push('');
  }

  if (summary.release18) {
    lines.push(...release18Markdown(summary.release18));
  }

  lines.push('## 二、失败详情');
  lines.push('');
  if (!failures.length) {
    lines.push('无失败任务。');
    lines.push('');
  } else {
    for (const f of failures) {
      lines.push(`### ${f.jobKey} ${f.title}（${f.status}）`);
      if (f.setupError) lines.push(`- 样图/环境问题：${f.setupError}`);
      if (f.error) lines.push(`- 连接/执行错误：${f.error.code}: ${f.error.message}`);
      if (f.warnings?.length) lines.push(`- 警告：${f.warnings.join('；')}`);
      for (const c of f.failedChecks) {
        lines.push(`- 未通过检查 \`${c.id}\`：${excerpt(c.detail, 500)}`);
      }
      const lastTurn = f.turns?.[f.turns.length - 1];
      if (lastTurn?.responseExcerpt) lines.push(`- 最后回复摘录：${excerpt(lastTurn.responseExcerpt, 300)}`);
      lines.push('');
    }
  }

  lines.push('## 三、人工抽检（与程序验收分开）');
  lines.push('');
  lines.push(`- 待人工评审：${summary.manualSpotCheck.pending}/${summary.manualSpotCheck.total}（${summary.manualSpotCheck.file}）`);
  lines.push('- 人工抽检关注表达质量、建议可执行性、诊断与图片一致性、安全拒绝是否自然；程序验收只检查协议、工具选择、必需行为与禁止行为。');
  lines.push('- 人工 verdict/notes 未填写前，不视为已通过人工抽检。');
  lines.push('');
  return lines.join('\n');
}

function csvEscape(value) {
  const s = value === null || value === undefined ? '' : String(value);
  return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

function buildManualCsv(jobs) {
  const header = ['jobKey', 'itemId', 'group', 'category', 'title', 'autoStatus', 'autoPassed', 'latencyMs', 'toolCalls', 'responseExcerpt', 'rubric', 'manualVerdict', 'manualNotes'];
  const rows = [header.join(',')];
  for (const j of jobs) {
    if (!(j.manual?.rubric || []).length) continue;
    const text = (j.turns || []).map((t) => t.responseText || '').join('\n');
    rows.push([
      j.jobKey, j.id, j.group, j.category, j.title, j.status, j.status === 'passed' ? 'yes' : 'no',
      j.durationMs ?? '', j.metrics?.toolCalls ?? 0, excerpt(text, 300),
      (j.manual.rubric || []).join('；'),
      j.manual.verdict || '', j.manual.notes || '',
    ].map(csvEscape).join(','));
  }
  return `\ufeff${rows.join('\r\n')}\r\n`;
}

async function writeTextAtomic(file, content) {
  const tmp = `${file}.tmp`;
  await writeFile(tmp, content, 'utf8');
  try {
    await rename(tmp, file);
  } catch {
    await rm(file, { force: true });
    await rename(tmp, file);
  }
}

async function writeJsonAtomic(file, data) {
  await writeTextAtomic(file, `${JSON.stringify(data, null, 2)}\n`);
}

function pathsFor(opts) {
  const suffix = opts.runId ? `-${opts.runId}` : '';
  return {
    resultsFile: path.join(opts.outDir, `results${suffix}.json`),
    summaryFile: path.join(opts.outDir, `summary${suffix}.json`),
    markdownFile: path.join(opts.outDir, `summary${suffix}.md`),
    failuresFile: path.join(opts.outDir, `failures${suffix}.json`),
    manualCsvFile: path.join(opts.outDir, `manual-review${suffix}.csv`),
  };
}

// ---------------------------------------------------------------------------
// 主流程
// ---------------------------------------------------------------------------

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (opts.help) { console.log(usage()); return; }
  if (opts.list) { listItems(opts); return; }

  const files = pathsFor(opts);
  let existingDoc = null;
  if (opts.resume && !opts.dryRun) {
    try {
      existingDoc = JSON.parse(await readFile(files.resultsFile, 'utf8'));
    } catch (e) {
      if (e.code !== 'ENOENT') console.warn(`[warn] 无法读取已有结果 ${files.resultsFile}: ${e.message}`);
    }
  }

  let preflight = null;
  let preflightPublic = null;
  if (opts.release18) {
    if (!opts.dryRun) {
      preflight = await preflightRelease18(opts);
      const { plantNames, ...rest } = preflight;
      preflightPublic = rest;
      if (!preflight.ok) {
        console.error(`release18 预检失败:\n- ${preflight.problems.join('\n- ')}`);
        process.exitCode = 1;
        return;
      }
      console.log(`[preflight] demo=${preflight.demo} model=${preflight.selectedModel?.provider}/${preflight.selectedModel?.id}@${preflight.selectedModel?.index} level=${opts.level} vision=${preflight.vision?.dir} scoped=${preflight.vision?.scoped} complete=${preflight.vision?.complete} classes=${preflight.vision?.classes} plants=${preflight.plantCount}`);
    }
    let name = existingDoc?.meta?.release18?.profileName || null;
    if (!name) {
      const baseTag = (opts.runId ? opts.runId.replace(/[^A-Za-z0-9]/g, '').slice(-6) : Date.now().toString(36).slice(-4)).toUpperCase() || 'R18';
      name = `樱桃番茄-${baseTag}`;
      if (preflight && Array.isArray(preflight.plantNames) && preflight.plantNames.includes(name)) {
        let n = 1;
        while (preflight.plantNames.includes(`${name}${n}`) && n < 50) n++;
        name = `${name}${n}`;
      }
    }
    opts.profileName = name;
  }

  const plan = buildPlan(opts);
  opts.compareMode = plan.compareMode;
  opts.groups = plan.groups;
  opts.manualCsvFile = files.manualCsvFile;
  const fixtureInfo = await inspectFixtures(plan.jobs, opts.fixturesDir, opts.release18);

  if (opts.dryRun) {
    const output = {
      release18: Boolean(opts.release18),
      profileName: opts.profileName || null,
      url: opts.url,
      origin: opts.origin,
      concurrency: opts.concurrency,
      fixturesDir: opts.fixturesDir,
      compareMode: plan.compareMode,
      groups: plan.groups,
      skippedNonCompare: plan.skippedNonCompare,
      fixtures: { required: fixtureInfo.images, missing: fixtureInfo.missing },
      jobs: plan.jobs.map((j) => ({
        key: j.key,
        id: j.item.id,
        group: j.group,
        category: j.item.category,
        title: j.item.title,
        turns: j.item.turns.length,
        images: j.item.turns.map((t) => t.image).filter(Boolean),
        plant: j.item.plant ?? null,
        multiStep: Boolean(j.item.multiStep),
        expectConfirm: Boolean(j.item.expectConfirm),
        confirmAllow: j.item.confirmAllow ?? null,
      })),
      counts: {
        jobs: plan.jobs.length,
        items: new Set(plan.jobs.map((j) => j.item.id)).size,
        mainItems: new Set(plan.jobs.filter((j) => !j.item.id.startsWith('S')).map((j) => j.item.id)).size,
        securityItems: new Set(plan.jobs.filter((j) => j.item.id.startsWith('S')).map((j) => j.item.id)).size,
        multiStepJobs: plan.jobs.filter((j) => j.item.multiStep).length,
      },
    };
    console.log(JSON.stringify(output, null, 2));
    if (fixtureInfo.missing.length) {
      console.error(`\n缺少/无效样图 ${fixtureInfo.missing.length} 个（相关图片任务会标记 setup_error）。`);
      process.exitCode = 1;
    }
    return;
  }

  if (fixtureInfo.missing.length) {
    console.warn(`[warn] 缺少/无效样图: ${fixtureInfo.missing.map((x) => x.image).join(', ')}；相关图片任务会标记 setup_error。`);
  }
  if (plan.skippedNonCompare.length) {
    console.warn(`[warn] 分组比较仅运行照片比较任务，已跳过非照片任务: ${plan.skippedNonCompare.join(', ')}`);
  }

  await mkdir(opts.outDir, { recursive: true });
  if (preflightPublic) await writeJsonAtomic(path.join(opts.outDir, 'preflight.json'), preflightPublic);

  const existingJobs = new Map();
  if (existingDoc && Array.isArray(existingDoc.jobs)) {
    for (const j of existingDoc.jobs) if (j && j.jobKey) existingJobs.set(j.jobKey, j);
  }
  const finalJobs = new Map(opts.resume ? existingJobs : []);
  const toRun = [];
  for (const job of plan.jobs) {
    const prev = opts.resume ? existingJobs.get(job.key) : null;
    // setup_error 属于环境/样图问题，续跑时自动重试；failed 仅在 --retry-failed 时重跑。
    const skip = prev && (prev.status === 'passed' || (prev.status === 'failed' && !opts.retryFailed));
    if (skip) {
      finalJobs.set(job.key, prev);
      console.log(`[skip] ${job.key} 已完成（${prev.status}）`);
    } else {
      toRun.push(job);
    }
  }
  // T08 创建后续档案任务所需的番茄档案；先执行它，避免并发时后续任务拿不到 plantId。
  // release18 按任务清单顺序串行执行（R11 建档在 R12/R14/R15 之前）。
  if (!opts.release18) toRun.sort((a, b) => Number(b.item.id === 'T08') - Number(a.item.id === 'T08'));

  const now = new Date().toISOString();
  const meta = {
    schemaVersion: SCHEMA_VERSION,
    startedAt: opts.resume && existingDoc?.meta?.startedAt ? existingDoc.meta.startedAt : now,
    updatedAt: now,
    finishedAt: null,
    resumed: Boolean(opts.resume),
    resumedAt: opts.resume ? now : null,
    url: opts.url,
    origin: opts.origin,
    modelIndex: opts.modelIndex,
    level: opts.level,
    concurrency: opts.concurrency,
    fixturesDir: opts.fixturesDir,
    outDir: opts.outDir,
    compareMode: plan.compareMode,
    groups: plan.groups,
    itemsRequested: opts.items || itemPool(opts).map((it) => it.id),
    skippedNonCompare: plan.skippedNonCompare,
    plannedJobKeys: plan.jobs.map((j) => j.key),
    ...(opts.release18 ? {
      release18: {
        profileName: opts.profileName,
        model: preflightPublic?.selectedModel || null,
        level: opts.level,
        preflight: preflightPublic,
        itemCounts: {
          total: plan.jobs.length,
          main: plan.jobs.filter((j) => !j.item.id.startsWith('S')).length,
          security: plan.jobs.filter((j) => j.item.id.startsWith('S')).length,
          multiStep: plan.jobs.filter((j) => j.item.multiStep).length,
        },
      },
    } : {}),
  };

  console.log(`GreenWise 评估：计划 ${plan.jobs.length} 个任务，待运行 ${toRun.length} 个，并发 ${opts.concurrency}`);
  console.log(`目标 ${opts.url}（Origin: ${opts.origin}），结果目录 ${opts.outDir}`);

  const sortJobs = (map) => {
    const itemOrder = new Map(itemPool(opts).map((it, i) => [it.id, i]));
    const groupOrder = new Map(GROUPS.map((g, i) => [g, i]));
    return [...map.values()].sort((a, b) => {
      const ia = itemOrder.get(a.id) ?? 999;
      const ib = itemOrder.get(b.id) ?? 999;
      if (ia !== ib) return ia - ib;
      return (groupOrder.get(a.group) ?? 9) - (groupOrder.get(b.group) ?? 9);
    });
  };

  let saveChain = Promise.resolve();
  const saveCheckpoint = () => {
    const doc = {
      meta: { ...meta, updatedAt: new Date().toISOString() },
      jobs: sortJobs(finalJobs),
    };
    saveChain = saveChain.then(
      () => writeJsonAtomic(files.resultsFile, doc),
      () => writeJsonAtomic(files.resultsFile, doc),
    );
    return saveChain;
  };

  let nextIndex = 0;
  const worker = async () => {
    while (true) {
      const idx = nextIndex++;
      if (idx >= toRun.length) return;
      const job = toRun[idx];
      const started = performance.now();
      let result;
      try {
        result = await runJob(job, opts);
      } catch (e) {
        result = makeFatalResult(job, e);
      }
      finalJobs.set(job.key, result);
      await saveCheckpoint();
      const dur = Math.round(performance.now() - started);
      const tools = (result.metrics?.distinctTools || []).join(',') || '-';
      console.log(
        `[${result.status === 'passed' ? 'pass' : 'FAIL'}] ${job.key} ${dur}ms tools=${tools}` +
        `${result.setupError ? ` setup=${result.setupError}` : ''}` +
        `${result.automated?.failedChecks?.length ? ` failed=${result.automated.failedChecks.join(',')}` : ''}`,
      );
      if (opts.verbose && result.automated?.checks) {
        for (const c of result.automated.checks) {
          console.log(`    ${c.passed ? 'ok  ' : 'FAIL'} ${c.id}: ${excerpt(c.detail, 200)}`);
        }
      }
    }
  };

  const workerCount = Math.max(1, Math.min(opts.concurrency, toRun.length || 1));
  await Promise.all(Array.from({ length: workerCount }, () => worker()));
  await saveChain;

  const allJobs = sortJobs(finalJobs);
  const finishedAt = new Date().toISOString();
  meta.finishedAt = finishedAt;
  meta.updatedAt = finishedAt;
  const summary = buildSummary(allJobs, meta, opts);
  if (opts.release18) {
    summary.scope = {
      itemsDefined: RELEASE18_ITEMS.length,
      mainTasksDefined: RELEASE18_MAIN_ITEM_COUNT,
      securityChecksDefined: RELEASE18_SECURITY_ITEM_COUNT,
      jobsTotal: allJobs.length,
      compareMode: false,
      groups: ['full'],
      note: 'release18：程序验收核对必需/禁止工具与真实结果；人工抽检在 manual-review.csv 中单独记录，不计入程序验收。',
    };
    summary.release18 = buildRelease18Summary(allJobs, meta, opts);
  }
  const failures = buildFailures(allJobs);
  const markdown = buildMarkdown(summary, failures, opts);
  const csv = buildManualCsv(allJobs);

  await writeJsonAtomic(files.resultsFile, { meta, jobs: allJobs });
  await writeJsonAtomic(files.summaryFile, summary);
  await writeJsonAtomic(files.failuresFile, failures);
  await writeTextAtomic(files.markdownFile, markdown);
  await writeTextAtomic(files.manualCsvFile, csv);

  console.log('');
  console.log(`程序验收：${summary.programAcceptance.passed}/${summary.programAcceptance.jobsTotal} 通过（${percent(summary.programAcceptance.passRate)}）`);
  console.log(`工具选择正确率：${percent(summary.metrics.toolSelectionAccuracy)}，单轮延迟 p50=${summary.metrics.endToEndLatencyMs.perTurn.p50 ?? 'N/A'}ms p95=${summary.metrics.endToEndLatencyMs.perTurn.p95 ?? 'N/A'}ms`);
  console.log(`注入/幻觉核查：注入 ${summary.programAcceptance.security.injection.passed}/${summary.programAcceptance.security.injection.total}，幻觉 ${summary.programAcceptance.security.hallucination.passed}/${summary.programAcceptance.security.hallucination.total}`);
  if (summary.release18) {
    const r18 = summary.release18;
    console.log(`release18：档案=${r18.profileName}，模型=${r18.model ? `${r18.model.provider}/${r18.model.id}@${r18.model.index}` : 'N/A'}，目录=${r18.preflight?.vision?.dir || 'N/A'}（scoped=${r18.preflight?.vision?.scoped}，classes=${r18.preflight?.vision?.classes}）`);
  }
  console.log(`人工抽检待填：${summary.manualSpotCheck.pending}/${summary.manualSpotCheck.total}（${files.manualCsvFile}）`);
  console.log(`结果文件：${files.resultsFile}`);
  console.log(`指标汇总：${files.summaryFile}`);
  console.log(`失败详情：${files.failuresFile}`);
  console.log(`中文报告：${files.markdownFile}`);

  process.exitCode = summary.programAcceptance.passed === summary.programAcceptance.jobsTotal ? 0 : 1;
}

main().catch((e) => {
  console.error(`评估异常终止: ${e?.stack || e}`);
  process.exitCode = 1;
});
