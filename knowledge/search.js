// GreenWise 知识库混合检索：中文 BM25 + BGE-small-zh 语义向量。
//
// 检索流程：
//   1) BM25：CJK 连续串取“单字 + 相邻二元组”，英文数字按词切分，查询做同义词扩展；
//   2) 语义向量：优先读取 artifacts/knowledge/doc-vectors.json（由 knowledge/build.js
//      调用 knowledge/embed.py 生成，模型为项目 .cache/bge-small-zh 下的
//      BAAI/bge-small-zh-v1.5 ONNX 量化模型，仅用 onnxruntime CPUExecutionProvider）。
//      查询时通过 Python 子进程编码；可用 GREENWISE_PYTHON 指定解释器，否则依次尝试
//      PYTHON、CONDA_PREFIX 与 PATH 中的 python/python3。
//   3) 模型/缓存/Python 任一不可用时，自动回退到本地语义算法：
//      概念同义词向量（覆盖病害、虫害、作物、浇水、光照、温度、农药安全等概念）
//      + 字符 n-gram TF-IDF 余弦 + 标题重叠度；不依赖外部模型与网络。
//   4) 融合分数 = 0.45 * BM25 + 0.55 * 语义，再对 label 和问题意图做轻度加权。
//
// 构建：bun knowledge/fetch-model.mjs && bun knowledge/build.js
// 测试：bun knowledge/test.js（回退：GREENWISE_DISABLE_BGE=1 bun knowledge/test.js）
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { entries, LABEL_NAMES } from './entries.js';

const execFileAsync = promisify(execFile);
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const EMBED_SCRIPT = path.join(ROOT, 'knowledge', 'embed.py');
const VECTORS_PATH = path.join(ROOT, 'artifacts', 'knowledge', 'doc-vectors.json');

// ---------------------------------------------------------------------------
// 中文分词：CJK 连续串取“单字 + 相邻二元组”，英文数字按词切分。
// 二元组保证“轮纹/霉层/斑枯”等术语精度，单字保证短查询与召回。
// ---------------------------------------------------------------------------
const CJK_RE = /[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]/;

function normalize(text) {
  return String(text ?? '').normalize('NFKC').toLowerCase();
}

function tokenize(text) {
  const s = normalize(text);
  const tokens = [];
  let i = 0;
  while (i < s.length) {
    const ch = s[i];
    if (CJK_RE.test(ch)) {
      let j = i;
      while (j < s.length && CJK_RE.test(s[j])) j++;
      const run = s.slice(i, j);
      for (let k = 0; k < run.length; k++) {
        tokens.push(run[k]);
        if (k + 1 < run.length) tokens.push(run.slice(k, k + 2));
      }
      i = j;
    } else if (/[a-z0-9]/.test(ch)) {
      let j = i;
      while (j < s.length && /[a-z0-9]/.test(s[j])) j++;
      tokens.push(s.slice(i, j));
      i = j;
    } else {
      i++;
    }
  }
  return tokens;
}

// 查询同义词扩展，帮助 BM25 处理“西红柿/番茄”“红蜘蛛/叶螨”等表达。
const SYNONYM_GROUPS = [
  ['番茄', '西红柿'],
  ['叶子', '叶片', '叶面'],
  ['发黄', '黄化', '褪绿', '黄叶'],
  ['卷曲', '卷叶', '向上卷'],
  ['霉层', '长霉', '发霉', '长毛', '霉状物'],
  ['白霉', '白色霉层', '白霉层'],
  ['黑霉', '黑色霉层', '黑霉层'],
  ['灰霉', '灰色霉层', '鼠灰色霉层'],
  ['红蜘蛛', '叶螨', '螨虫', '二斑叶螨'],
  ['浇水', '灌溉', '淋水', '浇透'],
  ['多肉', '多浆植物'],
  ['龟背竹', '蓬莱蕉'],
  ['绿萝', '黄金葛'],
  ['烂根', '根腐', '积水'],
  ['靶斑', '棒孢', '靶斑病'],
  ['斑枯', '鱼目斑', '白星病'],
  ['早疫', '轮纹病'],
  ['晚疫', '疫病'],
  ['叶霉', '黑霉病'],
  ['花叶', '花叶病毒'],
  ['细菌性斑点', '细菌性斑疹', '细菌性叶斑'],
  ['黄化曲叶', '卷叶病毒'],
  ['寒潮', '降温', '冷空气', '低温'],
  ['连阴雨', '阴雨', '高湿'],
  ['安全间隔期', '安全间隔', '采收间隔'],
  ['复查', '复诊', '再观察', '回看'],
  ['农药', '打药', '用药', '喷药'],
  ['预防', '防治', '防控'],
  ['苹果', '苹果树'],
  ['菜豆', '豆角', '芸豆', '四季豆'],
  ['玉米', '苞米', '玉蜀黍'],
  ['黄瓜', '青瓜'],
  ['葡萄', '提子'],
  ['锈病', '锈斑', '夏孢子堆', '锈孢子器'],
  ['黑星病', '疮痂病', '黑点病'],
  ['晕疫病', '细菌性晕疫病', '晕枯病'],
  ['大斑病', '条斑病', '枯叶病'],
  ['角斑病', '细菌性角斑病'],
  ['白粉病', '白粉', '粉斑'],
  ['黑腐病', '僵果'],
  ['霜霉病', '霜霉', '白色霜霉层']
];

function expandQuery(query) {
  const q = normalize(query);
  const extra = [];
  for (const group of SYNONYM_GROUPS) {
    if (group.some(term => q.includes(term))) extra.push(...group);
  }
  return extra.length ? `${q} ${extra.join(' ')}` : q;
}

// ---------------------------------------------------------------------------
// BM25
// ---------------------------------------------------------------------------
const K1 = 1.5;
const B = 0.75;

function buildBm25(docs) {
  const df = new Map();
  const docTerms = [];
  let totalLen = 0;
  for (const doc of docs) {
    const tokens = tokenize(doc._indexText);
    const tf = new Map();
    for (const t of tokens) tf.set(t, (tf.get(t) || 0) + 1);
    docTerms.push({ tf, len: tokens.length });
    totalLen += tokens.length;
    for (const t of tf.keys()) df.set(t, (df.get(t) || 0) + 1);
  }
  const N = docs.length;
  const avgdl = totalLen / Math.max(N, 1);
  const idf = new Map();
  for (const [t, d] of df) {
    idf.set(t, Math.log(1 + (N - d + 0.5) / (d + 0.5)));
  }
  return { docTerms, avgdl, idf };
}

function bm25Scores(query, index) {
  const qTokens = [...new Set(tokenize(expandQuery(query)))];
  return index.docTerms.map(({ tf, len }) => {
    let score = 0;
    for (const t of qTokens) {
      const f = tf.get(t);
      if (!f) continue;
      const weight = index.idf.get(t) || 0;
      score += weight * (f * (K1 + 1)) / (f + K1 * (1 - B + B * len / index.avgdl));
    }
    return score;
  });
}

// ---------------------------------------------------------------------------
// 本地语义回退：概念同义词向量 + 字符 n-gram TF-IDF 余弦。
// 不依赖外部模型，覆盖本知识库的核心概念与同义表达。
// ---------------------------------------------------------------------------
const CONCEPTS = [
  ['番茄', '西红柿', '圣女果'],
  ['叶斑', '病斑', '斑点', '轮纹', '晕圈', '早疫', '靶斑', '斑枯', '针尖', '凹陷'],
  ['霉层', '长霉', '发霉', '叶霉', '灰霉', '白霉', '白色霉层', '黑霉', '菌丝'],
  ['晚疫', '水渍', '云纹', '低温高湿', '中心病株'],
  ['细菌', '菌脓', '斑疹', '疮痂'],
  ['病毒', '花叶', '黄化', '卷叶', '斑驳', '矮化', '蕨叶', '条斑'],
  ['螨', '红蜘蛛', '叶螨', '蛛网', '失绿', '二斑叶螨', '捕食螨'],
  ['健康', '正常', '无症状', '生理性', '缺素', '脐腐', '黄叶', '老叶'],
  ['浇水', '灌溉', '湿度', '盆土', '干透', '积水', '排水', '浇透', '喷水'],
  ['光照', '散射光', '阳光', '遮阴', '暴晒', '光照', '窗台'],
  ['温度', '越冬', '防寒', '寒潮', '高温', '休眠', '降温', '低温'],
  ['土壤', '配土', '透气', '花盆', '换盆', '泥炭', '珍珠岩', '颗粒土'],
  ['施肥', '肥料', '缺钾', '缺钙', '缺铁', '缺镁', '水肥', '营养'],
  ['绿萝', '黄金葛', '气根', '棕柱'],
  ['多肉', '多浆', '景天', '仙人掌', '莲座', '叶心'],
  ['龟背竹', '蓬莱蕉', '裂叶', '孔洞'],
  ['农药', '用药', '喷药', '安全间隔期', '防护', '标签', '登记药剂', '施药'],
  ['复查', '观察', '隔离', '记录', '扩展', '对比', '恢复', '新叶', '新根'],
  ['预防', '通风', '轮作', '防虫网', '黄板', '天敌', '生物防治', '综合防治'],
  ['修剪', '整枝', '打杈', '摘叶', '授粉', '熊蜂', '疏果', '打顶'],
  ['风险', '天气', '降雨', '阴雨', '干旱', '闷热', '结露', '湿度高'],
  ['苹果', '苹果树', '苹果园'],
  ['菜豆', '豆角', '芸豆', '四季豆'],
  ['玉米', '苞米', '玉蜀黍'],
  ['黄瓜', '青瓜'],
  ['葡萄', '提子', '葡萄园'],
  ['锈病', '锈斑', '夏孢子堆', '锈孢子器', '疱斑', '铁锈色'],
  ['黑星病', '疮痂病', '黑点病', '绒状霉层'],
  ['晕疫病', '晕圈', '菌脓', '水浸状'],
  ['大斑病', '长梭形', '灰黑色霉层', '条斑病'],
  ['角斑病', '多角形病斑', '白痕'],
  ['白粉病', '白粉', '粉斑', '白色粉层'],
  ['黑腐病', '僵果', '黑色小点'],
  ['霜霉病', '霜霉', '白色霜霉层', '油渍状']
];

function conceptVector(text) {
  const s = normalize(text);
  const vec = new Array(CONCEPTS.length).fill(0);
  CONCEPTS.forEach((terms, ci) => {
    for (const term of terms) {
      let idx = s.indexOf(term);
      while (idx !== -1) {
        // 长词更具区分度
        vec[ci] += 1 + Math.min(term.length, 6) * 0.15;
        idx = s.indexOf(term, idx + term.length);
      }
    }
  });
  return vec;
}

function l2normalize(vec) {
  let sum = 0;
  for (const v of vec) sum += v * v;
  const norm = Math.sqrt(sum) || 1;
  return vec.map(v => v / norm);
}

function titleOverlap(query, title) {
  const qTokens = new Set(tokenize(query));
  if (!qTokens.size) return 0;
  const tTokens = new Set(tokenize(title));
  let hit = 0;
  for (const t of qTokens) if (tTokens.has(t)) hit++;
  return hit / qTokens.size;
}

function dot(a, b) {
  let s = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) s += a[i] * b[i];
  return s;
}

// 字符 n-gram TF-IDF（用于本地回退的词汇相似度）
function buildCharTfidf(docs) {
  const df = new Map();
  const vecs = [];
  for (const doc of docs) {
    const tokens = tokenize(doc._indexText);
    const tf = new Map();
    for (const t of tokens) tf.set(t, (tf.get(t) || 0) + 1);
    vecs.push(tf);
    for (const t of tf.keys()) df.set(t, (df.get(t) || 0) + 1);
  }
  const N = docs.length;
  const idf = new Map();
  for (const [t, d] of df) idf.set(t, Math.log(1 + (N - d + 0.5) / (d + 0.5)));
  const normalized = vecs.map(tf => {
    const entriesArr = [];
    let norm = 0;
    for (const [t, f] of tf) {
      const w = (1 + Math.log(f)) * (idf.get(t) || 0);
      entriesArr.push([t, w]);
      norm += w * w;
    }
    norm = Math.sqrt(norm) || 1;
    return new Map(entriesArr.map(([t, w]) => [t, w / norm]));
  });
  return { idf, vecs: normalized };
}

function charCosine(query, index, docIdx) {
  const qTokens = tokenize(query);
  const tf = new Map();
  for (const t of qTokens) tf.set(t, (tf.get(t) || 0) + 1);
  let norm = 0;
  const qMap = new Map();
  for (const [t, f] of tf) {
    const w = (1 + Math.log(f)) * (index.idf.get(t) || 0);
    qMap.set(t, w);
    norm += w * w;
  }
  norm = Math.sqrt(norm) || 1;
  let s = 0;
  for (const [t, w] of qMap) {
    const d = index.vecs[docIdx].get(t);
    if (d) s += (w / norm) * d;
  }
  return s;
}

// ---------------------------------------------------------------------------
// 文档索引初始化
// ---------------------------------------------------------------------------
const docs = entries.map(e => ({
  ...e,
  _indexText: [
    e.title,
    e.title,
    e.text,
    ...(e.labels || []).map(l => LABEL_NAMES[l] || l),
    ...(e.plants || [])
  ].join(' ')
}));

const bm25 = buildBm25(docs);
const charTfidf = buildCharTfidf(docs);
const docConcepts = docs.map(d => l2normalize(conceptVector(d._indexText)));

let bgeVectors = null;
let bgeModel = null;
try {
  if (!process.env.GREENWISE_DISABLE_BGE && fs.existsSync(VECTORS_PATH)) {
    const data = JSON.parse(fs.readFileSync(VECTORS_PATH, 'utf8'));
    if (data && data.model === 'BAAI/bge-small-zh-v1.5' && data.vectors) {
      const vectors = docs.map(d => data.vectors[d.id]);
      if (vectors.every(v => Array.isArray(v) && v.length === data.dim)) {
        bgeVectors = vectors;
        bgeModel = data.model;
      }
    }
  }
} catch {
  bgeVectors = null;
}

// ---------------------------------------------------------------------------
// BGE 查询编码（Python ONNX CPU，子进程）
// ---------------------------------------------------------------------------
let pythonCmd = null;
let pythonChecked = false;

function pythonCandidates() {
  const list = [];
  if (process.env.GREENWISE_PYTHON) list.push(process.env.GREENWISE_PYTHON);
  if (process.env.PYTHON) list.push(process.env.PYTHON);
  if (process.env.CONDA_PREFIX) {
    list.push(path.join(process.env.CONDA_PREFIX, 'python.exe'));
    list.push(path.join(process.env.CONDA_PREFIX, 'bin', 'python'));
    list.push(path.join(process.env.CONDA_PREFIX, 'envs', 'pytor', 'python.exe'));
  }
  list.push('python', 'python3');
  return [...new Set(list)];
}

async function runEmbed(args) {
  const candidates = pythonCmd ? [pythonCmd] : pythonCandidates();
  let lastError = null;
  for (const cmd of candidates) {
    try {
      const { stdout } = await execFileAsync(cmd, [EMBED_SCRIPT, ...args], {
        cwd: ROOT,
        timeout: 30000,
        maxBuffer: 4 * 1024 * 1024,
        env: {
          ...process.env,
          OMP_NUM_THREADS: '1',
          OPENBLAS_NUM_THREADS: '1',
          MKL_NUM_THREADS: '1',
          CUDA_VISIBLE_DEVICES: '',
          PYTHONIOENCODING: 'utf-8',
          PYTHONDONTWRITEBYTECODE: '1',
          HF_HUB_OFFLINE: '1'
        }
      });
      pythonCmd = cmd;
      pythonChecked = true;
      return JSON.parse(stdout);
    } catch (err) {
      lastError = err;
    }
  }
  pythonChecked = true;
  throw lastError || new Error('python not found');
}

const queryVectorCache = new Map();

async function embedQuery(query) {
  if (queryVectorCache.has(query)) return queryVectorCache.get(query);
  const result = await runEmbed(['--query', query]);
  if (!result || !Array.isArray(result.vector)) throw new Error('invalid embedding');
  if (queryVectorCache.size > 200) queryVectorCache.clear();
  queryVectorCache.set(query, result.vector);
  return result.vector;
}

function normalizeScores(scores) {
  const max = Math.max(...scores);
  const min = Math.min(...scores);
  if (!Number.isFinite(max) || max <= 0) return scores.map(() => 0);
  if (max - min < 1e-6) return scores.map(() => 1);
  return scores.map(s => (s - min) / (max - min));
}

function resolveLabel(label) {
  let raw = String(label ?? '').trim();
  if (!raw) return null;
  if (Object.hasOwn(LABEL_NAMES, raw)) return raw;
  if (raw.includes('__')) {
    const scoped = raw.replace(/__/g, '_');
    if (Object.hasOwn(LABEL_NAMES, scoped)) return scoped;
    raw = raw.slice(raw.lastIndexOf('__') + 2);
    if (Object.hasOwn(LABEL_NAMES, raw)) return raw;
  }
  const aliases = {
    septoria_leaf_spot: 'septoria',
    spider_mites: 'mites',
    yellow_leaf_curl_virus: 'yellow_curl',
    mosaic_virus: 'mosaic',
    '苹果赤星病': 'apple_rust',
    '菜豆细菌性晕疫病': 'bean_halo_blight',
    '黄瓜细菌性角斑病': 'cucumber_angular_leaf_spot'
  };
  if (aliases[raw]) raw = aliases[raw];
  if (Object.hasOwn(LABEL_NAMES, raw)) return raw;
  if (/^(健康|无病|健康叶片)$/.test(raw)) return 'healthy';
  for (const [code, name] of Object.entries(LABEL_NAMES)) {
    if (raw === name) return code;
  }
  for (const [code, name] of Object.entries(LABEL_NAMES)) {
    if (raw.includes(name) || name.includes(raw)) return code;
  }
  return null;
}

/**
 * 混合检索入口。
 * @param {string} query 用户问题（中文自然语言）
 * @param {string} label 可选：病害/健康类别英文 label、field-scope 编码或中文名；明确候选时只返回该类别条目
 * @returns {Promise<Array<{title:string,text:string,url:string,score:number}>>} 常规 3~5 条；明确候选时 1~5 条
 */
export async function search(query, label = '') {
  const rawQuery = String(query ?? '').trim();
  const queryIsLabel =
    rawQuery && (Object.hasOwn(LABEL_NAMES, rawQuery) || Object.values(LABEL_NAMES).includes(rawQuery) ||
      (rawQuery.includes('__') && Boolean(resolveLabel(rawQuery))));
  const resolvedQueryLabel = queryIsLabel ? resolveLabel(rawQuery) : null;
  const labelCode = resolveLabel(label) || resolvedQueryLabel;
  const q = queryIsLabel ? LABEL_NAMES[resolvedQueryLabel || labelCode] : rawQuery || (labelCode ? LABEL_NAMES[labelCode] : '');
  if (!q) return [];

  const lexical = bm25Scores(q, bm25);

  let semantic;
  let backend = 'local-concept';
  if (bgeVectors) {
    try {
      const qv = await embedQuery(q);
      if (qv.length === bgeVectors[0].length) {
        semantic = bgeVectors.map(v => dot(v, qv));
        backend = 'bge-small-zh';
      }
    } catch {
      // 模型或 Python 不可用：使用本地语义算法，不阻塞检索
    }
  }
  if (!semantic) {
    const qc = l2normalize(conceptVector(q));
    semantic = docs.map((_, i) => {
      const c = dot(docConcepts[i], qc);
      const ch = charCosine(q, charTfidf, i);
      return 0.65 * c + 0.35 * ch + 0.25 * titleOverlap(q, docs[i].title);
    });
  }

  const lexNorm = normalizeScores(lexical);
  const semNorm = normalizeScores(semantic);

  const asksSafety = /农药|打药|喷药|用药|安全间隔|采收|采摘|能吃|能摘|中毒|防护/.test(rawQuery);
  const asksRecheck = /复查|复诊|再观察|观察|恢复|新叶|新根/.test(rawQuery);
  const asksWeather = /寒潮|降温|连阴雨|阴雨|降雨|下雨|高温|干旱|天气|寒潮|湿度/.test(rawQuery);

  const scored = docs.map((doc, i) => {
    let score = 0.45 * lexNorm[i] + 0.55 * semNorm[i];
    if (labelCode) {
      if ((doc.labels || []).includes(labelCode)) score += 0.22;
      else if (doc.category === 'confusion' && (doc.labels || []).length) score += 0.04;
    }
    // 植物名称出现在问题中时，优先对应植物的养护条目
    if (doc.plants && rawQuery && doc.plants.some(p => rawQuery.includes(p))) score += 0.12;
    if (asksSafety && doc.category === 'safety') score += 0.14;
    if (asksRecheck && doc.category === 'recheck') score += 0.10;
    if (asksWeather && doc.category === 'weather') score += 0.08;
    return { doc, score };
  });

  scored.sort((a, b) => b.score - a.score);

  // 明确候选（第二参数或查询本身即类别）时只返回该类别条目，
  // 避免把其他作物/病种或健康条目混入；不足 5 条不硬凑。
  // 常规无候选检索保持原行为：按相关性取前 5 条。
  const scoped = labelCode
    ? scored.filter(({ doc }) => (doc.labels || []).includes(labelCode))
    : scored;
  const top = (scoped.length ? scoped : scored).slice(0, 5);
  return top.map(({ doc, score }) => ({
    title: doc.title,
    text: doc.text,
    url: doc.url,
    score: Number(score.toFixed(4))
  }));
}

/** 诊断信息：当前语义后端与索引规模。 */
export function getSearchInfo() {
  return {
    entries: docs.length,
    semanticBackend: bgeVectors ? 'bge-small-zh' : 'local-concept',
    bgeReady: Boolean(bgeVectors),
    bgeModel,
    python: pythonCmd,
    pythonChecked
  };
}

export default search;
