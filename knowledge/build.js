// 构建知识库语义向量缓存 artifacts/knowledge/doc-vectors.json。
// 优先使用项目 .cache 中的 BGE-small-zh ONNX 模型（CPU）；不可用时跳过，
// 检索会自动回退到 knowledge/search.js 内的本地概念同义词语义算法。
// 用法: bun knowledge/build.js
import fs from 'node:fs';
import path from 'node:path';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { fileURLToPath } from 'node:url';
import { entries, LABEL_NAMES } from './entries.js';

const execFileAsync = promisify(execFile);
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const CACHE_DIR = path.join(ROOT, '.cache', 'knowledge');
const OUT_DIR = path.join(ROOT, 'artifacts', 'knowledge');
const OUT = path.join(OUT_DIR, 'doc-vectors.json');
const MANIFEST = path.join(OUT_DIR, 'manifest.json');

function validate() {
  const ids = new Set();
  const labels = new Set(Object.keys(LABEL_NAMES));
  for (const e of entries) {
    if (!e.id || ids.has(e.id)) throw new Error(`重复或缺失 id: ${e.id}`);
    ids.add(e.id);
    if (!e.title || !e.text || !e.url) throw new Error(`条目字段缺失: ${e.id}`);
    if (!/^https?:\/\//.test(e.url)) throw new Error(`url 无效: ${e.id}`);
    if (!e.labels?.length) throw new Error(`缺少 labels: ${e.id}`);
    for (const l of e.labels) {
      if (!labels.has(l)) throw new Error(`未知 label ${l}: ${e.id}`);
    }
    for (const ref of e.refs || []) {
      if (!/^https?:\/\//.test(ref)) throw new Error(`ref url 无效: ${e.id}`);
    }
  }
}

async function findPython() {
  const list = [
    process.env.GREENWISE_PYTHON,
    process.env.PYTHON,
    process.env.CONDA_PREFIX && path.join(process.env.CONDA_PREFIX, 'python.exe'),
    process.env.CONDA_PREFIX && path.join(process.env.CONDA_PREFIX, 'bin', 'python'),
    process.env.CONDA_PREFIX && path.join(process.env.CONDA_PREFIX, 'envs', 'pytor', 'python.exe'),
    'python',
    'python3'
  ].filter(Boolean);
  for (const cmd of [...new Set(list)]) {
    try {
      await execFileAsync(cmd, ['-c', 'import onnxruntime, numpy'], { timeout: 15000 });
      return cmd;
    } catch {
      // try next
    }
  }
  return null;
}

async function main() {
  validate();
  fs.mkdirSync(CACHE_DIR, { recursive: true });
  fs.mkdirSync(OUT_DIR, { recursive: true });

  const python = await findPython();
  if (!python) {
    console.warn('未找到带 onnxruntime/numpy 的 Python，跳过 BGE 向量构建；检索将使用本地语义回退。');
    fs.writeFileSync(
      MANIFEST,
      JSON.stringify(
        {
          entries: entries.length,
          semanticBackend: 'local-concept',
          bgeModel: null,
          builtAt: new Date().toISOString(),
          note: 'BGE 模型不可用，使用 knowledge/search.js 内置概念同义词 + 字符 n-gram 回退算法'
        },
        null,
        2
      )
    );
    return;
  }

  const input = path.join(CACHE_DIR, 'docs-input.json');
  fs.writeFileSync(
    input,
    JSON.stringify(entries.map(e => ({ id: e.id, text: `${e.title}\n${e.text}` })))
  );

  try {
    const { stderr } = await execFileAsync(
      python,
      [path.join(ROOT, 'knowledge', 'embed.py'), '--docs', input, '--out', OUT],
      {
        cwd: ROOT,
        timeout: 180000,
        maxBuffer: 8 * 1024 * 1024,
        env: {
          ...process.env,
          OMP_NUM_THREADS: '1',
          OPENBLAS_NUM_THREADS: '1',
          CUDA_VISIBLE_DEVICES: '',
          PYTHONIOENCODING: 'utf-8',
          PYTHONDONTWRITEBYTECODE: '1',
          HF_HUB_OFFLINE: '1'
        }
      }
    );
    if (stderr && stderr.trim()) console.warn(stderr.trim());
    const data = JSON.parse(fs.readFileSync(OUT, 'utf8'));
    if (!data.vectors || Object.keys(data.vectors).length !== entries.length) {
      throw new Error('向量数量与条目数量不一致');
    }
    fs.writeFileSync(
      MANIFEST,
      JSON.stringify(
        {
          entries: entries.length,
          semanticBackend: 'bge-small-zh',
          bgeModel: data.model,
          dim: data.dim,
          builtAt: new Date().toISOString(),
          modelPath: '.cache/bge-small-zh/onnx/model_quantized.onnx',
          runtime: 'onnxruntime CPUExecutionProvider'
        },
        null,
        2
      )
    );
    console.log(`已写入 ${OUT}：${entries.length} 条，${data.dim} 维，模型 ${data.model}`);
  } finally {
    fs.rmSync(input, { force: true });
  }
}

await main();
