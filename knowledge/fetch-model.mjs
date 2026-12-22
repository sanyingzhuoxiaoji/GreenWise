// 下载 BGE-small-zh-v1.5 的 ONNX 量化模型到项目 .cache（不写系统目录）。
// 用法: bun knowledge/fetch-model.mjs
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const DIR = path.join(ROOT, '.cache', 'bge-small-zh');
const BASE = process.env.BGE_MIRROR || 'https://hf-mirror.com/Xenova/bge-small-zh-v1.5/resolve/main';
const FILES = [
  ['config.json', 'config.json'],
  ['vocab.txt', 'vocab.txt'],
  ['tokenizer.json', 'tokenizer.json'],
  ['tokenizer_config.json', 'tokenizer_config.json'],
  ['special_tokens_map.json', 'special_tokens_map.json'],
  ['onnx/model_quantized.onnx', 'onnx/model_quantized.onnx']
];

fs.mkdirSync(path.join(DIR, 'onnx'), { recursive: true });

for (const [remote, local] of FILES) {
  const target = path.join(DIR, local);
  if (fs.existsSync(target) && fs.statSync(target).size > 0) {
    console.log(`skip ${local} (${fs.statSync(target).size} bytes)`);
    continue;
  }
  const url = `${BASE}/${remote}`;
  console.log(`download ${url}`);
  const res = await fetch(url, { redirect: 'follow' });
  if (!res.ok) throw new Error(`下载失败 ${res.status}: ${url}`);
  const buf = Buffer.from(await res.arrayBuffer());
  fs.writeFileSync(target, buf);
  console.log(`saved ${local} (${buf.length} bytes)`);
}
console.log('BGE model ready:', DIR);
