#!/usr/bin/env python3
"""BGE-small-zh-v1.5 本地 CPU 向量编码器（ONNX Runtime）。

模型文件由 knowledge/fetch-model.mjs 下载到项目 .cache/bge-small-zh/，
不会写入系统目录。只使用 CPUExecutionProvider，不占用 GPU。

用法:
  python knowledge/embed.py --query "番茄叶子发黄卷曲"
  python knowledge/embed.py --docs docs.json      # [{"id": "...", "text": "..."}]
  python knowledge/embed.py --docs docs.json --out vectors.json

输出统一为 JSON。模型缺失或无法加载时退出码为 2，由 search.js 回退到本地语义算法。
"""
import argparse
import json
import os
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / ".cache" / "bge-small-zh"
MODEL_PATH = MODEL_DIR / "onnx" / "model_quantized.onnx"
VOCAB_PATH = MODEL_DIR / "vocab.txt"
MAX_LEN = 512
QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："


def is_cjk(cp):
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0x20000 <= cp <= 0x2A6DF
        or 0x2A700 <= cp <= 0x2B73F
        or 0x2B740 <= cp <= 0x2B81F
        or 0x2B820 <= cp <= 0x2CEAF
        or 0xF900 <= cp <= 0xFAFF
        or 0x2F800 <= cp <= 0x2FA1F
    )


def is_punct(ch):
    cp = ord(ch)
    if (33 <= cp <= 47) or (58 <= cp <= 64) or (91 <= cp <= 96) or (123 <= cp <= 126):
        return True
    cat = unicodedata.category(ch)
    return cat.startswith("P")


def basic_tokenize(text):
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = text.lower()
    tokens = []
    buf = []
    for ch in text:
        cp = ord(ch)
        if ch in " \t\n\r" or cp == 0 or cp == 0xFFFD or (0xE000 <= cp <= 0xF8FF):
            if buf:
                tokens.append("".join(buf))
                buf = []
        elif is_cjk(cp):
            if buf:
                tokens.append("".join(buf))
                buf = []
            tokens.append(ch)
        elif is_punct(ch):
            if buf:
                tokens.append("".join(buf))
                buf = []
            tokens.append(ch)
        else:
            buf.append(ch)
    if buf:
        tokens.append("".join(buf))
    return tokens


class BertTokenizer:
    def __init__(self, vocab_path):
        self.vocab = {}
        with open(vocab_path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                self.vocab[line.rstrip("\n")] = i
        self.cls_id = self.vocab["[CLS]"]
        self.sep_id = self.vocab["[SEP]"]
        self.unk_id = self.vocab["[UNK]"]

    def wordpiece(self, token):
        if len(token) > 100:
            return [self.unk_id]
        ids = []
        start = 0
        while start < len(token):
            end = len(token)
            found = None
            while start < end:
                sub = token[start:end]
                if start > 0:
                    sub = "##" + sub
                if sub in self.vocab:
                    found = self.vocab[sub]
                    break
                end -= 1
            if found is None:
                return [self.unk_id]
            ids.append(found)
            start = end
        return ids

    def encode(self, text):
        ids = [self.cls_id]
        for token in basic_tokenize(text):
            ids.extend(self.wordpiece(token))
            if len(ids) >= MAX_LEN - 1:
                break
        ids = ids[: MAX_LEN - 1] + [self.sep_id]
        mask = [1] * len(ids)
        return ids, mask


def load_session():
    if not MODEL_PATH.exists() or not VOCAB_PATH.exists():
        return None, None
    try:
        import numpy as np
        import onnxruntime as ort
    except Exception as exc:  # pragma: no cover - 依赖缺失时回退
        print(f"embed.py: missing dependency: {exc}", file=sys.stderr)
        return None, None
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    session = ort.InferenceSession(
        str(MODEL_PATH), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    tokenizer = BertTokenizer(VOCAB_PATH)
    return session, tokenizer


def encode_texts(session, tokenizer, texts, batch_size=8):
    import numpy as np

    vectors = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        enc = [tokenizer.encode(t) for t in batch]
        width = max(len(ids) for ids, _ in enc)
        input_ids = np.zeros((len(batch), width), dtype=np.int64)
        attention_mask = np.zeros((len(batch), width), dtype=np.int64)
        token_type_ids = np.zeros((len(batch), width), dtype=np.int64)
        for row, (ids, mask) in enumerate(enc):
            input_ids[row, : len(ids)] = ids
            attention_mask[row, : len(mask)] = mask
        hidden = session.run(
            ["last_hidden_state"],
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "token_type_ids": token_type_ids,
            },
        )[0]
        # BGE 使用 [CLS] 向量并做 L2 归一化。
        cls = hidden[:, 0, :].astype(np.float32)
        norms = np.linalg.norm(cls, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        vectors.extend((cls / norms).tolist())
    return vectors


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--query", help="单条查询文本")
    group.add_argument("--docs", help="JSON 文件，内容为 [{id,text}] 或 [文本]")
    parser.add_argument("--out", help="输出文件（默认打印到 stdout）")
    parser.add_argument("--no-instruction", action="store_true")
    args = parser.parse_args()

    session, tokenizer = load_session()
    if session is None:
        print("embed.py: BGE model not available", file=sys.stderr)
        return 2

    if args.query is not None:
        text = args.query
        if not args.no_instruction:
            text = QUERY_INSTRUCTION + text
        vector = encode_texts(session, tokenizer, [text])[0]
        result = {"model": "BAAI/bge-small-zh-v1.5", "dim": len(vector), "vector": vector}
    else:
        with open(args.docs, "r", encoding="utf-8") as f:
            docs = json.load(f)
        if docs and isinstance(docs[0], str):
            docs = [{"id": str(i), "text": t} for i, t in enumerate(docs)]
        vectors = encode_texts(session, tokenizer, [d["text"] for d in docs])
        result = {
            "model": "BAAI/bge-small-zh-v1.5",
            "dim": len(vectors[0]) if vectors else 0,
            "vectors": {d["id"]: v for d, v in zip(docs, vectors)},
        }

    payload = json.dumps(result, ensure_ascii=False)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(payload)
    else:
        sys.stdout.write(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
