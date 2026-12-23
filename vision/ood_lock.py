"""Validate and install a frozen reference bank before reading evaluation images."""
import csv
import hashlib
import io
import json
import math
import os
import re
from pathlib import Path

import numpy as np

from vision.common import backbone_feature_dim


def install_ood_lock(lock_path: Path, split_csv: Path, backbone: str, seed: int, out_npz: Path) -> dict:
    lock = json.loads(lock_path.read_text(encoding='utf-8'))
    if not isinstance(lock, dict):
        raise ValueError('OOD 锁文件必须是 JSON 对象')
    for key, expected in [('schema', 1), ('backbone', backbone), ('seed', seed)]:
        if type(lock.get(key)) is not type(expected) or lock[key] != expected:
            raise ValueError(f'OOD 锁文件 {key} 不匹配')
    if not isinstance(lock.get('selection'), dict):
        raise ValueError('缺少 OOD selection 记录')
    if not re.fullmatch('[0-9a-f]{64}', str(lock.get('negatives_sha256'))):
        raise ValueError('开发负例 negatives_sha256 无效')
    for field in ('threshold', 'val_p01_similarity', 'val_min_similarity'):
        if type(lock.get(field)) not in (int, float) or not math.isfinite(lock[field]):
            raise ValueError(f'缺少有效的 {field}')
    count = lock.get('count')
    if type(count) is not int or count <= 0:
        raise ValueError('OOD count 无效')

    # Validate and publish the exact bytes read, never a path supplied by JSON.
    split = split_csv.read_bytes()
    if hashlib.sha256(split).hexdigest() != lock.get('data_sha256'):
        raise ValueError('OOD data_sha256 与划分清单不一致')
    raw = lock_path.with_name('ood_reference.npz').read_bytes()
    if hashlib.sha256(raw).hexdigest() != lock.get('bank_sha256'):
        raise ValueError('OOD bank_sha256 校验失败')
    with np.load(io.BytesIO(raw), allow_pickle=False) as bank:
        emb, threshold = bank['embeddings'], bank['threshold']
        paths, labels = bank['paths'], bank['labels']
    if emb.ndim != 2 or emb.shape[1] != backbone_feature_dim(backbone) or not np.isfinite(emb).all():
        raise ValueError('OOD 特征维度或数值无效')
    if emb.shape[0] != count or paths.shape != (count,) or labels.shape != (count,):
        raise ValueError('OOD count 与参考库不一致')
    if threshold.shape != (1,) or threshold[0] != np.float32(lock['threshold']):
        raise ValueError('OOD threshold 与锁不一致')

    rows = csv.DictReader(io.StringIO(split.decode('utf-8-sig')))
    train = {Path(row['path']): row['label'] for row in rows if row['split'] == 'train'}
    keys = [Path(p) for p in paths.tolist()]
    if len(set(keys)) != count:
        raise ValueError('OOD 参考库路径重复')
    for path, label in zip(keys, labels):
        if train.get(path) != label:
            raise ValueError(f'OOD 路径或标签与 train 不一致: {path}')

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_npz.with_suffix('.npz.tmp')
    try:
        tmp.write_bytes(raw)
        os.replace(tmp, out_npz)
    finally:
        tmp.unlink(missing_ok=True)
    return lock
