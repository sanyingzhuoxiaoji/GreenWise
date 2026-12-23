"""Freeze an M2 range bank before final evaluation; no classifier or test images needed."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vision.common import (assess_quality, atomic_write_json, build_imagenet_backbone,
                           eval_transform, forward_features, load_classes_json, load_image_rgb,
                           resolve_project_path)
from vision.train import _sha256_file, load_split_items

DATA = ROOT / 'data/field_v31'
NEG = ROOT / 'data/field_ood_dev/negatives.csv'
BACKBONE = 'efficientnet_b0'
SEED = 42


def validate_negatives(rows, crops):
    for row in rows:
        path = Path(row['path'])
        if (row['split'] != 'train' or row['crop'] in crops or '..' in path.parts
                or not path.is_relative_to('data/field_ood_dev')):
            raise ValueError(f'不是独立的开发负例: {path}')


def choose_threshold(positive, negative):
    """Maximize balanced accuracy, retaining >=90% of otherwise usable leaves."""
    pos, neg = np.sort(positive), np.sort(negative)
    if not len(pos) or not len(neg) or not np.isfinite(pos).all() or not np.isfinite(neg).all():
        raise ValueError('校准需要合格的验证叶片和独立负例')
    # Match the worker's float32 threshold and strict < rejection. Prefer
    # fewer missed leaves on ties, then the strictest equivalent cutoff.
    grid = np.arange(1001, dtype=np.float32) / np.float32(1000)
    missed = np.searchsorted(pos, grid)
    rejected = np.searchsorted(neg, grid)
    eligible = np.flatnonzero(missed * 10 <= len(pos))
    i = max(eligible, key=lambda k: (rejected[k] * len(pos) - missed[k] * len(neg), -missed[k], k))
    return round(float(grid[i]), 3), {'positive_kept': int(len(pos) - missed[i]),
                                    'negative_rejected': int(rejected[i])}


@torch.inference_mode()
def embed(model, paths, screen):
    transform = eval_transform()
    chunks = []
    for start in range(0, len(paths), 16):
        batch = []
        for path in paths[start:start + 16]:
            image = load_image_rgb(path, max_side=1024)
            if not screen or assess_quality(image)['pass']:
                batch.append(transform(image))
        if batch:
            features = forward_features(model, torch.stack(batch))
            chunks.append(torch.nn.functional.normalize(features.float(), dim=1))
    if not chunks:
        raise ValueError('没有可用的叶片特征')
    return torch.cat(chunks)


def freeze(out):
    split = DATA / 'field_split.csv'
    classes, _ = load_classes_json(DATA / 'field_classes.json')
    train, val, _ = load_split_items(split, classes, allowed_splits=('train', 'val'))
    with NEG.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    validate_negatives(rows, {code.split('__')[0] for code in classes})
    negatives = [resolve_project_path(row['path']) for row in rows]
    if len(set(negatives)) != len(negatives) or not negatives:
        raise ValueError('开发负例为空或存在重复路径')
    rng = np.random.RandomState(SEED)
    refs = []
    for label in sorted(classes):
        group = [item for item in train if item['label'] == label]
        refs.extend(group[i] for i in rng.permutation(len(group))[:40])
    model = build_imagenet_backbone(torch.device('cpu'), BACKBONE).eval()
    bank = embed(model, [r['abs_path'] for r in refs], False)
    ref_t = torch.nn.functional.normalize(bank, dim=1).T
    positive = (embed(model, [r['abs_path'] for r in val], True) @ ref_t).amax(1).numpy()
    negative = (embed(model, negatives, True) @ ref_t).amax(1).numpy()
    threshold, stats = choose_threshold(positive, negative)
    stats.update(rule='max_balanced_accuracy_min_90pct_retention', val_total=len(val),
                 negative_total=len(negatives), positive_eligible=len(positive), negative_eligible=len(negative),
                 old_cutoff_positive_kept=int((positive >= .62).sum()),
                 old_cutoff_negative_rejected=int((negative < .62).sum()))
    out.mkdir(parents=True, exist_ok=False)
    path = out / 'ood_reference.npz'
    np.savez_compressed(path, embeddings=bank.numpy(), threshold=np.array([threshold], dtype=np.float32),
                        paths=[r['rel_path'] for r in refs], labels=[r['label'] for r in refs])
    lock = dict(schema=1, data_sha256=_sha256_file(split), bank_sha256=_sha256_file(path),
                negatives_sha256=_sha256_file(NEG), backbone=BACKBONE, seed=SEED,
                count=len(refs), threshold=threshold, val_p01_similarity=float(np.percentile(positive, 1)),
                val_min_similarity=float(positive.min()), selection=stats)
    atomic_write_json(out / 'ood_lock.json', lock)
    print(out, threshold, stats)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('artifacts/experiments/M2_v31_ood'))
    args = parser.parse_args()
    if args.out.exists():
        parser.error('请为冻结产物指定新目录')
    freeze(args.out)
