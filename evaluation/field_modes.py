#!/usr/bin/env python3
"""Post-hoc V3 crop comparison on the retained V3.1 test and external images."""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.rejection import read_csv

DATA = ROOT / 'data' / 'field_v31'
CACHE = ROOT / '.cache' / 'field_modes'
MODES = ('auto', 'correct_crop', 'wrong_crop')


def sample(rows, per_class, seed):
    if not per_class:
        return rows
    groups = defaultdict(list)
    for row in rows:
        groups[row['label']].append(row)
    rng = random.Random(seed)
    selected = []
    for label in sorted(groups):
        group = sorted(groups[label], key=lambda r: r['path'])
        selected.extend(rng.sample(group, min(per_class, len(group))))
    return selected


def evaluate(engine, row, next_crop):
    path, label = row['path'], row['label']
    crop = label.split('__')[0]
    result = {'path': path, 'label': label, 'diagnose_called': False}
    try:
        result['quality'] = engine.op_quality(path)
        if not result['quality']['pass']:
            return result
        result['diagnose_called'] = True
        # Use the actual worker, including Grad-CAM. Reuse unrounded logits for
        # both masks so confidence thresholds and conflict rules cannot drift.
        auto = engine.op_diagnose(path, include_logits=True)
        logits = auto.pop('_logits')
        result['modes'] = {}
        for mode, requested in zip(MODES, (None, crop, next_crop[crop])):
            prediction = auto if requested is None else engine.classify_logits(logits, requested)
            info = prediction.get('crop') or {}
            result['modes'][mode] = {
                'requested': requested, 'label': prediction['label'],
                'correct': prediction['label'] == label,
                'confidence': prediction['confidence'],
                'conditional_confidence': prediction['conditional_confidence'],
                'conflict': bool(info.get('global_conflict')),
                'warning': info.get('warning'), 'accepted': not prediction['uncertain'],
            }
    except (OSError, ValueError, RuntimeError) as exc:
        result['error'] = str(exc)
    return result


def summarize(entries):
    def rate(n, total):
        return round(n / total, 6) if total else None

    total = len(entries)
    errors = sum('error' in e for e in entries)
    diagnosed = [e['modes'] for e in entries if 'error' not in e and 'modes' in e]
    result = {'count': total, 'errors': errors, 'complete': not errors,
              'quality_rejected': total - len(diagnosed) - errors, 'diagnosed': len(diagnosed)}
    for mode in MODES:
        rows = [m[mode] for m in diagnosed]
        accepted = [r for r in rows if r['accepted']]
        correct = sum(r['correct'] for r in rows)
        accepted_correct = sum(r['correct'] for r in accepted)
        result[mode] = {
            'correct': correct, 'accuracy_after_quality': rate(correct, len(rows)),
            'conflicts': sum(r['conflict'] for r in rows),
            'warning_rate_after_quality': rate(sum(bool(r['warning']) for r in rows), len(rows)),
            'accepted': len(accepted), 'coverage': rate(len(accepted), total),
            'accepted_correct': accepted_correct, 'accepted_accuracy': rate(accepted_correct, len(accepted)),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--vision-dir', default=os.getenv('GREENWISE_VISION_DIR'))
    parser.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
    parser.add_argument('--seed', type=int, default=42)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--per-class', type=int, default=2)
    group.add_argument('--full', action='store_true')
    args = parser.parse_args()
    if not args.vision_dir or args.per_class < 1:
        parser.error('请显式指定 V3 模型目录，且 --per-class 必须为正整数')
    model = (ROOT / args.vision_dir).resolve()
    classes = json.loads((DATA / 'field_classes.json').read_text(encoding='utf-8-sig'))['classes']
    codes = [item['code'] for item in classes]
    crops = sorted({item['crop'] for item in classes})
    next_crop = dict(zip(crops, crops[1:] + crops[:1]))
    splits = read_csv(DATA / 'field_split.csv', ['path', 'label', 'split'])
    sources = {'test': [r for r in splits if r['split'] == 'test'],
               'external': read_csv(DATA / 'field_external.csv', ['path', 'label'])}
    for name, rows in sources.items():
        if not rows or any(r['label'] not in codes for r in rows):
            parser.error(f'{name} 为空或与 V3.1 类别不符')

    CACHE.mkdir(exist_ok=True, parents=True)
    limit = None if args.full else args.per_class
    out = CACHE / f'{model.name}_v31_{limit or "full"}_s{args.seed}.json'
    report = {'model_dir': str(model), 'data': 'data/field_v31', 'post_hoc': True,
              'seed': args.seed, 'per_class': limit, 'wrong_crop_map': next_crop, 'sources': {}}
    # Set paths before importing vision.common, which resolves IMAGES_DIR on import.
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        os.environ.update(GREENWISE_VISION_DIR=str(model), GREENWISE_IMAGE_DIR=tmp,
                          GREENWISE_VISION_DEVICE=args.device)
        from vision.worker import VisionEngine
        from vision.common import atomic_write_json
        engine = VisionEngine()
        engine._ensure_model()
        if not engine.is_field_model or engine.classes != codes:
            parser.error('需要与 V3.1 类别及顺序一致的自然环境模型')
        report.update(threshold=engine.threshold, temperature=engine.temperature, device=str(engine.device))
        for name, rows in sources.items():
            entries = [evaluate(engine, row, next_crop) for row in sample(rows, limit, args.seed)]
            summary = summarize(entries)
            report['sources'][name] = {'summary': summary, 'images': entries}
            print(name, json.dumps(summary, ensure_ascii=False), flush=True)
    report['complete'] = all(s['summary']['complete'] for s in report['sources'].values())
    atomic_write_json(out, report)
    print(out)
    return 0 if report['complete'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
