"""Measure denomination errors separately on reserved photos and reprojected catalog scans."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from banknote_yolo.web import Detector, DEFAULT_WEIGHTS
from banknote_yolo.reference import CATALOG, box_iou, polygon_overlap

DATA = ROOT / 'data/public_banknotes'


def scene(image, rng):
    canvas = np.clip(rng.normal(87, 9, (460, 720, 3)), 0, 255).astype(np.uint8)
    center = np.float32([360, 230])
    scaled = np.float32([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [223, 223 * image.shape[0] / image.shape[1]]
    angle = rng.uniform(-.8, .8)
    rotation = np.float32([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    target = np.float32(scaled @ rotation + center + rng.uniform(-15, 15, (4, 2)))
    h, w = image.shape[:2]
    source = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    matrix = cv2.getPerspectiveTransform(source, target)
    cv2.warpPerspective(image, matrix, canvas.shape[1::-1], dst=canvas, borderMode=cv2.BORDER_TRANSPARENT)
    canvas = cv2.convertScaleAbs(cv2.GaussianBlur(canvas, (3, 3), .65), alpha=.85, beta=8)
    return canvas, target


def evaluate(detector, items, catalog):
    by_class = {}
    failures = []
    rng = np.random.default_rng(74)
    for path, label in items:
        image = cv2.imread(str(path))
        if catalog:
            image, quad = scene(image, rng)
        else:
            h,w = image.shape[:2]
            scale = min(1, 960/max(w,h))
            image = cv2.resize(image, (max(1,round(w*scale)), max(1,round(h*scale))), interpolation=cv2.INTER_AREA)
        ok, jpeg = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise ValueError(path)
        ds = detector.predict(jpeg.tobytes(), conf=.5)['detections']
        names = [d['class_name'] for d in ds]
        state = 'correct' if names == [label] else ('unknown' if not names else 'wrong_or_extra')
        if catalog and state == 'correct':
            poly = ds[0].get('polygon')
            if not poly or polygon_overlap(poly, quad) < .65:
                state = 'poor_outline'
        by_class.setdefault(label, Counter())[state] += 1
        if state != 'correct':
            failures.append({'file': str(path.relative_to(ROOT)), 'expected': label, 'returned': names, 'status': state})
    return {'images': len(items), 'counts': dict(sum(by_class.values(), Counter())),
            'by_class': by_class, 'failures': failures}


def evaluate_boxes(detector, examples):
    """One-to-one matching; an extra copy or wrong amount counts as a false positive."""
    counts = Counter()
    per_class = {}
    for path, truth in examples:
        detections = detector.predict(path.read_bytes(), conf=.5)['detections']
        pairs = [(box_iou(box, d['xyxy']), i, j)
                 for i, (name, box) in enumerate(truth)
                 for j, d in enumerate(detections) if d['class_name'] == name]
        matched_truth, matched_predictions = set(), set()
        for overlap, i, j in sorted(pairs, reverse=True):
            if overlap >= .5 and i not in matched_truth and j not in matched_predictions:
                matched_truth.add(i)
                matched_predictions.add(j)
        for i, (name, _) in enumerate(truth):
            state = 'correct' if i in matched_truth else 'missed'
            counts[state] += 1
            per_class.setdefault(name, Counter())[state] += 1
        for j, d in enumerate(detections):
            if j not in matched_predictions:
                counts['extra_or_wrong'] += 1
                per_class.setdefault(d['class_name'], Counter())['extra_or_wrong'] += 1
    return {'images': len(examples), 'minimum_box_iou': .5, 'counts': counts, 'by_class': per_class}


def usd_test(detector):
    from PIL import Image
    data = ROOT / 'data/multicurrency'
    examples = []
    for path in sorted((data / 'images/test').glob('usd_*.jpg')):
        with Image.open(path) as image:
            w, h = image.size
        truth = []
        for line in (data / 'labels/test' / (path.stem + '.txt')).read_text().splitlines():
            idx, x, y, bw, bh = map(float, line.split())
            truth.append((detector.model.names[int(idx)], [(x-bw/2)*w, (y-bh/2)*h,
                                                           (x+bw/2)*w, (y+bh/2)*h]))
        examples.append((path, truth))
    return evaluate_boxes(detector, examples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--references-only', action='store_true')
    parser.add_argument('--output', type=Path, default=DATA / 'evaluation.json')
    args = parser.parse_args()
    detector = Detector(DEFAULT_WEIGHTS)
    catalog = json.loads((CATALOG / 'manifest.json').read_text())['references']
    report = {'supported_classes': detector.recognizer.supported_classes,
              'catalog_transforms': evaluate(detector, [(CATALOG / r['file'], r['class']) for r in catalog], True)}
    if not args.references_only:
        holdout = json.loads((DATA / 'appearance_split.json').read_text())['holdout']
        for source in ('iran', 'usd'):
            items = [(DATA / r['file'], r['class']) for r in holdout if r['file'].startswith(f'photos/{source}/')]
            report[source + '_photos'] = evaluate(detector, items, False)
        report['usd_annotated_test'] = usd_test(detector)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print({k:v['counts'] for k,v in report.items() if isinstance(v, dict)})


if __name__ == '__main__':
    main()
