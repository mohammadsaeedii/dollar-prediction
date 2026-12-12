"""Audit the shipped recognition pipeline on real Iranian validation and test photos."""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from banknote_yolo.web import DEFAULT_WEIGHTS, Detector
from banknote_yolo.reference import box_iou


def evaluate(detector, data):
    confusion = defaultdict(Counter)
    splits = {}
    rows = []
    for split in ('val', 'test'):
        stats = Counter(images=0, correct=0, missed=0, extra_or_incorrect=0)
        for path in sorted((data / 'images' / split).glob('irr_*.jpg')):
            with Image.open(path) as image:
                width, height = image.size
            label = data / 'labels' / split / (path.stem + '.txt')
            cls, x, y, bw, bh = map(float, label.read_text().split())
            truth = detector.model.names[int(cls)]
            ground = [(x - bw / 2) * width, (y - bh / 2) * height,
                      (x + bw / 2) * width, (y + bh / 2) * height]
            result = detector.predict(path.read_bytes(), conf=.5)
            located = [(box_iou(ground, item['xyxy']), item['class_name'])
                       for item in result['detections']]
            eligible = [(iou, name) for iou, name in located if iou >= .5]
            correct = any(name == truth for _, name in eligible)
            prediction = truth if correct else max(eligible, default=(0, 'unknown'))[1]
            stats.update(images=1, correct=int(correct), missed=int(not correct),
                         extra_or_incorrect=len(located) - int(correct))
            confusion[truth][prediction] += 1
            rows.append({'file': path.name, 'split': split, 'truth': truth, 'prediction': prediction,
                         'best_correct_iou': round(max((i for i, n in located if n == truth), default=0), 3)})
        splits[split] = stats
    return {'weights': detector.weights, 'confidence': .5, 'minimum_box_iou': .5,
            'note': 'One labeled note per photo. Correct requires denomination and box overlap. '
                    'Includes close-ups and coarse boxes. A shared-portrait confusion in the test split '
                    'was examined during development. No real 1m rial photos in these splits.',
            'splits': splits, 'confusion': confusion, 'rows': rows}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=Path, default=DEFAULT_WEIGHTS)
    args = parser.parse_args()
    report = evaluate(Detector(args.weights), ROOT / 'data/multicurrency')
    output = args.weights.resolve().parent.parent / 'real_iran_audit.json'
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['splits'], indent=2))
