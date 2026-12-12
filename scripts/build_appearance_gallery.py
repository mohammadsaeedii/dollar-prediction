"""Build the offline denomination verifier, excluding held-out and near-duplicate photos."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from banknote_yolo.appearance import GALLERY, features
from banknote_yolo.reference import CATALOG

DATA = ROOT / 'data/public_banknotes'


def fingerprints(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if gray.shape[0] > gray.shape[1]:
        gray = cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE)
    thumb = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    hashes = []
    for view in (thumb, thumb[::-1, ::-1]):
        coeffs = cv2.dct(view.astype(np.float32))[:8, :8].ravel()
        hashes.append(int.from_bytes(np.packbits(coeffs > np.median(coeffs[1:])).tobytes(), 'big'))
    return hashes


def partition():
    train, holdout = [], []
    for source in ('iran', 'usd'):
        base = DATA / 'photos' / source
        for row in json.loads((base / 'manifest.json').read_text())['images']:
            path = base / row['file']
            # Use the published USD split. Iran has no published split.
            test = row['split'] == 'test' or (row['split'] == 'unsplit' and int(row['git_blob'][:8], 16) % 5 == 0)
            (holdout if test else train).append((path, row['class']))
    return train, holdout


def build():
    train, holdout = partition()
    blocked = []
    for split in ('val', 'test'):
        blocked.extend((ROOT / 'data/multicurrency/images' / split).glob('*.jpg'))
    blocked.extend(p for p, _ in holdout)
    excluded_hashes = set()
    for path in blocked:
        excluded_hashes.update(fingerprints(cv2.imread(str(path))))
    catalog = json.loads((CATALOG / 'manifest.json').read_text())['references']
    examples = [(CATALOG / r['file'], r['class']) for r in catalog]
    labels, vectors = [], []
    counts = Counter()
    def add(image, name):
        for view in (image, cv2.rotate(image, cv2.ROTATE_180)):
            labels.append(name)
            vectors.append(features(view))
    for path, name in examples:
        add(cv2.imread(str(path)), name)
    for path, name in train:
        image = cv2.imread(str(path))
        hashes = fingerprints(image)
        if any((h ^ other).bit_count() <= 4 for h in hashes for other in excluded_hashes):
            counts['excluded_near_holdout'] += 1
            continue
        add(image, name)
        counts['used_photos'] += 1
    partial = GALLERY.with_suffix('.tmp.npz')
    np.savez_compressed(partial, classes=np.asarray(labels), features=np.asarray(vectors, dtype=np.float16))
    partial.replace(GALLERY)
    report = {'catalog_views': len(examples), **counts, 'holdout_photos': len(holdout),
              'sha256': hashlib.sha256(GALLERY.read_bytes()).hexdigest(),
              'photo_classes_before_filter': dict(Counter(n for _,n in train)),
              'holdout': [{'file': str(p.relative_to(DATA)), 'class': n} for p,n in holdout]}
    (DATA / 'appearance_split.json').write_text(json.dumps(report, indent=2) + '\n')
    print({k:v for k,v in report.items() if k not in ('holdout','photo_classes_before_filter')})


if __name__ == '__main__':
    build()
