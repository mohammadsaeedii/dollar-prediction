"""Prepare all VOC photographs that contain US notes, including TwoBill."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import json
from xml.etree import ElementTree as ET

from PIL import Image
import io

from import_banknote_photos import ROOT, fetch, fetch_blob, git_blob_sha

REPO = 'faustogerman/us-currency-recognition'
REV = '593de263fa997116f5eb5569e50543869d517818'
CACHE = ROOT / 'data/multicurrency/source/voc'
OUT = ROOT / 'data/public_banknotes/voc_usd'
AMOUNTS = {'OneBill': 1, 'TwoBill': 2, 'FiveBill': 5, 'TenBill': 10, 'TwentyBill': 20,
           'FiftyBill': 50, 'HundredBill': 100}


def build():
    tree_path = CACHE / 'tree.json'
    tree = json.loads(tree_path.read_text() if tree_path.exists() else
                      fetch(f'https://api.github.com/repos/{REPO}/git/trees/{REV}?recursive=1'))
    assert tree['sha'] == REV and not tree['truncated']
    files = {r['path']: r['sha'] for r in tree['tree'] if r['type'] == 'blob'}
    (OUT / 'images').mkdir(parents=True, exist_ok=True)
    (OUT / 'LICENSE').write_bytes((CACHE / 'LICENSE').read_bytes())

    def prepare(entry):
        filename, label_sha = entry
        stem = Path(filename).stem
        xml = CACHE / 'annotations' / (stem + '.xml')
        content = xml.read_bytes() if xml.exists() else b''
        if git_blob_sha(content) != label_sha:
            content = fetch_blob(REPO, REV, filename, label_sha)
        root = ET.fromstring(content)
        items = [(AMOUNTS[o.findtext('name')], o.find('bndbox')) for o in root.findall('object')
                 if o.findtext('name') in AMOUNTS]
        if not items:
            return None
        path = 'Data/images/JPEGImages/' + stem + '.jpg'
        target = OUT / 'images' / (stem + '.jpg')
        if not target.exists():
            original = CACHE / 'images' / (stem + '.jpg')
            image_data = original.read_bytes() if original.exists() else b''
            if git_blob_sha(image_data) != files[path]:
                image_data = fetch_blob(REPO, REV, path, files[path])
            with Image.open(io.BytesIO(image_data)) as source:
                source.thumbnail((960, 960))
                tmp = target.with_suffix('.part')
                source.convert('RGB').save(tmp, 'JPEG', quality=91)
                tmp.replace(target)
        # Store fractional boxes so the original VOC coordinates stay aligned after resize.
        w = float(root.findtext('size/width'))
        h = float(root.findtext('size/height'))
        boxes = [{'class': f'usd_{amount}', 'xyxy_normalized': [
            max(0, min(1, float(b.findtext(key))/dim)) for key, dim in
            [('xmin', w), ('ymin', h), ('xmax', w), ('ymax', h)]]} for amount,b in items]
        return {'file': 'images/' + target.name, 'source': path, 'image_blob': files[path],
                'annotation_blob': label_sha, 'boxes': boxes}

    entries = [(k,v) for k,v in files.items() if k.startswith('Data/images/Annotations/') and k.endswith('.xml')]
    rows, failed = [], []
    with ThreadPoolExecutor(max_workers=12) as pool:
        jobs = {pool.submit(prepare, e): e[0] for e in entries}
        for job in as_completed(jobs):
            try:
                row = job.result()
                if row is not None:
                    rows.append(row)
            except OSError:
                failed.append(jobs[job])
    manifest = {'repo': REPO, 'revision': REV, 'max_image_dimension': 960,
                'images': sorted(rows, key=lambda r:r['file']), 'pending': sorted(failed)}
    tmp = OUT / 'manifest.part'
    tmp.write_text(json.dumps(manifest, indent=2) + '\n')
    tmp.replace(OUT / 'manifest.json')
    print(len(rows), 'annotated photos;', len(failed), 'pending')
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    build()
