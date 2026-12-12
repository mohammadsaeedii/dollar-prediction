"""Download pinned, labeled IRR and USD photographs, preserving provenance and source splits."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time
import threading
from urllib.parse import quote

import requests

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'data/public_banknotes/photos'
SOURCES = {
    'iran': ('amirshnll/iranian-banknote-recognition', '0a563fd199273bb1931c1b310f18845fec29844b'),
    'usd': ('brandonkimchi/banknote-recognition-resnet', '84c608985488cde6ffbdafffd553e866c0c9addd'),
}


_local = threading.local()


def session():
    if not hasattr(_local, 'session'):
        _local.session = requests.Session()
    return _local.session


def fetch(url):
    for attempt in range(3):
        try:
            response = session().get(url, timeout=(10, 45))
            response.raise_for_status()
            return response.content
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def source_label(source, path):
    parts = path.split('/')
    if not path.lower().endswith(('.jpg', '.jpeg', '.png')):
        return None
    if source == 'iran' and len(parts) == 4 and parts[:2] == ['dataset', 'money-categorical']:
        rials = int(parts[2]) * 10  # source folder names are in tomans
        return ('iran_cheque_' if rials >= 500000 else 'rial_') + str(rials), 'unsplit'
    if source == 'usd' and len(parts) == 4 and parts[0] in ('data', 'test') and parts[1] == 'USD':
        return 'usd_' + parts[2].split()[0], 'test' if parts[0] == 'test' else 'train'
    return None


def git_blob_sha(data):
    return hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()


def fetch_blob(repo, revision, path, sha):
    base = f'https://raw.githubusercontent.com/{repo}/{revision}/'
    urls = [f'https://cdn.jsdelivr.net/gh/{repo}@{revision}/' + quote(path),
            base + quote(path),
            f'https://fastly.jsdelivr.net/gh/{repo}@{revision}/' + quote(path)]
    for url in urls:
        try:
            response = session().get(url, timeout=(7, 35))
            response.raise_for_status()
            data = response.content
            if git_blob_sha(data) == sha:
                break
        except requests.RequestException:
            continue
    else:
        raise OSError(f'Could not retrieve verified image {path}')
    return data


def import_photos(source):
    repo, revision = SOURCES[source]
    directory = DEST / source
    directory.mkdir(parents=True, exist_ok=True)
    tree = json.loads(fetch(f'https://api.github.com/repos/{repo}/git/trees/{revision}?recursive=1'))
    if tree['truncated'] or tree['sha'] != revision:
        raise ValueError(f'Incomplete source tree for {repo}')
    base = f'https://raw.githubusercontent.com/{repo}/{revision}/'
    (directory / 'LICENSE').write_bytes(fetch(base + 'LICENSE'))
    groups = defaultdict(list)
    for entry in tree['tree']:
        label = source_label(source, entry['path'])
        if entry['type'] == 'blob' and label:
            groups[entry['sha']].append((entry['path'], *label))

    def download(group):
        sha, rows = group
        if len({name for _, name, _ in rows}) != 1:
            raise ValueError(f'Conflicting labels for {sha}')
        rows.sort(key=lambda r: r[2] != 'test')
        path, name, split = rows[0]
        relative = Path(split) / name / (sha + Path(path).suffix.lower())
        file = directory / relative
        if not file.is_file() or git_blob_sha(file.read_bytes()) != sha:
            data = fetch_blob(repo, revision, path, sha)
            file.parent.mkdir(parents=True, exist_ok=True)
            partial = file.with_suffix('.part')
            partial.write_bytes(data)
            partial.replace(file)
        return {'file': relative.as_posix(), 'class': name, 'split': split,
                'git_blob': sha, 'source_paths': [p for p, _, _ in rows]}

    images, missing = [], []
    with ThreadPoolExecutor(max_workers=12) as pool:
        jobs = {pool.submit(download, group): group[0] for group in sorted(groups.items())}
        for job in as_completed(jobs):
            try:
                images.append(job.result())
            except OSError:
                missing.append(jobs[job])
    report = {'repository': repo, 'revision': revision, 'annotation': 'image-level denomination',
              'expected_unique_images': len(groups), 'missing_blobs': sorted(missing),
              'images': sorted(images, key=lambda row: row['git_blob'])}
    manifest = directory / 'manifest.json'
    partial = manifest.with_suffix('.part')
    partial.write_text(json.dumps(report, indent=2) + '\n')
    partial.replace(manifest)
    print(source, len(images), 'verified images,', len(missing), 'pending', flush=True)
    if missing:
        raise SystemExit(1)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', choices=SOURCES)
    import_photos(parser.parse_args().source)
