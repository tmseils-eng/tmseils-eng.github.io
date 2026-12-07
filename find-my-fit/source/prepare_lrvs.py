"""Download LRVS-Fashion academic test data and export a reproducible paired subset."""
from pathlib import Path
import csv
import hashlib
import random
import shutil
import sys
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent
DATA_URL = 'https://zenodo.org/records/11189943/files/products.parquet?download=1'
DATA_MD5 = '1489eaf4fe1a3d5dd4566d4c7720ca04'
WEIGHTS_URL = 'https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth'
WEIGHTS_NAME = 'mobilenet_v3_small-047dcff4.pth'
SEED, LIMIT = 566, 240


def digest(path, algorithm):
    h = hashlib.new(algorithm)
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def download(url, path, algorithm, expected):
    if path.exists() and digest(path, algorithm).startswith(expected):
        print(f'Using verified {path.name}', flush=True)
        return
    tmp = path.with_suffix(path.suffix + '.part')
    print(f'Downloading {path.name} ...', flush=True)
    req = urllib.request.Request(url, headers={'User-Agent': 'FindMyFit-CS566-academic-research/1.0'})
    with urllib.request.urlopen(req, timeout=90) as response, tmp.open('wb') as out:
        shutil.copyfileobj(response, out)
    if not digest(tmp, algorithm).startswith(expected):
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f'Integrity check failed for {path.name}')
    tmp.replace(path)


def jpeg_bytes(value):
    if isinstance(value, dict):
        value = value.get('bytes')
    if isinstance(value, (bytes, bytearray, memoryview)):
        value = bytes(value)
        if value.startswith(b'\xff\xd8'):
            return value
    return None


def export_pairs(rows, destination, weights=None):
    order = list(range(len(rows)))
    random.Random(SEED).shuffle(order)
    seen_hashes = set()
    seen_ids = set()
    selected = []
    for index in order:
        row = rows[index]
        q = jpeg_bytes(row['COMPLEX_IMG'])
        g = jpeg_bytes(row['SIMPLE_IMG'])
        if not q or not g:
            continue
        hq, hg = hashlib.sha256(q).hexdigest(), hashlib.sha256(g).hexdigest()
        pid = row.get('PRODUCT_ID')
        identity = str(index if pid is None else pid)
        if hq == hg or hq in seen_hashes or hg in seen_hashes or identity in seen_ids:
            continue
        seen_hashes.update((hq, hg))
        seen_ids.add(identity)
        selected.append((index, identity, str(row.get('CATEGORY', 'unknown')), q, g))
        if len(selected) >= LIMIT:
            break
    if len(selected) < 20:
        raise RuntimeError(f'Only {len(selected)} usable distinct pairs found; inspect the schema.')
    import io
    manifest = io.StringIO(newline='')
    writer = csv.writer(manifest)
    writer.writerow(['source_row', 'product_id', 'category', 'query', 'gallery'])
    with zipfile.ZipFile(destination, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for n, (index, pid, category, q, g) in enumerate(selected):
            qpath, gpath = f'query/{n:04d}.jpg', f'gallery/{n:04d}.jpg'
            z.writestr(qpath, q)
            z.writestr(gpath, g)
            writer.writerow([index, pid, category, qpath, gpath])
        z.writestr('manifest.csv', manifest.getvalue())
        z.writestr('provenance.txt', f'LRVS-Fashion test products, DOI 10.5281/zenodo.11189943\nSource: {DATA_URL}\nSource MD5: {DATA_MD5}\nSeed: {SEED}\nSelected pairs: {len(selected)}\nAll categories eligible; exact duplicate image bytes and repeated IDs excluded.\nNon-commercial academic research only. Do not publish the raw images or this bundle.\n')
        if weights and weights.is_file():
            z.write(weights, WEIGHTS_NAME)
    return len(selected)


def main():
    import pyarrow.parquet as pq
    data = ROOT / 'products.parquet'
    downloads = Path.home() / 'Downloads' / data.name
    if not data.exists() and downloads.exists() and digest(downloads, 'md5') == DATA_MD5:
        shutil.copy2(downloads, data)
    download(DATA_URL, data, 'md5', DATA_MD5)
    print('Reading product pairs ...', flush=True)
    pf = pq.ParquetFile(data)
    names = pf.schema_arrow.names
    required = ['COMPLEX_IMG', 'SIMPLE_IMG']
    if not all(name in names for name in required):
        raise ValueError(f'Unexpected dataset schema: {names}')
    columns = required + [name for name in ['CATEGORY', 'PRODUCT_ID'] if name in names]
    rows = pf.read(columns=columns).to_pylist()
    weights = ROOT / WEIGHTS_NAME
    try:
        download(WEIGHTS_URL, weights, 'sha256', '047dcff4')
    except Exception as exc:
        print(f'Optional pretrained weight download failed: {exc}\nExporting photo pairs anyway.', flush=True)
        weights = None
    output = ROOT / 'FindMyFit_Real_Data.zip'
    n = export_pairs(rows, output, weights)
    print(f'\nSUCCESS: {n} product pairs exported.\nUpload this file to ChatGPT:\n{output}', flush=True)


if __name__ == '__main__':
    main()
