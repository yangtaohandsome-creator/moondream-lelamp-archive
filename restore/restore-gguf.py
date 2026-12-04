"""Restore one of the archived custom Moondream 3.1 GGUFs from verified Release parts."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request
import time

BASE = 'https://github.com/yangtaohandsome-creator/moondream-lelamp-archive/releases/download/archive-20261203'
NAMES = ['moondream3.1-' + leaf + '.gguf' for leaf in ('q4k', 'q6k', 'q8_0', 'vision', 'region')]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('name', choices=NAMES)
parser.add_argument('output_directory', type=Path)
args = parser.parse_args()
def fetch(url, limit, start=None, end=None):
    for attempt in range(5):
        try:
            headers = {} if start is None else {'Range': f'bytes={start}-{end}'}
            if start is not None:
                request_url = f'{url}?rehydrate={start}-{end}'
            else:
                request_url = url
            with urllib.request.urlopen(urllib.request.Request(request_url, headers=headers), timeout=25) as response:
                if start is not None:
                    expected_range = f'bytes {start}-{end}/'
                    if response.status != 206 or not response.headers.get('Content-Range', '').startswith(expected_range):
                        raise IOError('unexpected byte range')
                data = response.read(limit + 1)
                if start is not None and len(data) != limit:
                    raise IOError('incomplete byte range')
                if len(data) > limit:
                    raise IOError('response exceeded expected size')
                return data
        except (OSError, ValueError):
            if attempt == 4:
                raise
            time.sleep(attempt + 1)

index = json.loads(fetch(f'{BASE}/{args.name}.reassemble.json', 1024 * 1024))
if index['name'] != args.name or sum(p['bytes'] for p in index['parts']) != index['bytes']:
    raise ValueError('release manifest is inconsistent')
args.output_directory.mkdir(parents=True, exist_ok=True)
dest = args.output_directory / args.name
if dest.exists():
    raise FileExistsError(dest)
partial = dest.with_suffix('.gguf.partial')
whole = hashlib.sha256()
with partial.open('a+b') as output:
    offset = 0
    for i, part in enumerate(index['parts']):
        if part['name'] != f'{args.name}.part{i:03d}':
            raise ValueError('unexpected part name or order')
        output.seek(0, 2)
        available = output.tell() - offset
        if available >= part['bytes']:
            output.seek(offset)
            data = output.read(part['bytes'])
            if hashlib.sha256(data).hexdigest() == part['sha256']:
                whole.update(data)
                offset += len(data)
                continue
        output.truncate(offset)
        output.seek(offset)
        try:
            part_hash = hashlib.sha256()
            for pos in range(0, part['bytes'], 8 * 1024 * 1024):
                length = min(8 * 1024 * 1024, part['bytes'] - pos)
                data = fetch(f"{BASE}/{part['name']}", length, pos, pos + length - 1)
                output.write(data)
                part_hash.update(data)
                whole.update(data)
            if part_hash.hexdigest() != part['sha256']:
                raise RuntimeError(f"failed digest check for {part['name']}")
            output.flush()
            offset += len(data)
            print(f'{part["name"]}: verified', flush=True)
        except BaseException:
            output.truncate(offset)
            raise
    if offset != index['bytes'] or whole.hexdigest() != index['sha256']:
        raise RuntimeError('reassembled model did not match the expected SHA-256')
    output.truncate(offset)
partial.rename(dest)
print(dest)
