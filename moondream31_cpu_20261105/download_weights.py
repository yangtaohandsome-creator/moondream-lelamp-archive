"""Resume a verified, range-based download of the unmodified official checkpoint."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import threading
import time
import urllib.request

ROOT = Path('/media/yangyue/新加卷/moondream31_cpu_20261105/model')
DEST = ROOT / 'model.safetensors'
TOTAL = 10505269576
CHUNK = 4 * 1024 * 1024
SHA256 = '26dde16af961d3a486c7b86b9a34fc8487be7917f7e62324b751400ef4d391b4'
URL = 'https://modelscope.cn/models/moondream/moondream3.1-9B-A2B/resolve/master/model.safetensors?download=1'
STATE = ROOT / 'download_ranges_4m.json'

def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    done = set(json.loads(STATE.read_text())) if STATE.exists() else set()
    fd = os.open(DEST, os.O_RDWR | os.O_CREAT, 0o664)
    os.ftruncate(fd, TOTAL)
    lock = threading.Lock()
    start_time = time.monotonic()
    previous = len(done)
    def fetch(index):
        start = index * CHUNK
        end = min(start + CHUNK, TOTAL) - 1
        for attempt in range(6):
            try:
                req = urllib.request.Request(URL + f'&part={index}', headers={'Range': f'bytes={start}-{end}'})
                with urllib.request.urlopen(req, timeout=60) as response:
                    if response.status != 206 or response.headers.get('Content-Range') != f'bytes {start}-{end}/{TOTAL}':
                        raise RuntimeError(f'Incorrect range response: {response.status}, {response.headers}')
                    offset = start
                    while data := response.read(1024 * 1024):
                        os.pwrite(fd, data, offset)
                        offset += len(data)
                    if offset != end + 1:
                        raise RuntimeError(f'Truncated chunk {index}: {offset}')
                with lock:
                    done.add(index)
                    STATE.write_text(json.dumps(sorted(done)))
                    count = len(done)
                    speed = (count - previous) * CHUNK / (time.monotonic() - start_time) / 1e6
                    print(f'{count}/{(TOTAL+CHUNK-1)//CHUNK} chunks; {min(count*CHUNK,TOTAL)/1e9:.2f} GB; {speed:.1f} MB/s', flush=True)
                return
            except Exception as exc:
                print(f'chunk {index} attempt {attempt+1}: {exc}', flush=True)
                if attempt == 5:
                    raise
                time.sleep(min(2 ** attempt, 15))
    try:
        pending = [i for i in range((TOTAL+CHUNK-1)//CHUNK) if i not in done]
        with concurrent.futures.ThreadPoolExecutor(max_workers=24) as pool:
            list(pool.map(fetch, pending))
    finally:
        os.close(fd)
    digest = hashlib.file_digest(DEST.open('rb'), 'sha256').hexdigest()
    print('sha256', digest, flush=True)
    if digest != SHA256:
        raise RuntimeError('Official checkpoint checksum mismatch')
    (ROOT / 'weights_verified.json').write_text(json.dumps({'sha256':digest,'size':TOTAL,'source':URL},indent=2))

if __name__ == '__main__':
    main()
