"""Strict HTTP-range ZIP reader; never falls back to downloading full archives."""
import io
import json
import pathlib
import time
import urllib.request
import zipfile
import struct
import zlib


class RangeFile(io.RawIOBase):
    def __init__(self, url, size=None, block=4*1024*1024):
        self.url, self.position, self.block, self.cache = url, 0, block, {}
        if size is None:
            for attempt in range(5):
                try:
                    with urllib.request.urlopen(urllib.request.Request(url, headers={'Range':'bytes=0-0'}), timeout=40) as r:
                        if r.status != 206: raise RuntimeError('Range support required')
                        size = int(r.headers['Content-Range'].split('/')[-1]);break
                except Exception:
                    if attempt == 4: raise
                    time.sleep(1+attempt)
        self.size = size

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.position
    def seek(self, offset, whence=0):
        self.position = (0 if whence == 0 else self.position if whence == 1 else self.size) + offset
        return self.position

    def _range(self, start, end):
        for attempt in range(5):
            try:
                req = urllib.request.Request(self.url, headers={'Range': f'bytes={start}-{end}'})
                with urllib.request.urlopen(req, timeout=90) as r:
                    if r.status != 206:
                        raise RuntimeError(f'Refusing non-range response {r.status}')
                    data = r.read()
                    if len(data) != end-start+1:
                        raise RuntimeError('Incomplete HTTP range')
                    return data
            except Exception:
                if attempt == 4: raise
                time.sleep(1+attempt)

    def read(self, n=-1):
        if n < 0: n = self.size-self.position
        n = min(n, self.size-self.position)
        if n > 1024**3: raise RuntimeError('Refusing accidental gigabyte read')
        out = bytearray()
        while n > 0:
            b = self.position // self.block
            if b not in self.cache:
                a = b*self.block
                self.cache[b] = self._range(a, min(self.size-1, a+self.block-1))
                if len(self.cache) > 4:
                    del self.cache[next(iter(self.cache))]
            chunk = self.cache[b][self.position % self.block:][:n]
            if not chunk: break
            out.extend(chunk); self.position += len(chunk); n -= len(chunk)
        return bytes(out)


def fetch_member(url, member, destination, size=None):
    destination = pathlib.Path(destination)
    if destination.exists(): return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name+'.part')
    with zipfile.ZipFile(RangeFile(url, size)) as z, z.open(member) as source, open(partial, 'wb') as out:
        while block := source.read(1024*1024): out.write(block)
    partial.rename(destination)
    return destination

def fetch_indexed_member(url, entry, destination, archive_size):
    """One range request per selected member using a previously saved index."""
    destination=pathlib.Path(destination)
    if destination.exists():return destination
    start=entry['offset'];end=min(archive_size-1,start+entry['compressed_size']+4096)
    raw=RangeFile(url,archive_size)._range(start,end)
    header=struct.unpack('<4s5H3I2H',raw[:30])
    if header[0]!=b'PK\x03\x04':raise RuntimeError('Invalid ZIP local header')
    method=header[3];name_len,extra_len=header[-2:]
    name=raw[30:30+name_len].decode('utf8')
    if name!=entry['name']:raise RuntimeError('ZIP index/member mismatch')
    offset=30+name_len+extra_len
    compressed=raw[offset:offset+entry['compressed_size']]
    if len(compressed)!=entry['compressed_size']:raise RuntimeError('Insufficient ZIP range')
    content=compressed if method==0 else zlib.decompress(compressed,-15) if method==8 else None
    if content is None:raise RuntimeError(f'Unsupported ZIP compression {method}')
    if len(content)!=entry['size'] or zlib.crc32(content)!=entry['crc32']:raise RuntimeError('ZIP CRC/length mismatch')
    destination.parent.mkdir(parents=True,exist_ok=True)
    partial=destination.with_name(destination.name+'.part');partial.write_bytes(content);partial.rename(destination)
    return destination


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('url'); p.add_argument('--member'); p.add_argument('--output', required=True);p.add_argument('--size',type=int)
    args = p.parse_args()
    if args.member: fetch_member(args.url, args.member, args.output,args.size)
    else:
        with zipfile.ZipFile(RangeFile(args.url,args.size)) as z:
            entries = [{'name': i.filename, 'size': i.file_size, 'compressed_size': i.compress_size,
                        'offset': i.header_offset, 'crc32': i.CRC} for i in z.infolist()]
        pathlib.Path(args.output).write_text(json.dumps(entries, indent=2))
