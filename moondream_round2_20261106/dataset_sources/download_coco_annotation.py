"""Extract one official COCO ZIP member using resumable parallel ranges."""
import concurrent.futures
import json
import pathlib
import struct
import zlib
from remote_zip import RangeFile

DATA=pathlib.Path('/media/yangyue/新加卷/moondream_round2_20261106/annotations')
URL='http://images.cocodataset.org/annotations/annotations_trainval2014.zip'

if __name__=='__main__':
    entries=json.load(open(DATA/'coco2014_zip_index.json'))
    entry=next(e for e in entries if e['name']=='annotations/instances_val2014.json')
    r=RangeFile(URL,252872794)
    raw=r._range(entry['offset'],entry['offset']+4095)
    h=struct.unpack('<4s5H3I2H',raw[:30]);off=entry['offset']+30+h[-2]+h[-1]
    cache=DATA/'coco_val_compressed_chunks';cache.mkdir(exist_ok=True)
    chunks=[(i,a,min(off+entry['compressed_size']-1,a+2*1024*1024-1)) for i,a in enumerate(range(off,off+entry['compressed_size'],2*1024*1024))]
    def f(chunk):
        i,a,b=chunk;p=cache/f'{i:03d}.bin'
        if p.exists() and p.stat().st_size==b-a+1:return p
        data=r._range(a,b);partial=p.with_suffix('.part');partial.write_bytes(data);partial.rename(p)
        print('chunk',i,len(data),flush=True);return p
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:paths=list(ex.map(f,chunks))
    out=DATA/'instances_val2014.json';part=out.with_suffix('.json.part');decomp=zlib.decompressobj(-15);crc=0;size=0
    with open(part,'wb') as target:
        for p in paths:
            data=decomp.decompress(p.read_bytes());crc=zlib.crc32(data,crc);size+=len(data);target.write(data)
        data=decomp.flush();crc=zlib.crc32(data,crc);size+=len(data);target.write(data)
    assert crc==entry['crc32'] and size==entry['size'],(crc,size)
    part.rename(out)
    print('validated',out,size,flush=True)
