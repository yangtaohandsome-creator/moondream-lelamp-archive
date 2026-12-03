"""SkyVision mapping, upstream ggml reference Q4_K/Q6_K quantizers.

No calibration/imatrix. Only expert weights quantized; dense/vision/region F16.
Input is the unchanged official mixed FP8/BF16 checkpoint.
"""
import ctypes as C
from concurrent.futures import ThreadPoolExecutor
import sys
import numpy as np
import gguf
from pathlib import Path

SRC=Path('/media/yangyue/新加卷/moondream_benchmark_20261105/sources/SkyVision.cpp/convert')
sys.path.insert(0,str(SRC))
lib=C.CDLL('/media/yangyue/新加卷/LeLamp-model-lab/d2-gemma-prompt-20261030/cuda/llama-b11756/libggml-base.so')
lib.ggml_row_size.argtypes=[C.c_int,C.c_int64];lib.ggml_row_size.restype=C.c_size_t
lib.ggml_quantize_init.argtypes=[C.c_int]
lib.ggml_quantize_chunk.argtypes=[C.c_int,C.c_void_p,C.c_void_p,C.c_int64,C.c_int64,C.c_int64,C.c_void_p]
lib.ggml_quantize_chunk.restype=C.c_size_t

def quant(a,kind):
    a=np.ascontiguousarray(a,dtype=np.float32)
    n=a.shape[-1];rows=a.size//n;rowbytes=lib.ggml_row_size(int(kind),n)
    out=np.empty((*a.shape[:-1],rowbytes),dtype=np.uint8)
    lib.ggml_quantize_init(int(kind))
    def work(start):
        count=min(256,rows-start)
        done=lib.ggml_quantize_chunk(int(kind),a.ctypes.data,out.ctypes.data,start*n,count,n,None)
        assert done==count*rowbytes,(done,count*rowbytes)
    with ThreadPoolExecutor(max_workers=6) as pool:list(pool.map(work,range(0,rows,256)))
    return out

if __name__=='__main__':
    # Verify offset ABI and packing against a known Q8 implementation first.
    rng=np.random.default_rng(42);a=rng.normal(size=(600,512)).astype('float32')
    for kind in (gguf.GGMLQuantizationType.Q8_0,gguf.GGMLQuantizationType.Q6_K,gguf.GGMLQuantizationType.Q4_K):
        packed=quant(a,kind);decoded=gguf.quants.dequantize(packed,kind)
        assert np.isfinite(decoded).all()
        err=float(np.sqrt(np.mean((decoded-a)**2)))
        assert err<.2,(kind,err)
        print('quantizer validation',kind.name,err,flush=True)
    import q6k
    q6k.quantize_q6_k=lambda a:quant(a,gguf.GGMLQuantizationType.Q6_K)
    original=gguf.quants.quantize
    gguf.quants.quantize=lambda a,k:quant(a,k) if k==gguf.GGMLQuantizationType.Q4_K else original(a,k)
    import convert_hf_to_gguf
    convert_hf_to_gguf.main()
