"""Curated, locally verified model configurations. No model imports on UI startup."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
PYTHON = HERE.parent / 'moondream_benchmark_20261105/.venv/bin/python'


def native(id, label, key, device, note, reasoning=False):
    return dict(id=id, label=label, engine='native', key=key, device=device,
                note=note, reasoning=reasoning)


MODELS = [
    native('md2_apr_qat4_cuda', '2B 官方 QAT4 · GPU（推荐）', 'md2_apr_qat4', 'cuda',
           '2025-04-14 官方量化感知训练版；建议 378px。756px 在本机可能显存不足。'),
    native('md2_apr_ptq4_cuda', '2B PTQ INT4 · GPU', 'md2_apr_ptq4', 'cuda',
           '同一 April 基座，文本线性层 INT4 / group128；视觉与 region 保留浮点。'),
    dict(id='md2_gguf_q8_cuda', label='旧版 2B Q8 · CPU/GPU 混合（快速）', engine='llama',
         file='moondream2-text-q8_0.gguf', device='cuda', reasoning=False,
         note='历史 GGUF 基座，非 April 官方同检查点；输入 embedding 在 CPU，其余与视觉在 GPU。'),
    native('md2_apr_cpu', '2B 原始版 · CPU', 'md2_apr', 'cpu',
           '2025-04-14 原始发布权重；CPU 按 FP32 运行，作为量化对照。'),
    native('md2_apr_qat4_cpu', '2B 官方 QAT4 · CPU', 'md2_apr_qat4', 'cpu',
           '与推荐 GPU 方案相同权重，便于直接比较 CPU / GPU；CPU 速度可能较慢。'),
    dict(id='md31_q4_cpu', label='3.1 9B MoE Q4_K · CPU（推荐）', engine='sky',
         file='moondream3.1-q4k.gguf', device='cpu', reasoning=True,
         note='SkyContact GGUF：仅专家 Q4_K，其余 F16；SkyVision.cpp 引擎，约 8GiB 内存。'),
    dict(id='md31_q6_cpu', label='3.1 9B MoE Q6_K · CPU', engine='sky',
         file='moondream3.1-q6k.gguf', device='cpu', reasoning=True,
         note='SkyContact GGUF：仅专家 Q6_K，其余 F16；约 10GiB 内存，与同基座 Q4 对照。'),
    native('md31_original_cpu', '3.1 9B 原始发布版 · CPU（慢）', 'md31_original', 'cpu',
           '原文件混合 FP8/BF16，CPU 参考适配展开 FP32；数值对齐尚未完全验证，约 18GiB 内存。', True),
]
BY_ID = {c['id']: c for c in MODELS}
DEFAULT_COMPARE = ['md2_apr_qat4_cuda', 'md2_apr_ptq4_cuda', 'md31_q4_cpu']
