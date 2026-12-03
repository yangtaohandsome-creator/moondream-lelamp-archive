"""CPU reference adapter for the official Moondream 3.1 FP8/BF16 checkpoint.

Uses the upstream Moondream PyTorch architecture and skills. No additional
quantization: official FP8 experts are expanded using their official row scales
only when used. FP32 arithmetic is necessary on this AVX2-only CPU.
This is a reference port, not the officially supported Photon GPU runtime.
"""
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

import safetensors
import torch
from torch import nn
from torch.nn import functional as F
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'upstream_moondream'))
from moondream.torch.config import MoondreamConfig, TextConfig
from moondream.torch.moondream import MoondreamModel
from moondream.torch import text, region, moondream, vision
from moondream.torch.rope import precompute_freqs_cis


def cpu_moe(x, module, experts_per_token):
    shape = x.shape
    flat = x.reshape(-1, shape[-1])
    logits, ids = module.router(flat).topk(experts_per_token, dim=-1)
    gates = F.softmax(logits, dim=-1, dtype=torch.float32)
    out = torch.zeros_like(flat)
    # Work expert by expert: never expand the full 9B checkpoint to FP32.
    for expert in ids.unique().tolist():
        positions, slots = (ids == expert).nonzero(as_tuple=True)
        inp = flat.index_select(0, positions)
        up = module.fc1.weight[expert].float() * module.up_scale[expert, :, None]
        first, gate = F.linear(inp, up).chunk(2, dim=-1)
        del up
        hidden = F.gelu(first) * (gate + 1)
        down = module.fc2.weight[expert].float() * module.down_scale[expert, :, None]
        value = F.linear(hidden, down)
        del down
        value.mul_(gates[positions, slots, None])
        out.index_add_(0, positions, value)
    return out.reshape(shape)


def cpu_prepare_crops(image, config, device):
    crops, tiling = _original_prepare_crops(image, config, device)
    return crops.float(), tiling


_original_prepare_crops = vision.prepare_crops


def load_model(model_dir, threads=6, context=1536):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    root = Path(model_dir)
    if not (root / 'weights_verified.json').exists():
        raise RuntimeError('Download/checksum must finish before inference.')
    # Use the official Starmie tokenizer locally rather than a network lookup.
    local_tokenizer = Tokenizer.from_file(str(root / 'tokenizer.json'))
    original_tokenizer_loader = moondream.Tokenizer
    class LocalTokenizer:
        @staticmethod
        def from_pretrained(_):
            return local_tokenizer
    moondream.Tokenizer = LocalTokenizer
    config = MoondreamConfig(text=replace(TextConfig(), max_context=context))
    try:
        with torch.device('meta'):
            model = MoondreamModel(config, dtype=torch.float32, setup_caches=False)
            # MD3.1 normalizes hidden states before spatial decoding.
            model.region['ln'] = nn.LayerNorm(config.region.dim, dtype=torch.float32)
    finally:
        moondream.Tokenizer = original_tokenizer_loader

    def source_name(name):
        if name == 'text.wte': return 'text_model.transformer.embd.wte.weight'
        for old,new in [
            ('text.post_ln.', 'text_model.lm_head.ln.'),
            ('text.lm_head.', 'text_model.lm_head.linear.'),
            ('vision.patch_emb.', 'vision_encoder.encoder.model.visual.patch_embed.linear.'),
            ('vision.post_ln.', 'vision_encoder.encoder.model.visual.norm.'),
            ('vision.proj_mlp.', 'vision_encoder.projection.mlp.'),
        ]:
            if name.startswith(old): return new + name[len(old):]
        if name == 'vision.pos_emb': return 'vision_encoder.encoder.model.visual.pos_embed'
        if name.startswith('vision.blocks.'):
            suffix=name[len('vision.blocks.'):].replace('.ln1.', '.norm1.').replace('.ln2.', '.norm2.')
            return 'vision_encoder.encoder.model.visual.blocks.'+suffix
        if name.startswith('text.blocks.'):
            suffix=name[len('text.blocks.'):]
            for old,new in [('.attn.qkv.', '.mixer.Wqkv.'),('.attn.proj.', '.mixer.out_proj.'),
                            ('.attn.tau.wq','.tau_wq'),('.attn.tau.wv','.tau_wv'),('.attn.tau.alpha','.tau_alpha'),
                            ('.mlp.router.','.gate.'),('.mlp.fc1.weight','.mlp.experts.weight'),
                            ('.mlp.fc2.weight','.mlp.output_experts.weight')]:
                # First four text layers have dense fc1/fc2 rather than experts.
                if '.mlp.fc' in old and int(suffix.split('.')[0]) < 4: continue
                suffix=suffix.replace(old,new)
            return 'text_model.transformer.h.'+suffix
        if name.startswith('region.'):
            suffix=name[len('region.'):]
            for old,new in [('coord_encoder.','coordinate_encoder.'),('coord_decoder.','coordinate_head.'),
                            ('size_decoder.','size_head.'),('coord_features','coordinate_features.weight'),
                            ('size_features','size_features.weight')]:
                suffix=suffix.replace(old,new)
            return 'region_model.'+suffix
        raise KeyError(name)

    start=time.monotonic()
    loaded=[]
    with safetensors.safe_open(root / 'model.safetensors', framework='pt', device='cpu') as weights:
        for name,original in list(model.named_parameters()):
            src=source_name(name)
            value=weights.get_tensor(src)
            if name in {'region.coord_features','region.size_features'}:
                value=value.T
            if value.shape != original.shape:
                raise RuntimeError(f'Shape mismatch for {name}: {value.shape} != {original.shape}')
            if value.dtype != torch.float8_e4m3fn:
                value=value.float()
            parent,leaf=name.rsplit('.',1)
            model.get_submodule(parent)._parameters[leaf]=nn.Parameter(value,requires_grad=False)
            loaded.append({'target':name,'source':src,'dtype':str(value.dtype),'shape':list(value.shape)})
        for i in range(4,24):
            module=model.text.blocks[i].mlp
            prefix=f'text_model.transformer.h.{i}.moe_quant'
            module.register_buffer('up_scale',weights.get_tensor(prefix+'.up_scale').float())
            module.register_buffer('down_scale',weights.get_tensor(prefix+'.down_scale').float())
    model.text.freqs_cis=precompute_freqs_cis(32, context)
    model.attn_mask=torch.ones(1,1,context,context,dtype=torch.bool).tril_()
    model.attn_mask[:,:,:730,:730]=True
    model.use_flex_decoding=False
    model._setup_caches()
    model.eval()
    # Higher-level upstream skills keep their original prompt templates.
    text.moe_mlp=cpu_moe
    moondream.prepare_crops=cpu_prepare_crops
    moondream.decode_coordinate=lambda hidden,w: w.coord_decoder(w.ln(hidden))
    moondream.decode_size=lambda hidden,w: w.size_decoder(w.ln(hidden)).view(2,-1)
    meta=[name for name,value in model.named_parameters() if value.is_meta]
    if meta: raise RuntimeError(f'Uninitialized model parameters: {meta}')
    if any(value.device.type != 'cpu' for value in model.parameters()):
        raise RuntimeError('This experiment must use CPU parameters only.')
    (HERE/'loaded_parameters.json').write_text(json.dumps(loaded,indent=2))
    print(f'Model loaded on CPU in {time.monotonic()-start:.1f}s; official FP8 experts + FP32 compute',flush=True)
    return model
