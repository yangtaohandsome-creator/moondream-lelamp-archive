from pathlib import Path
root=Path('/media/yangyue/新加卷/moondream_benchmark_20261105/sources/SkyVision.cpp')
p=root/'src/models/moondream/moondream_skills.inc'
s=p.read_text()
if 'MD_BENCH_FRESH' not in s:
 s=s.replace('uint64_t key = md_img_key(rgb, w, h);','uint64_t key = md_img_key(rgb, w, h);\n    if (getenv("MD_BENCH_FRESH") && getenv("MD_BENCH_FRESH")[0] == \'1\') md_cache = MdReqCache();')
 s=s.replace('int th = 0, tw = 0, n_crops = 0;','auto bench_v0 = std::chrono::steady_clock::now();\n    int th = 0, tw = 0, n_crops = 0;',1)
 s=s.replace('const int D = e.model.n_embd;','auto bench_v1 = std::chrono::steady_clock::now();\n    const int D = e.model.n_embd;',1)
 needle='e.step({}, nullptr, prefix_emb.data(), 730, nullptr, true);'
 s=s.replace(needle,needle+'\n    auto bv2=std::chrono::steady_clock::now();\n    fprintf(stderr,"[BENCH_IMAGE] {\\"vision_s\\":%.9f,\\"image_prefill_s\\":%.9f,\\"crops\\":%d,\\"visual_tokens\\":729}\\n",std::chrono::duration<double>(bench_v1-bench_v0).count(),std::chrono::duration<double>(bv2-bench_v1).count(),n_crops);\n    fflush(stderr);',1)
 p.write_text(s)
p=root/'src/models/moondream/moondream_vqa_adapter.inc';s=p.read_text()
if '[BENCH_QUERY]' not in s:
 s=s.replace('if (have_image) {\n','auto bench0=std::chrono::steady_clock::now();\n        if (have_image) {\n',1)
 s=s.replace('if (mode == "detect") {','auto bench1=std::chrono::steady_clock::now();\n        if (mode == "detect") {',1)
 # Only instrument the plain ask branch. Preserve all graph and sampling math.
 mark='// md_ensure_img_prefill left n_past at 730 (or 0 without an image)'
 a,b=s.split(mark,1)
 b=b.replace('int cur = e.step(toks, nullptr);','int cur = e.step(toks, nullptr);\n        auto bench2=std::chrono::steady_clock::now();',1)
 b=b.replace('out_text = e.tok.decode(out);','auto bench3=std::chrono::steady_clock::now();\n        fprintf(stderr,"[BENCH_QUERY] {\\"encode_s\\":%.9f,\\"prefill_s\\":%.9f,\\"decode_s\\":%.9f,\\"n_tokens\\":%zu,\\"eos\\":%s,\\"token_ids\\":[",std::chrono::duration<double>(bench1-bench0).count(),std::chrono::duration<double>(bench2-bench1).count(),std::chrono::duration<double>(bench3-bench2).count(),out.size(),cur==0?"true":"false");\n        for (size_t i=0;i<out.size();++i) fprintf(stderr,"%s%d",i?",":"",out[i]);\n        fprintf(stderr,"]}\\n"); fflush(stderr);\n        out_text = e.tok.decode(out);',1)
 p.write_text(a+mark+b)
p=root/'src/cli/mcp_server.cpp';s=p.read_text()
if 'MD_BENCH_FRESH' not in s:
 s=s.replace('out = run_ask(m, media, question, a.str("mode"), a, err);','setenv("MD_BENCH_FRESH", a.flag("bench_fresh", false) ? "1" : "0", 1);\n    out = run_ask(m, media, question, a.str("mode"), a, err);',1)
 p.write_text(s)
