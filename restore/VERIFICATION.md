# Verification checkpoint

- GitHub source tarballs for commits `8bfecc20d0f1c559017e9bb1f6fec36efb223660`
  and `3e51b3b3fefc26555d4cc168d777aca99ba88930` were retrieved from the public
  endpoint and checked against the 418-file content manifest.
- Python syntax parsed for all 90 archived Python files. The two reports use
  relative links for the archived results. Input image previews require the
  original media, with unavailable example images visibly marked.
- The three compressed Release artifacts in SHA256SUMS were independently
  downloaded and verified. The recovered llama-server (CPU) and SkyVision
  executables started on the original Linux host.
- The complete pinned llama.cpp source tarball was independently downloaded
  and matched the recorded SHA-256. Rebuilding every target was not part of
  this checkpoint.
- Seven pinned Hugging Face payloads matched their recorded SHA and size in
  upstream headers and matched a 64 KiB byte-range download. The 9B full
  download probe hit a 100-second timeout after about 205 MB, so it did not
  pass a full-content round trip.
- The archive is incomplete for original media, exact custom GGUF exports,
  environment snapshots, and some historical builds. Local originals were
  retained pending recoverability checks.
