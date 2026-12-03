# LeLamp Moondream experiments

- [Round 1 diagnostic benchmark](moondream_benchmark_20261105/report.html)
- [Round 2 Chinese report](moondream_round2_20261106/report.html)
- [Round 2 Chinese plain text](moondream_round2_20261106/results/analysis_20261111/中文分析报告.txt)
- [Camera app instructions](moondream31_cpu_20261105/CAMERA_APP.txt)
- [Migration handoff](MOONDREAM_NEW_DEVICE_HANDOFF_20261130.txt)

This public snapshot contains experiment code, reports, frozen question manifests,
raw results, selected synthetic fixtures, and exact model and build provenance.
HTML reports can be opened locally after checkout. Example image and video media
have limited redistribution rights and are not included by default. The answer
viewer data is present, while source images must be restored separately. Some
historical reports reference the original workstation paths.

See Round 1 `REPRODUCE.txt` and `results/manifest.json` for pinned model revisions,
file hashes, dependencies, and engine build instructions. See Round 2
`RUN_COMMANDS.txt` for scoring commands. The recorded paths name the original
workstation. Map those paths to the target machine before running old scripts.
Rebuild virtual environments for the target machine.

`archive-manifest.json` lists SHA-256 and sizes of staged files. The public
snapshot excludes model binaries, virtual environments, third-party media,
upstream checkouts, and compiled artifacts. Their reproducibility is tracked
separately, and their local copies are still required until verified.
