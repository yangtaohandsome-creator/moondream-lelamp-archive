# Restore this archive

1. Clone this repository and record its exact commit. Open the two top-level
   experiment HTML reports or the Round 2 Chinese text report. Open the answer
   viewer via the Round 2 report. The text results remain accessible before
   restoring media, while image previews depend on restored inputs.
2. Use the published Release assets and their SHA-256 manifest or the precise
   upstream files in `upstream-probes.json`. A range probe checks availability;
   it is not a complete payload check. Verify every fully downloaded artifact
   using the model manifest before loading it.
3. Read `moondream_benchmark_20261105/REPRODUCE.txt` for exact model and tokenizer
   revisions, CPU and CUDA notes, and quantization commands. The current
   SkyVision patch is in this directory. The Round 2 CPU and Vulkan build recipe
   JSON files include CMake arguments and exact upstream llama.cpp source URL.
4. Use the dataset source manifest, downloaded-scene records and frozen
   question manifests to recover licensed inputs and regenerate variants.
   Image and video files without confirmed redistribution permission remain
   on the original workstation. Scripts with hard-coded workstation paths need
   those paths mapped to the target installation. Rebuild the Python environment
   for the target device rather than transferring old virtual environments.

Release archive paths are relative. Extract round2-scoring-results.tar.gz inside
the Round 2 experiment directory. The runtime archive contains distinct cpu and
vulkan trees. Use the target machine's compatible system libraries and driver.
