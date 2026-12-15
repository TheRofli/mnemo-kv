<p align="center">
  <img src="assets/hero-banner.svg" alt="mnemo-kv — sparse KV cache for CPU + NVMe SSD" width="100%" />
</p>

<h3 align="center">Long-context 4K–256K LLM inference on pure CPU — without a GPU.</h3>
<p align="center">Zero training · Constant O(1) KV budget · Per-head anchor &amp; cosine guard · NVMe Direct I/O.</p>

<p align="center">
  <a href="#how-it-works">How it works</a> · <a href="#models">Models</a> · <a href="#profiles">Profiles</a> · <a href="#quickstart"><b>Quickstart</b></a> · <a href="#api">API</a> · <a href="UPDATES.md">Updates</a>
</p>

<p align="center">
  <a href="https://github.com/TheRofli/mnemo-kv/releases/latest"><img src="https://img.shields.io/badge/RELEASE-v5.2.0-2EE6C5?style=for-the-badge&labelColor=111015" alt="Release v5.2.0" /></a>
  <img src="https://img.shields.io/badge/GPU%20REQUIRED-NONE%20(PURE%20CPU)-18D860?style=for-the-badge&labelColor=111015" alt="Pure CPU" />
  <img src="https://img.shields.io/badge/TESTS-28%2F28%20PASS-FFB800?style=for-the-badge&labelColor=111015" alt="28/28 Tests" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/LICENSE-MIT-18D860?style=for-the-badge&labelColor=111015" alt="MIT License" /></a>
</p>

**Free, open source, pure CPU (no GPU needed).** Caps active KV RAM to `≤256` hot pages and streams cold pages from NVMe via Direct I/O — powering [`TheRofli/mnemonic`](https://github.com/TheRofli/mnemonic) and standalone C99 / `llama.cpp` apps.

<sub>Called `mneme-kv` before v5.0.0: [what was renamed](UPDATES.md#v500---mneme-kv-is-now-mnemo-kv).</sub>

## How it works

Long contexts need a lot of KV cache, but each new token attends strongly to only a small part of it. `mnemo-kv` keeps a
small index and a fixed set of 32-token pages per layer in RAM, finds the pages that matter for each query, and leaves
the rest on NVMe. The page pool is capped, so going from 64K to 256K context adds only the small index.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/mnemo-kv-where-it-lives-dark.svg">
  <img src="assets/diagrams/mnemo-kv-where-it-lives-light.svg" alt="Where mnemo-kv keeps the KV cache: page index, pinned pages, hot page pool and the attention kernel in RAM; cold pages and saved state on NVMe" width="100%">
</picture>

Each decode step reuses the last selection while the query barely changes, otherwise scores every page against its
index, picks pages until each head is covered, fetches the missing ones and attends exactly over them.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/mnemo-kv-decode-step-dark.svg">
  <img src="assets/diagrams/mnemo-kv-decode-step-light.svg" alt="One decode step: q, reuse check, page scoring, selection; then fetch, exact attention, prefetch for the next layer and output" width="100%">
</picture>

## Models

Generation speed inside [`mnemonic`](https://github.com/TheRofli/mnemonic) v7.0–v7.2, tok/s, with the context
really filled (then chat turns at that depth). `mnemo-kv` v5.2 keeps the full `K8V4` cache in RAM when the
budget allows without starving experts (lazy zero-`memset` allocation; falls back to 20% RAM / 80% NVMe on tight
budgets), supports up to **`n <= 8` multi-token speculative verification** (`DFlash2` / `MTP`), fans CPU decode out
across an 8-thread persistent pool with split-K attention, and pairs with `mnemonic`'s generalized Vulkan GPU sparse
attention (`C4 v5.2`: 5 head-group profiles `p32_2`/`p48_8`/`p32_4`/`p32_8`/`p64_8` + per-layer `HostStore` slices up
to `256K`).

<details open>
<summary><img src="assets/models/openbmb.png" width="22" alt="" align="middle"> &nbsp;<b>MiniCPM5-15B-A2.5B</b> &nbsp;·&nbsp; 28 attention layers</summary>

<br>

| DDR4-3200 | 32K | 128K |
| --- | ---: | ---: |
| Model on NVMe (SSD mode, 5.9–6.0 GB RAM) | 19.0 | 15.3 |
| Model in RAM | 21.0 | 21.7 |
| Model in RAM + GPU Assist `MAX` | 30.4\* | **29.2** |

<sub>\* At 32K, `MAX` keeps the whole `q8_0` KV cache in VRAM (`GENERATE` runs GPU sparse `mnemo-kv` at 29.1 tok/s, 1.26 GB VRAM); at 128K both `GENERATE` and `MAX` run GPU sparse `mnemo-kv` at 29.2 tok/s in 1.30 GB VRAM.</sub>

</details>

<details open>
<summary><img src="assets/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B (57B)</b> &nbsp;·&nbsp; 10 attention layers</summary>

<br>

| DDR4-3200 | 32K | 128K |
| --- | ---: | ---: |
| Model on NVMe (SSD mode, 11.4–15.1 GB RAM) | 14.0 | 12.2 |
| Model in RAM | 14.5 | 14.3 |
| Model in RAM + GPU Assist `MAX` | **27.8** | **26.1** |

<sub>With zero-copy CPU indexer placement and all 41 dense layers on GPU (`2.51 GB ≤ 2.56 GB` VRAM).</sub>

</details>

<details open>
<summary><b>Nanbeige4.3-3B (4B Looped)</b> &nbsp;·&nbsp; 44 attention layers (48Q / 8KV, `DFlash2 n<=8`)</summary>

<br>

| RTX 4070 SUPER + DDR4-3200 (`mnemonic v7.2.0`) | 32K (24K filled) | 128K (96K filled) |
| --- | ---: | ---: |
| GPU + `DFlash2` + `C4 v5.2` (`Lossless`) | **71.3** | **65.9** |
| GPU + `DFlash2` + `C4 v5.2` (`Balanced`) | **84.3** | **73.8** |
| GPU + `DFlash2` + `C4 v5.2` (`Turbo`) | **88.8–98.0** | **85.0** *(81.6 in 3.7 GB)* |
| 4 GB GPU (`2.58 GB` VRAM, no `DFlash2`, `slots=128`) | **51.2** | — |

<sub>Measured inside `3.75–4.04 GB` VRAM (`LLAMA_DFLASH_MAX_KV=4096`), vs stock `Q8_0` 128K KV requiring `15.4 GB` VRAM (OOM). 32K RULER: `14/16 = 87.5%` (Lossless), 82K RULER: `6/7 = 85.7%` (Balanced, incl. `VT-4hop` PASS at `69.7 tok/s`).</sub>

</details>

**Reading the prompt** (prefill), tok/s over the whole prompt:

| | MiniCPM5, 32K | MiniCPM5, 128K | Qwen4, 32K | Qwen4, 128K |
| --- | ---: | ---: | ---: | ---: |
| CPU | 113 | 109 | 71 | 54 |
| GPU Assist `MAX` | **1,886** | **141** | **279** | **148** |

<sub>Ryzen 7 5800XT, DDR4-3200, Samsung 970 EVO Plus, RTX 4070 SUPER. With GPU Assist the KV cache of the last layers can
stay in VRAM (`llama.cpp` cache, `LLAMA_KV_GPU_LAYERS=N`); `mnemo-kv` serves the other layers from RAM and NVMe
(`LLAMA_MNEMO_KV_SPLIT=1`), and its state save / load covers both. Every run:
[mnemonic benchmarks](https://github.com/TheRofli/mnemonic/blob/main/docs/BENCHMARKS.md).</sub>

## Profiles

All profiles store pages in `K8V4` (keys 8-bit, values 4-bit, 2.29× smaller than FP16).

| Profile | Pages attended per step | Best for |
| --- | --- | --- |
| **Lossless** | every page while it fits in RAM (≤ 32K), else 128, up to 192 | Exact coding, multi-hop |
| **Balanced** | 96, up to 144 until 90% of each head is covered; picks reused for ≤ 4 steps | Long documents, chat |
| **Turbo** | 64, up to 112 at 86% coverage; picks reused for ≤ 6 steps | Fastest 32K–256K decode |

## Quickstart

**[Download `mnemo-kv` v5.2.0 for Windows x64 →](https://github.com/TheRofli/mnemo-kv/releases/latest)**
<sub>`mnemo_kv.dll`, `mnemo_kv_static.lib`, `mnemo_kv.h`, `python/mnemo_kv.py`, `bench_mnemo_kv.exe`.</sub>

```powershell
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel 8
ctest --test-dir build -C Release --output-on-failure
```

## API

```c
#include "mnemo_kv/mnemo_kv.h"

mnemo_kv_config_t cfg;
mnemo_kv_default_config(&cfg);
cfg.kv_quant_mode             = MNEMO_KV_QUANT_K8V4;
cfg.enable_hierarchical_quest = 0;      // flat page scan (what mnemonic uses; superblocks dropped pages at 128K)
cfg.max_budget_pages          = 96;     // Balanced (64 Turbo, 128 Lossless)
cfg.min_budget_pages          = 16;
cfg.max_ram_pages             = 256;    // constant RAM per layer at any context
cfg.step_reuse_interval       = 4;
cfg.reuse_cosine_thresh       = 0.85f;
cfg.reuse_min_head_cosine     = 0.70f;
cfg.coverage_target           = 0.90f;
cfg.expand_max_pages          = 144;
cfg.adaptive_top_p            = 0.85f;
cfg.num_threads               = 1;      // 0 extra OS threads with the cooperative _mt_ calls
cfg.nvme_slab_path            = "D:\\kv_slab.bin";
mnemo_kv_handle_t* kv         = mnemo_kv_create(&cfg);

mnemo_kv_step_batch_mt_fp32(kv, layer, pos0, n_tokens, q, k, v, out, kq_scale, 2048, ith, nth);

void* snap; size_t snap_size;                       // persist and restore the whole cache
mnemo_kv_save_state(kv, &snap, &snap_size);
mnemo_kv_load_state(kv, snap, snap_size);           // bit-exact; 0 on success
mnemo_kv_free_buffer(snap);
mnemo_kv_destroy(kv);
```

[Updates](UPDATES.md) · [Benchmarks](docs/BENCHMARKS.md) · [`TheRofli/mnemonic`](https://github.com/TheRofli/mnemonic) · [Contribute](CONTRIBUTING.md) · [MIT License](LICENSE)
