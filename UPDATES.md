# Updates

What changed in each version of `mnemo-kv`, newest first. Binaries for released versions are on the
[Releases](https://github.com/TheRofli/mnemo-kv/releases) page; v5.0.0 is the first binary release with the v4.2
and v4.3 work, which shipped inside [`mnemonic`](https://github.com/TheRofli/mnemonic) before.

## v6.0.0 - Page caps that grow with the context

*2026-12-18 · ABI change: `mnemo_kv_config_t` has one more field (`page_frac`); saved `MNKV` states remain compatible*

- **`page_frac` (mode D).** The page caps were fixed numbers: `max_budget_pages` 96 is 9% of a 32K context and 2.3% of a
  128K one. With `page_frac` set, at every step the cap is at least that share of the layer's complete pages, the
  expansion cap (`expand_max_pages`) 1.5 times it and the floor of a streaming layer (`min_budget_pages`) a sixth of it.
  Below the fixed caps nothing changes, and `page_frac = 0` (the default) keeps them bit for bit. `llama.cpp` bridge:
  `LLAMA_MNEMO_KV_PAGE_FRAC`.
- **Measured** with mneme-1 Preview `Q4_K` (a MiniCPM5 fine-tune) at 128K, 512 tokens teacher-forced against the same
  model with dense FP16 attention, Balanced settings: KL divergence 0.147 -> **0.077** with `page_frac = 3/32` (384 /
  576 / 64 pages at 128K), perplexity gap +9.6% -> +0.7%, divergence on retrieval spans 0.190 -> 0.086, decode step 122 ->
  134 ms. What did not help: re-scoring every step (0.145), a 95% coverage target (0.163), a 25% budget (0.158).
- **Python binding:** `MnemoKVConfig` carries `enable_hadamard` and `page_frac` (the struct ended one field early since
  v4.2).
- **29/29 tests pass**, the new one on the caps at 32K, 64K and 128K.
- Ships in [mnemonic v9.2.0](https://github.com/TheRofli/mnemonic/releases/tag/v9.2.0), Balanced and Lossless.

## v5.2.0 — 8-token speculative verify fast path (`DFlash2`) & lazy `direct_ram_` allocation (`-9 GiB` 128K startup peak)

*2026-12-15 · ABI-compatible; saved `MNKV` states remain compatible*

- **8-token speculative verification (`n_tokens <= 8`) in `kv_engine.cpp`:** extends the persistent parallel decode pool,
  Quest step-reuse, and cross-step prefetch from `n_tokens <= 4` (MTP) to `n_tokens <= 8` (`DFlash2` block-diffusion
  speculation), selecting Quest pages from anchor query `q[0]`. Lifts CPU `mnemo-kv` on `Nanbeige4.3-3B + DFlash2` by
  **`5.6×` at 12K (`6.5 → 36.3 tok/s`)** and **`10.3×` at 32K (`1.98 → 20.4 tok/s`)**.
- **Lazy `direct_ram_` slab allocation (`-9.0 GiB` live RAM peak at 128K):** removes eager `memset(0)` across uncommitted
  `direct_ram_` pages on `mnemo_kv_create()`, letting Windows commit virtual pages on demand. On 44-layer 8-KV
  `Nanbeige4.3-3B` at `128K`, live startup Working Set drops from **`21.79 GiB → 12.75 GiB`**.
- **Pairs with `mnemonic` v7.2.0 generalized Vulkan GPU sparse attention (`C4 v5.2`):** supports 5 GQA shader profiles
  (`p32_2`, `p48_8`, `p32_4`, `p32_8`, `p64_8`), multi-token `n = 1..8` causal verification, zero-wipe rollback, and
  per-layer `HostStore` descriptor slices past Vulkan's 4 GiB SSBO cap — delivering **`71.3–98.0 tok/s` at 32K** and
  **`65.9–85.0 tok/s` at 128K** on `Nanbeige4.3-3B` (`44L × 8KV`).
- **28/28 C++20/C99 unit tests PASS** (`ctest -C Release`).

## v5.1.0 — parallel CPU decode pool, split-K attention, RAM-first tiering, and Vulkan GPU sparse path

*2026-12-14 · ABI-compatible; saved `MNKV` states remain compatible*

- **Persistent parallel decode pool & split-K attention (`mnemo_kv_set_decode_threads`, `LLAMA_MNEMO_KV_DECODE_THREADS`):**
  decode attention no longer stalls on 2-KV-head models (`MiniCPM5`, `mneme-1`, `Qwen4`) under `ggml`'s small decode
  thread count (`-t 3` / `-t 4`). A persistent worker pool (1 thread per physical core) splits both Quest scoring and
  paged `K8V4` attention across KV heads and selected pages (`split-K` online-softmax merge), cutting filled-128K CPU
  KV latency and lifting `MiniCPM5` Full-RAM `32K / 128K` from **12.8 / 11.8 → 21.0 / 21.7 tok/s** inside
  [`mnemonic` v7.0.0](https://github.com/TheRofli/mnemonic/releases/tag/v7.0.0).
- **RAM-first `K8V4` tiering when budget permits:** keeps all `K8V4` pages in RAM (`ram_frac = 1.0`, zero NVMe page
  faults) on Full-RAM and healthy 6 GB SSD budgets while preserving the `20% RAM / 80% NVMe` (`≤256` pages) cap on tight
  budgets. `MiniCPM5` 6 GB SSD jumps **11.9 / 11.1 → 19.0 / 15.3 tok/s** at filled 32K / 128K.
- **Native Vulkan GPU sparse attention support (`mnemonic` v7.0.0 `LLAMA_MNEMO_KV_GPU=1`):** exposes direct host
  page/index snapshots for GPU-side 512-slot `K8V4` page caching and Vulkan Quest + paged attention, lifting `MiniCPM5`
  `MAX` at filled 128K from **13.1 → 29.2 tok/s (`2.23×`)** at **1.30 GB VRAM** (down from 2.08 GB) and `32K` KLD
  `0.0654` vs `0.0673` on CPU.
- **Zero-copy Qwen4 QSA path & prompt-cache `state_clear` fix:** Qwen4 GPU Assist `MAX` jumps from **10.2 → 27.8 tok/s**
  (32K) and **4.0 → 26.1 tok/s** (128K), and incompatible disk prompt-cache snapshots are cleanly discarded instead of
  tripping `llama_kv_cache::state_clear`.
- **28/28 C++20/C99 unit tests PASS** (`/W4`, 0 warnings).

## v5.0.0 - mneme-kv is now mnemo-kv

*2026-12-11 · breaking: names only; the algorithm and the saved-state format are unchanged*

The library takes the name of the app it was written for. Everything that carried the old name was renamed:

| Before | Now |
| --- | --- |
| `TheRofli/mneme-kv` | `TheRofli/mnemo-kv` *(GitHub redirects the old address)* |
| `include/mneme_kv/mneme_kv.h` | `include/mnemo_kv/mnemo_kv.h` |
| `mneme_kv_*` functions and types, `MNEME_KV_*` constants | `mnemo_kv_*`, `MNEMO_KV_*` |
| `mneme_kv.dll`, `mneme_kv_static.lib`, `python/mneme_kv.py`, `bench_mneme_kv.exe` | `mnemo_kv.dll`, `mnemo_kv_static.lib`, `python/mnemo_kv.py`, `bench_mnemo_kv.exe` |
| CMake options `MNEME_KV_BUILD_TESTS` / `_BENCH` | `MNEMO_KV_BUILD_TESTS` / `_BENCH` |
| `LLAMA_MNEME_KV*` variables of the `llama.cpp` integration | `LLAMA_MNEMO_KV*` |
| KV slab files `mneme_kv_slab_*.bin` | `mnemo_kv_slab_*.bin` |

- A state saved by v4.2 / v4.3 still loads: it starts with the same `MNKV` header.
- [`mnemonic` v6.9.0](https://github.com/TheRofli/mnemonic/releases/tag/v6.9.0) uses the new names. It reads the KV
  settings saved under the old names, keeps the prompt caches made before (same folders), and still removes old slab
  files.
- First binary release since v4.1.0: it includes state save / load (v4.2) and the prompt tiles for prefill (v4.3).

## The KV cache in three tiers in mnemonic v6.8.8

*2026-12-11 · `llama.cpp` integration; no change to the library*

- `mnemo-kv` no longer needs every layer's KV cache. With `LLAMA_MNEMO_KV_SPLIT=1` it serves the layers whose KV cache
  is in RAM, and the other layers keep a `llama.cpp` cache on their device. With `-nkvo`,
  `LLAMA_KV_GPU_LAYERS=N` keeps the KV cache of the last N layers in VRAM. Before, `mnemo-kv` turned itself off as
  soon as one layer's KV cache was offloaded. Slot save / restore writes the `mnemo-kv` state and the standard layers'
  cells.
- In `mnemonic`'s GPU Assist the preset's leftover VRAM now holds the KV cache of the last layers. MiniCPM5,
  tok/s by the number of 28 layers with their KV in VRAM:

| Layers with their KV in VRAM | 0 | 9 | 18 | 27 |
| --- | ---: | ---: | ---: | ---: |
| 32K context | 29.7 *(1.05 GB)* | 32.6 *(1.24 GB)* | 35.0 *(1.30 GB)* | 36.9 *(1.59 GB)* |

  At 128K: 29.4 → 32.1 tok/s with 9 layers (1.8 GB). Measured in `mnemonic v6.8.8`, 128K context:

| Model, 128K context | CPU only | GPU Assist `GENERATE` | GPU Assist `MAX` |
| --- | ---: | ---: | ---: |
| MiniCPM5-15B-A2.5B | 23.3 tok/s | **29.8 tok/s** *(1.0 GB VRAM)* | **32.1 tok/s** *(1.6 GB VRAM, KV of 7 of 28 layers in VRAM)* |
| Qwen4-35B-A3B *(own MTP)* | 14.7 tok/s | **16.4 tok/s** *(1.3 GB VRAM)* | **24.9 tok/s** *(2.2 GB VRAM)* |

## Next to GPU Assist in mnemonic v6.8.5–v6.8.6

*2026-12-11 · no change to the library*

- At long contexts `mnemonic`'s GPU Assist now puts the model's dense weights on the GPU and leaves the KV cache and
  attention with `mnemo-kv` in RAM and on NVMe (`llama.cpp -nkvo`), so VRAM no longer grows with the context.
- Qwen4's QSA indexer cache now stays with its operations on the CPU; before, every GPU layer copied the whole index
  (63 MiB per layer at 128K) to the GPU twice per token. Measured in `mnemonic v6.8.6`, 128K context:

| Model, 128K context | CPU only | GPU Assist `GENERATE` | GPU Assist `MAX` |
| --- | ---: | ---: | ---: |
| MiniCPM5-15B-A2.5B | 23.3 tok/s | **29.2 tok/s** *(1.0 GB VRAM)* | **29.2 tok/s** *(1.0 GB VRAM)* |
| Qwen4-35B-A3B | 12.4 tok/s | **14.5 tok/s** *(1.4 GB VRAM)* | **18.2 tok/s** *(1.8 GB VRAM)* |

## v4.3 — prompt tiles

*on `main`, not yet a binary release*

- Prompt processing (more than 4 tokens per call) now attends in blocks of 32 keys. K is scored from a transposed block
  (2 queries × 32 keys per step), every V row is dequantized once per block instead of once per query, and P·V
  accumulates in registers.
- Attention stays exact: test 28 runs FP16 pages, 4 threads and prompt chunks of 256/200/77/67 tokens (partial blocks and
  pages) against an FP64 causal reference, max error < 1e-5.
- `bench/bench_prefill.cpp` times the kernel alone (2K prompt, MiniCPM5 shape, 8 threads, `K8V4`: 101–154 ms per layer at
  `ub` 256–2048).
- In `mnemonic` (MiniCPM5-15B-A2.5B, Balanced, 2K prompt, Ryzen 7 5800XT): prompt **95 → 109 tok/s** on the CPU, and
  **197 → 366 tok/s** with GPU weight streaming (RTX 4070 SUPER, best `ub` 512 before, 1024 now; at `ub` 2048: 147 → 360).

## v4.2 — persistent KV state and Walsh-Hadamard rotation

*on `main`, not yet a binary release*

- **Persistent KV state:** `mnemo_kv_save_state` / `mnemo_kv_load_state` serialize every layer (RAM pages, pages already
  evicted to the NVMe slab, the partial tail page and the Quest index) and restore it bit-exactly into a fresh engine,
  also with another slab file. Incompatible snapshots are rejected, never half-loaded. In `mnemonic` this backs
  llama-server slot save/restore and its NVMe prompt-cache tier: a 15.9K-token agent prefix is restored in ~0.2 s, and an
  agent session after an engine restart starts in 2.9 s instead of 105 s.
- **Walsh-Hadamard K/V rotation** (`enable_hadamard`, power-of-two `head_dim`): orthogonal, self-inverse FWHT on
  Q/K/V and the output, smooths channel outliers before `K8V4` quantization without changing exact attention.
- Tests 26–27 cover both (`FP16`, `Q8_0` and `K8V4+Hadamard`, RAM-only and RAM+NVMe).

## v4.1.0 — per-head retrieval protection

*2026-12-08*

- **Per-head min-cosine guard** (`reuse_min_head_cosine`): a single retrieval head that changes focus can no longer be
  masked by many streaming heads during selection reuse.
- **Per-head top-1 / top-2 anchor protection** and a per-head safe `adaptive_top_p`, at both index levels.
- **Coverage-driven expansion** (`coverage_target`, `expand_max_pages`): heads whose selection misses too much of their
  estimated mass get more pages, within LRU headroom; coverage telemetry is exported.
- Fix: `recent_pages` can no longer be truncated when the page budget exceeds the RAM slots.
- The two-level index starts at ≥ 32K, so 16K uses the exact flat index.
- 32K deep-position KLD vs stock FP16 (128 real decode steps): Agent-Safe 0.119 (−52% vs v4.0), Turbo 0.164 (−34%).
- MiniCPM5 32K RULER (49 paired queries / 69 items): v4.0 Turbo 38/69 → v4.1 Turbo 51/69, Balanced 52/69, Agent-Safe
  58/69. Qwen4 32K: 29/29.
- 25/25 tests.

## v4.0.0 — constant budget for 64K–256K

*2026-12-07*

- **Two-level index:** 8-page superblocks are scored before single pages, cutting 64K–256K index scans 13.1–14.9× vs v3.0.
- **Constant page budget** (`max_budget_pages`, 64 Turbo / 96 Balanced): 128K stays at 2.78 ms of KV time per token.
- **Constant RAM cap** (`max_ram_pages = 256`): MiniCPM5 at 128K needs 224 MiB of hot KV instead of 3,584 MiB FP16;
  Flint v1.1 at 256K 322 MiB instead of 7,168 MiB.
- **Cosine-guarded selection reuse** (`reuse_cosine_thresh = 0.85`): selections are reused across steps and refreshed
  when the query shifts.
- **Learned attention sinks** (`mnemo_kv_step_batch_sinks_mt_fp32`) for Flint v1.1 / GPT-OSS style layers.
- MiniCPM5: 14.7 tok/s at 32K, 15.1 at 64K, 16.0 at 128K (live, DDR4-3200).
- 20/20 tests.

## v3.0.0 — cooperative threads, 4× lower KV overhead

*2026-12-07*

- **Cooperative API** (`mnemo_kv_step_batch_mt_fp32`): runs on the host's worker threads, no extra OS threads.
- Faster AVX2 kernels (offset-binary unsigned K, two-pass block-max softmax, sparse-V skip).
- **Selection reuse** across 4 decode steps (`step_reuse_interval = 4`), always refreshed after prefill, truncation and
  every closed page.
- MiniCPM5 32K: 14.1 tok/s in 5.6 GiB (SSD), 14.3–17.8 tok/s Full-RAM. 12/12 RULER at 16K–32K. 16/16 tests.

## v2.1.0 — `K8V4` pages and GQA-tiled attention

*2026-12-07*

- **GQA + token-tiled AVX2 attention:** K is loaded and V dequantized once for all query heads that share a KV head.
  MiniCPM5 4K decode 11.9 → 16.9 tok/s.
- **`K8V4` pages:** `Q8_0` keys and `Q4_0` values, 2.29× smaller than FP16 in RAM and on NVMe.
- **Score-adaptive per-layer budget** (`adaptive_top_p`), MTP speculation (`n ≤ 4`) and native QSA support.
- 18/18 RULER at 16K–32K. 15/15 tests.
