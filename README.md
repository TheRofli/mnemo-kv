<p align="center">
  <img src="assets/mnemo-kv-banner.png" alt="mnemo-kv, a sparse KV cache: 256K context in constant RAM" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/TheRofli/mnemo-kv/releases/latest"><img src="assets/icons/download.svg" width="16" height="16" alt="" align="absmiddle" />&nbsp;<b>Download</b></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="#benchmarks"><img src="assets/icons/chart.svg" width="16" height="16" alt="" align="absmiddle" />&nbsp;<b>Benchmarks</b></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="docs/HOW_IT_WORKS.md"><img src="assets/icons/layers.svg" width="16" height="16" alt="" align="absmiddle" />&nbsp;<b>How it works</b></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="#use-it"><img src="assets/icons/code.svg" width="16" height="16" alt="" align="absmiddle" />&nbsp;<b>API</b></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="UPDATES.md"><img src="assets/icons/list.svg" width="16" height="16" alt="" align="absmiddle" />&nbsp;<b>Updates</b></a>
</p>

<br>

**mnemo-kv** is a sparse KV cache for long-context LLM inference on a CPU, RAM and an NVMe drive. Each layer keeps a
small index and a capped pool of 32-token pages in RAM, attends exactly over the pages a query needs, and leaves the
rest on NVMe, so going from 32K to 256K adds little more than the index. No training, a C99 API, and it drops into
`llama.cpp`. It runs the long contexts of [mnemonic](https://github.com/TheRofli/mnemonic).

| Download | Size | |
|---|---:|---|
| [`mnemo-kv-v6.0.0-win64.zip`](https://github.com/TheRofli/mnemo-kv/releases/latest) | 1.1 MB | `mnemo_kv.dll`, static library, header, Python binding, benchmark tool |

[SHA-256 checksums](https://github.com/TheRofli/mnemo-kv/releases/latest) · [Build from source](#use-it) · 29 of 29 tests pass · MIT

## Benchmarks

<p align="center">
  <img src="assets/charts/attention-per-token.svg" alt="Attention time per token for MiniCPM5 from 32K to 256K context: scoring every page grows from 15.1 to 179.8 ms, the page budget stays at 7.9 to 13.7 ms, 13 times less at 256K" width="100%" />
</p>

**Inside mnemonic, the context really filled**, then three chat turns at that depth. Ryzen 7 5800XT, DDR4-3200, Samsung
970 EVO Plus; GPU: RTX 4070 SUPER with at most 2.5 GB of VRAM. Fast mode, generation tokens per second.

| Model | Context | Model on NVMe | Model in RAM | + GPU |
|---|---|---:|---:|---:|
| MiniCPM5-15B-A2.5B | 32K | 19.0 | 21.0 | **30.4** |
| | 128K | 15.3 | 21.7 | **29.2** |
| mneme-1 Preview (15B-A2.5B) | 32K | 18.3 | 22.3 | **31.7** |
| | 128K | 14.7 | 18.5 | **28.7** |
| Qwen4-35B-A3B (57B) | 32K | 14.0 | 14.5 | **27.8** |
| | 128K | 12.2 | 14.3 | **26.1** |

| Also measured | |
|---|---|
| KV cache at 256K, Flint v1.1 (40B) | **322 MiB** instead of 7,168 MiB in FP16, 22× smaller |
| Nanbeige4.3-3B with DFlash2 drafts, GPU sparse attention | 71.3–98.0 tok/s at 32K, 65.9–85.0 at 128K, in 3.8–4.0 GB of VRAM (a dense `Q8_0` cache needs 15.4 GB at 128K) |
| Quality against dense FP16 attention, MiniCPM5 | KL divergence 0.067 at 32K, 0.152 at 128K; top-1 token agreement 88.9% and 90.3% |
| The same at 128K, mneme-1 (a MiniCPM5 fine-tune), Balanced | KL divergence 0.147 with fixed page caps, **0.077** with the caps that grow with the context (v6.0); perplexity gap +9.6% and +0.7% |
| Retrieval, RULER | 18 of 18 at 16K–32K (v2.1); 14 of 16 at 32K and 6 of 7 at 82K, Nanbeige (v5.2) |

<sub>Every run and its raw JSON: [Benchmarks](docs/BENCHMARKS.md).</sub>

## How it works

1. **Score.** Each page has a small summary of its keys. A query scores the summaries of its layer, or reuses the last
   pick while the query barely changes.
2. **Pick.** It takes pages until each head is covered (90% in Fast mode), always keeping the first and the latest pages.
3. **Attend.** It fetches the pages missing from RAM and attends exactly over them, while the next layer's pages load.

Pages are stored as `K8V4` (keys 8-bit, values 4-bit), 2.29× smaller than FP16. The state saves and loads bit-exactly.

| Profile | Pages per step | Best for |
|---|---|---|
| **Lossless** | every page while it fits in RAM (to 32K), then 128 to 192, from 43K 3/32 of the pages (384 to 576 at 128K) | exact code, multi-step reasoning |
| **Balanced** | 96 to 144, until 90% of each head is covered; from 32K 3/32 of the pages (384 to 576 at 128K) | long documents, chat |
| **Turbo** | 64 to 112, at 86% | the fastest 32K–256K |

More, with diagrams: [How it works](docs/HOW_IT_WORKS.md).

## Use it

```powershell
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel 8
ctest --test-dir build -C Release --output-on-failure
```

<details>
<summary><b>C API</b></summary>

```c
#include "mnemo_kv/mnemo_kv.h"

mnemo_kv_config_t cfg;
mnemo_kv_default_config(&cfg);
cfg.kv_quant_mode       = MNEMO_KV_QUANT_K8V4;
cfg.max_budget_pages    = 96;              // Balanced (64 Turbo, 128 Lossless)
cfg.page_frac           = 3.0f / 32.0f;    // v6.0: the caps grow with the context (384 pages at 128K)
cfg.max_ram_pages       = 256;             // constant RAM per layer at any context
cfg.coverage_target     = 0.90f;
cfg.nvme_slab_path      = "D:\\kv_slab.bin";
mnemo_kv_handle_t* kv   = mnemo_kv_create(&cfg);

mnemo_kv_step_batch_mt_fp32(kv, layer, pos0, n_tokens, q, k, v, out, kq_scale, 2048, ith, nth);

void* snap; size_t snap_size;              // save and restore the whole cache, bit-exact
mnemo_kv_save_state(kv, &snap, &snap_size);
mnemo_kv_load_state(kv, snap, snap_size);
mnemo_kv_free_buffer(snap);
mnemo_kv_destroy(kv);
```

Every option: [How it works](docs/HOW_IT_WORKS.md#configuration).

</details>

<br>

<sub>Gleb Mezin · [MIT License](LICENSE) · [Contribute](CONTRIBUTING.md) · [mnemonic](https://github.com/TheRofli/mnemonic) · called `mneme-kv` before v5.0.0</sub>
