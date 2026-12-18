# How mnemo-kv works

Long contexts need a lot of KV cache, but each new token attends strongly to only a small part of it. mnemo-kv keeps a
small index and a fixed set of 32-token pages per layer in RAM, finds the pages that matter for each query, and leaves
the rest on NVMe. The page pool is capped, so going from 64K to 256K context adds only the small index.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/diagrams/mnemo-kv-where-it-lives-dark.svg">
  <img src="../assets/diagrams/mnemo-kv-where-it-lives-light.svg" alt="Where mnemo-kv keeps the KV cache: page index, pinned pages, hot page pool and the attention kernel in RAM; cold pages and saved state on NVMe" width="100%">
</picture>

Each decode step reuses the last selection while the query barely changes, otherwise scores every page against its
index, picks pages until each head is covered, fetches the missing ones and attends exactly over them.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/diagrams/mnemo-kv-decode-step-dark.svg">
  <img src="../assets/diagrams/mnemo-kv-decode-step-light.svg" alt="One decode step: q, reuse check, page scoring, selection; then fetch, exact attention, prefetch for the next layer and output" width="100%">
</picture>

## Memory

- Pages are stored as `K8V4`: keys 8-bit, values 4-bit, 2.29× smaller than FP16.
- When the budget allows, every page stays in RAM; on a tight budget 20% stay in RAM and 80% go to NVMe, capped at 256
  pages per layer. Pages are committed only when written, so a 128K context does not reserve its whole slab at start.
- The whole cache saves and loads bit-exactly (`mnemo_kv_save_state` / `mnemo_kv_load_state`), so a chat can resume
  without reading its prompt again.

## Decode

- A persistent pool of workers (one per physical core) splits page scoring and attention across KV heads and pages,
  with a split-K online-softmax merge.
- Speculative decoding verifies up to 8 draft tokens per step (MTP, DFlash2), picking pages from the first query.
- In mnemonic, a Vulkan path runs the same page selection and paged attention on the GPU, with five head-group shader
  profiles and per-layer slices past Vulkan's 4 GB buffer limit. With GPU Assist the KV cache of the last layers can
  stay in VRAM as a plain cache while mnemo-kv serves the other layers from RAM and NVMe.

## Profiles

| Profile | Pages attended per step | Best for |
| --- | --- | --- |
| **Lossless** | every page while it fits in RAM (to 32K), else 128, up to 192; past 43K 3/32 of the pages | exact code, multi-step reasoning |
| **Balanced** | 96, up to 144 until 90% of each head is covered; picks reused for up to 4 steps; past 32K 3/32 of the pages | long documents, chat |

**Caps that grow with the context (v6.0).** A fixed cap of 96 pages is 9% of a 32K context and 2.3% of a 128K one. With
`page_frac` set, the cap is at least that share of the context's complete pages, the expansion cap 1.5 times it and the
floor of a streaming layer a sixth of it; below the fixed caps nothing changes. At 128K, 3/32 gives 384 / 576 / 64
pages instead of 96 / 144 / 16: mneme-1's KL divergence against dense attention falls from 0.147 to 0.077, for a decode
step of 134 ms instead of 122 ([Benchmarks](BENCHMARKS.md)).
| **Turbo** | 64, up to 112 at 86% coverage; picks reused for up to 6 steps | the fastest 32K–256K decode |

## Configuration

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
cfg.page_frac                 = 3.0f / 32.0f;  // v6.0: the three caps grow with the context (0 = fixed)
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

The release zip also carries `python/mnemo_kv.py`, a Python binding, and `bench_mnemo_kv.exe`, the standalone benchmark
behind the chart in the README.
