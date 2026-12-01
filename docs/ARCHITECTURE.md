# Project Horizon — Technical Architecture

## 1. Why Native 4-Bit `DeepSeek-V4.1-Flash-1017` Stalls Standard Engines

`DeepSeek-V4.1-Flash-1017` (`748 B` total / `32 B` active) combines `40` Mixture-of-Experts layers (`384` routed experts/layer, `top_k = 6` + `1` `Q8_0` shared expert, `n_embd = 5120`, `n_ff_exp = 2304`), Multi-Head Latent + Heterogeneous Cross-Attention (`MLA` / `HCA` anchored at `Layer 20`), and a `188.83 GiB` N-gram Engram table (`per_layer_token_embd.weight` at Layers `1` & `23`):
1. **Scattered `down_exps` Reads:** In stock `[2304, 5120, 384]` layout, intermediate neurons sit on the inner dimension (`ne[0] = 2304`), turning sub-expert execution into thousands of tiny strided reads that collapse NVMe bandwidth.
2. **Unsloth Shard 8 `MXFP8` Enum Mismatch:** `UD-Q4_K_XL` Shard 8 (`202.76 GB`) encodes `type = 43` as **33-byte `MXFP8` blocks (`1B E8M0 + 32B FP8_E4M3` = `264` B/row)**, whereas upstream `llama.cpp` treats `GGML_TYPE_F8_E4M3 = 43` as unscaled `256` B/row — shifting rows and exploding Layer 1 `engram_out` RMS by `500×` (`36.24` vs `0.098`).
3. **PCIe & Phantom Lookahead Churn:** Naive `L1/L2` caching duplicates `HBM2` blocks in host RAM and saturates PCIe Gen3 (`~6 GB/s/card`) and QLC NVMe queues with cold tail misses.

---

## 2. Core Engine Subsystems (`patches/llama-cpp-event-horizon-v21.patch`)

### 2.1 `4096`-Aligned `256`-Neuron `MXFP4` Slab Geometry (`cuda/libmxfp4_slice_dsv41.cu`)
- Retains **100% of all `2,304` neurons (`9` slabs of `256` neurons)** per expert, sorted descending by coupled gate/down energy $S_j = \|W_{\text{down}}[:,j]\|_2 \cdot \|W_{\text{gate}}[j,:]\|_2$, and transposes `down_exps` to `[256, 46080, 384]`.
- Every slab is `(5120 / 32) × 17 × 256 = 696,320` bytes = **`170 × 4,096` bytes** (`general.alignment = 4096`, `data_start = 4096`), allowing zero-bounce `io_uring` `O_DIRECT` reads straight into `cudaMallocHost` staging buffers at `768n` (`3` slabs), `1,536n` (`6` slabs), or lossless `2,304n` (`9` slabs).

### 2.2 Zero-RAM `pread` 33-Byte `MXFP8` Engram Gather (`src/models/deepseek41.cpp`)
- Auto-detects 33-byte `MXFP8` Engram shards at load time (`file_size >= offs + 202,758,032,400`), `dup()`s the Shard 8 descriptor, and `pread`s + dequantizes only the `16` hashed rows/token (`4,224` B/token) directly into `F32` (`cosine = 0.997244` vs `IQ4_NL`, `0` host RAM consumed).

### 2.3 Hardware-Adaptive Non-Overlapping `768n` `L1` + Zero-Copy Pinned `L2` (`tools/autotune.py`)
- **`L1` GPU HBM/GDDR (`KIMI_BLOCK512_L1=1`):** Splits `moe_cache` into `768`-neuron (`3`-slab) blocks (`[3, 384]` `I32` `slot_map`), permanently pinning `n_hbm` full `2,304n` specialists + `eh_hbm_pin_1blk` `768n` core blocks while guaranteeing `>= 20` dynamic LRU blocks/layer on any GPU size.
- **Zero-Overlap `L2` (`PwItem.s0`):** Stores only tail slabs `3..8` (`n_l9`) and `3..5` (`n_l6`) in `cudaMallocHost` Pinned DDR for specialists whose `blk 0` (`slabs 0..2`) is already pinned in `L1`, plus `slabs 0..2` (`n_l3`) for mid-tier specialists — covering `204+` unique specialists/layer on `64 GB` VRAM + `64 GB` RAM with zero duplicate slabs.

### 2.4 `HBM2-First` Cache-Mode Router (`cache_mode = 0..3`) & Speculative Verification
- Separates `(l1_blks, l2_blks, ram_blks)` residency across `L1 | L2` (`has_block_unlocked`), leaves `109` HBM2 block slots/layer dynamically evictable (`EH_HBM_PIN_1BLK=0`), guards `rank == 0` across both `n_tok > 24` prefill (`ZMask192` overflow-safe) and decode (`>= 1,536n`), and prevents cross-layer async lookahead from re-reading `L1 | L2`-resident blocks off NVMe.
- Pairs isolated `Q8_0` `D-Spark` block-diffusion drafting (`LLAMA_DFLASH_DEV=0`) with active-expert router weight renormalization ($\sum_{i \in \text{kept}} w_i = 2.5$, `74–85%` draft acceptance) and 8-worker `PleIoPool` (`QD=8` `pread`, `65–78 tok/s` cold prefill / `106–113 tok/s` warm prefill).

### 2.5 Long-Context Multi-Turn Tool Calling (`--reasoning-preserve` & DSML GBNF Guard)
- Enforces `PARAM_START` / `INVOKE_START` / `"</parameter>"` exclusions in `common/parsers/deepseek.cpp` lazy GBNF grammar so tool calls always close cleanly with `</｜DSML｜ parameter>`, preserves interleaved `reasoning_content` across OpenAI & Anthropic gateway turns (`99.5%` KV cache reuse), and avoids `DRY` n-gram penalties at `temperature = 0.0` so multi-token file paths and code identifiers remain bit-exact.
