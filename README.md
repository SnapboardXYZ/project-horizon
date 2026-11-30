<h1 align="center">Project Horizon</h1>

<p align="center">
  <b>Run DeepSeek-V4.1-Flash-1017 (748 B · Native 4-Bit MXFP4 + MXFP8 Engram + D-Spark) on Your Own GPUs</b><br>
  One-command hardware setup · Volta V100 (<code>sm_70</code>) through Blackwell (<code>sm_120</code>) · Browser Chat &amp; Live MoE Telemetry · OpenAI, Responses &amp; Anthropic APIs
</p>

---

**Project Horizon** runs **[DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)** (`748 B` parameters, `32 B` active per token, `40` MoE layers × `384` routed experts + `188.8 GiB` `MXFP8` Engram memory) in **native 4-bit (`UD-Q4_K_XL`, `500.7 GB`)** on consumer and workstation hardware — without compressing weights down to 2-bit or requiring `sm_80+` datacenter GPUs.

On a **`~$2,200` PCIe Gen3 workstation** (`2× Tesla V100 32 GB` + auxiliary `RTX 3060 12 GB` + `64 GB DDR4` + `1× 2 TB QLC NVMe`), Project Horizon sustains **`22.31 tokens/s`** (`28.12 tokens/s` 3s-peak, `51.6 – 69.2 tokens/s` prompt prefill) — **`9.0×` faster** than uncut 4-bit SSD streaming (`2.49 tokens/s`) while passing **`100%` (`20 / 20`)** standalone zero-CoT Python software-engineering unit tests.

---

## Quick Start (One Command)

```bash
git clone https://github.com/SnapboardXYZ/project-horizon.git
cd project-horizon
./setup.sh
```

**What `./setup.sh` (`./horizon.sh`) does automatically on the first run:**
1. **Hardware Auto-Discovery (`0` manual math):** Detects all NVIDIA GPUs (`sm_70+` Volta, Turing, Ampere, Ada, Hopper, Blackwell), VRAM per card, PCIe link topology, host RAM, `RLIMIT_MEMLOCK`, and CPU cores. Automatically assigns a smaller helper card (e.g., `RTX 3060 12 GB`) to the `8.0 GB` `Q8_0` `D-Spark` block-diffusion drafter, computes HCA-aligned `--tensor-split`, sizes V100/RTX `HBM L1` (`768n` blocks) + Zero-Copy Pinned DDR `L2`, and generates a custom `ranked_l2_plan.txt` from bundled empirical router statistics (`data/dsv41_expert_order.json`).
2. **Pinned Engine Build:** Clones `ggml-org/llama.cpp` at pinned commit `8ca5a8008b57aa39f2601546c0d07912045080a5`, applies `patches/llama-cpp-event-horizon-v21.patch`, and compiles `llama-server` + the multi-GPU CUDA slab sorter (`cuda/libmxfp4_slice_dsv41.cu`) for your exact `CMAKE_CUDA_ARCHITECTURES`.
3. **Resumable Model Fetch & 4K Slab Pack:** Uses your existing `UD-Q4_K_XL` GGUF folder (`--gguf-dir`) or downloads resumable shards from HuggingFace after confirmation, sorting all `40 × 384 = 15,360` experts into `4096`-byte `O_DIRECT` aligned `256`-neuron slabs (`696,320` B/slab = `170 × 4,096` B).
4. **Starts the Studio & Multi-Protocol API (`http://127.0.0.1:8080`):** Subsequent `./setup.sh` runs skip setup and launch immediately. Zero external Python `pip` packages are required (100% Python 3.10+ standard library).

---

## Measured 4-Bit Performance (`2× V100 32 GB + RTX 3060 12 GB + 64 GB DDR4 + QLC NVMe`)

Switch gears live at any time from the browser UI, `POST /api/gear`, or `./horizon.sh --gear <sprint|turbo|precision|lossless>` with **zero server restart**:

| Live Gear | Sustained Decode | 3s-Peak | Prompt Prefill | PCIe Zero-Copy DMA | NVMe Stall | `D-Spark` Accept | Recommended Use |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`sprint` (`cm=3`)** | **`22.31 tok/s`** | **`28.12 tok/s`** | **`51.6 – 69.2 tok/s`** | `306 MiB/step` | `11 – 28 ms` | `69.5%` (`4.76`/step) | Fast interactive chat & code snippets |
| **`turbo` (`cm=2`, Default)** | **`9.86 – 14.1 tok/s`** | **`18.55 tok/s`** | `23.1 – 51.6 tok/s` | `762 MiB/step` | `53 ms` | **`79.4%` (`6.31`/step)** | Production SWE coding (`8/8` Task 1 unit tests) |
| **`precision` (`cm=1`)** | **`8.42 – 14.1 tok/s`** | **`16.67 tok/s`** | `29.5 tok/s` | `379 MiB/step` | `47 ms` | **`82.9%` (`10.18`/step)** | Full `2304n` primary specialist fidelity |
| **`lossless` (`cm=0`)** | `2.49 tok/s` | `3.68 tok/s` | `3.04 tok/s` | `3,900 MiB/step` | `1,134 ms` | `78.9%` (`4.89`/step) | Exact uncut `6 × 2304n` reference |

---

## Plug Into Coding Agents & Tools (`:8080`)

Project Horizon exposes **OpenAI Chat Completions**, **OpenAI Responses**, and **Anthropic Messages** on the same port (`http://127.0.0.1:8080`):

- **Claude Code (`Anthropic /v1/messages`):**
  ```bash
  ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_API_KEY=horizon claude --model deepseek-v4.1-flash-1017
  ```
- **OpenAI SDK / Cursor / Continue (`/v1/chat/completions`):**
  ```bash
  curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
    -d '{"model":"deepseek-v4.1-flash-1017","messages":[{"role":"user","content":"Write a Python binary heap."}]}'
  ```
- **OpenAI Responses API (`/v1/responses`):**
  ```bash
  curl http://127.0.0.1:8080/v1/responses -H "Content-Type: application/json" \
    -d '{"model":"deepseek-v4.1-flash-1017","input":"Summarize zero-copy PCIe DMA."}'
  ```

---

## CLI Reference

```bash
./horizon.sh --check                 # Inspect GPUs, RAM, memlock, and preview auto-tuned L1/L2 plan
./horizon.sh --setup                 # Re-run setup (change pack path, GPUs, or context length)
./horizon.sh --daemon                # Start backend + :8080 dashboard/API in the background
./horizon.sh --gear sprint           # Hot-switch live engine gear (sprint | turbo | precision | lossless)
./horizon.sh --bench                 # Run live throughput & D-Spark acceptance benchmark
./horizon.sh --stop                  # Stop gateway and backend cleanly
```

---

## What You Need

- **OS:** Linux (`x86_64`, Ubuntu 22.04/24.04, Debian, Fedora, Arch; WSL2 on Windows).
- **GPU(s):** 1 or more NVIDIA GPUs with compute capability **`sm_70+`** (`>= 24 GB` total VRAM minimum; `48–80+ GB` across `2+` GPUs + optional `12 GB` `D-Spark` helper card recommended for `20+ tok/s`).
- **System RAM:** `32 GB` minimum (`64–128+ GB` recommended for Zero-Copy Pinned `L2` cache).
- **NVMe SSD:** `>= 515 GB` free on an NVMe SSD for the `4096`-aligned 4-bit pack (`500.7 GB` shards + `8.0 GB` `D-Spark`).

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for full details on the `256`-neuron 4K slab geometry, lossless 33-byte `MXFP8` Engram gather, non-overlapping `768n` `L1/L2` hierarchy, and `HBM2-First` router.

## License

MIT (`LICENSE`). Model weights and `DeepSeek-V4.1-Flash-1017` architecture by DeepSeek (`LICENSE.deepseek-v41`).
