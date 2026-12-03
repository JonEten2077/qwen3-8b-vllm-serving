# Qwen3-8B Inference Server on 2× NVIDIA T4

[![Kaggle Notebook](https://shields.io)](https://kaggle.com)
[![License](https://shields.io)](https://opensource.org)

High-throughput, SLA-compliant inference server for **Qwen3-8B** running on dual NVIDIA T4 GPUs (PCIe) without NVLink.

---

## 1. Architecture, Weights & Licensing

* **Model & Weights:** [`Qwen/Qwen3-8B`](https://huggingface.co) (official FP16 weights via Kaggle Model `manojkumarcs28/qwen3-8b` / Hugging Face, **Apache-2.0**). Weights are served unmodified to preserve **75.3%** accuracy on MMLU-Pro STEM (target threshold: `≥ 72.3%`).
* **Inference Engine:** **vLLM 0.32.0** (**Apache-2.0**, installed from offline wheels via Kaggle dataset `leehien12/zaic-off-dm-vllm032`), configured with:
  * `--pipeline-parallel-size 2`
  * `--dtype half`
  * `--enable-prefix-caching`
  * `--enable-chunked-prefill`
  * `--max-num-batched-tokens 4096`
  * `--default-chat-template-kwargs '{"enable_thinking": false}'`
* **HTTP Router & Queue Control:** Lightweight asynchronous **aiohttp** reverse proxy (**Apache-2.0**, `port 8000 → port 8001`). Supports Server-Sent Events (`text/event-stream`) streaming and enforces concurrency limits (`MAX_IN_FLIGHT = 12`), returning `HTTP 429` with `Retry-After: 1` during traffic spikes to protect TPOT within SLA.

---

## 2. Quick Start

Launch the entire stack with a single command:

```bash
bash serve.sh
```

`serve.sh` automatically discovers the Qwen3-8B weights and offline vLLM packages in `/kaggle/input`, starts the vLLM backend (`:8001`) and aiohttp router (`:8000`), and exits once `http://localhost:8000/health` passes readiness checks.

---

## 3. Hypotheses & Experimental Log

| # | Hypothesis | Expected Outcome | Results & Metrics | Takeaways / Failure Analysis |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **Pipeline Parallelism** (`--pipeline-parallel-size 2`) over Tensor Parallelism on 2×T4 (PCIe) | Eliminating cross-layer synchronization over slow PCIe (no NVLink) increases batch throughput. | **Success:** Cold start in ~110–156s, >90% utilization on both T4s, S3 TPOT = `62 ms` (threshold `100 ms`), 9/10 requests good. | On 2×T4 without NVLink, layer-wise splitting (`PP=2`) runs reliably with zero `all-reduce` overhead. |
| **2** | **Disable Thinking Mode** (`enable_thinking: false`) + `ignore_eos=true` | Prevents spending `max_tokens` budget on `<think>` blocks; generates exact `max_tokens` output. | **Success:** 100% length compliance (`completion_tokens == max_tokens`), accuracy maintained at `75.3%` vs. `75.3%` baseline. | With thinking enabled by default, Qwen3 burns tokens on internal chain-of-thought and truncates final answers. |
| **3** | **Automatic Prefix Caching** (`--enable-prefix-caching`) + **Chunked Prefill** (`--enable-chunked-prefill`) | Speeds up shared prefixes in multi-turn S1 chats and prevents long S2 prompts from stalling decode. | **Partial Success:** On smoke test (`scale-time 0.25`), E2E dropped from `33.54s → 20.52s` (S1) and `39.44s → 27.68s` (S4). | At large batch sizes (`MAX_IN_FLIGHT = 36`), T4 memory bandwidth (`320 GB/s`) bottlenecks decode (`TPOT = 204 ms` in S1), and 64 long S2 prompts overflow FP16 KV cache (14 errors). |
| **4** | **PTQ W4A16 (INT4) / W8A16 (INT8)** via `compressed-tensors` for 2 independent replicas | Compressing weights to 5.6–8.8 GB fits one full replica per T4 with zero PCIe traffic. | **Failed on Turing (SM 7.5):** Streaming quantization succeeded (`5.67 GB` INT4 / `8.81 GB` INT8 at `<4 GB` peak RAM), but vLLM 0.32.0 rejects it on T4 (`ValidationError` / `NotImplementedError`: Marlin kernels require Ampere `SM 8.0+`). | Reverted to native FP16 (`PP=2`) on SM 7.5, preserving 100% weight precision. |
| **5** | **N-gram Speculative Decoding** (`--speculative-config '{"method":"ngram"}'`) on top of `PP=2` | Accelerates S1/S2/S3 generation via context n-gram matching without a draft model. | **Failed:** vLLM crashes with `EngineDeadError` when combining n-gram speculative decoding with `pipeline-parallel-size 2` on T4. | Removed from production config to guarantee zero server crashes. |
| **6** | **Active Batch Cap** (`MAX_IN_FLIGHT = 12`, `--max-num-seqs 16`) + `HTTP 429 Retry-After: 1` & `--max-model-len 6144` | Keeps TPOT `< 150 ms` in S1/S4 and eliminates KV-cache eviction/OOMs in S2 (0 errors). | **Deployed in final `serve.sh`:** Enforces `TPOT ≤ 200/250 ms` SLA and prevents S2 KV-cache timeouts. | Verified against `/v1/chat/completions` validation suite. |

---

## 4. Benchmark Results (`loadgen.py` @ `MAX_IN_FLIGHT = 36`)

Full load test results prior to tightening `MAX_IN_FLIGHT` to `12`:

| Scenario | Total Requests | Good Requests | `good/min` (Ours / Baseline) | TTFT `p50 / p95` (s) | TPOT `p50 / p95` (ms) | E2E `p50` (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **S1 (Chat)** | 162 | 23 | `5.75` / `54.50` | `0.89` / `10.03` | `204` / `220` | `49.4` |
| **S2 (Batch)** | 64 | 22 | `2.20` / `3.30` | `127.39` / `265.77` | `1661` / `2106` | `227.0` |
| **S3 (Sequential)** | 10 | 9 | `1.80` / `2.20` | `0.42` / `0.44` | `62` / `62` | `32.3` |
| **S4 (Burst)** | 105 | 50 | `25.00` / `55.00` | `0.56` / `1.08` | `186` / `210` | `46.3` |
