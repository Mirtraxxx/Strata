# Strata — RTX 3090 Qwen4-35B-A3B Fork

> **Full disclosure:** This is a **vibe-coded fork** of [Niko1221/Strata](https://github.com/Niko1221/Strata), synced with upstream `main` at `209be8e61` and tuned to run **Qwen4-35B-A3B** (`UD-IQ4_XS`) fast and reliably on a single **NVIDIA RTX 3090 (24 GB)** on Windows.
>
> **Audit every change:** Compare the fork with upstream `main`:
> ```sh
> git log --oneline origin/main..HEAD
> git diff origin/main..HEAD
> ```

*(Upstream Strata documentation is preserved verbatim in [`README.upstream.md`](README.upstream.md). The older Qwen3.8-Flash-Next fork remains archived on the [`mine`](../../tree/mine) branch.)*

---

## What's Different From Upstream `main`

| Area | What This Fork Adds |
| --- | --- |
| **Qwen4 DFlash2 Drafting** | Adds `q4_lite` (16:2 GQA, hidden 2048) support to the DFlash2 8-token parallel block drafter, ports PR #7927's **causal block attention** (default on `q4_lite`) and **unified `--draft-tap block-input` taps** across prefill and decode (+11–13% faster coding, up to 86% draft acceptance on a 3090), plus a dynamic per-request supplement head (`STRATA_DF2_HEAD=dynamic`, capped at 512 non-base tokens, graph-capturable, with `dflash2_dyn_head_test`) and `terminal/tools/make_qwen4_draft_vocab.py` to build compact draft vocabularies. |
| **DFlash2 + Prompt Lookup Switching** | Compares prompt-lookup continuations independently of DFlash2's first token by default (`STRATA_DF2_LOOKUP_INDEP=1`), sets the CUDA lookup-skip threshold to 6 (`STRATA_DF2_LOOKUP_SKIP=6`), and updates lookup priors with unit test coverage. |
| **Qwen4 Reasoning-Loop Recovery** | Ports PR #8215 so `"reasoning_loop_recovery": "recover"` recognizes Qwen4's short system effort directive (`Reasoning effort is set to high/xhigh.`) and restarts looping thinking passes cleanly at low effort instead of burning the full budget. |
| **RTX 3090 (`sm_86`) Optimizations** | Includes Alexey Fateev's `sm_86` decode, prefill, and MTP optimizations (`dfffa3ab3`) for `Qwen4-35B-A3B` on a single RTX 3090. |
| **Synced Upstream CUDA Features** | Includes upstream `main`'s fused Tensor Core prefill for UD-IQ4_XS, refined Q4_OPT defaults, and CUDA Loop support. |
| **ComfyUI Elastic VRAM Auto-Wake** | Adds opt-in `comfy_gate_url` support in `terminal/serve/server.py` so incoming generation requests wake/grow back the expert cache after ComfyUI finishes rendering. |
| **Live Local Console** | Adds `terminal/serve/local_console.py` and `terminal/serve/console_view.py` — an Inkling-style live terminal dashboard wrapping `server.py` with per-request status rows, VRAM resize logging, and automatic cache heal. |

---

## Quick Build (Windows, RTX 3090 / `sm_86`)

Run from a Visual Studio x64 Developer Command Prompt:

```bat
cmake -S engine -B build-q4lite -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DSTRATA_ENABLE_CUDA=ON ^
  -DSTRATA_NATIVE_EXPERTS=ON ^
  -DSTRATA_BUILD_TESTS=OFF ^
  -DCMAKE_CUDA_ARCHITECTURES=86 ^
  -DSTRATA_GEOMETRY=q4_lite
cmake --build build-q4lite --target strata -j 8

REM Optional CPU vision reader (0 MB VRAM):
cmake -S terminal/tools/vision -B build-vision -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_PORTABLE=OFF
cmake --build build-vision --target strata-vision -j 8
```

---

## Reference Config (24 GB RTX 3090 + 32 GB System RAM)

Default profile tuned to fit comfortably on a **32 GB RAM** Windows PC (~6.6 GiB process working set / ~10.7 GiB total system RAM added, leaving ~20+ GiB free for Windows and apps) with **zero decode slowdown**: Unsloth `Qwen4-35B-A3B-UD-IQ4_XS` (40-layer trunk pack + DirectIO SSD PLE shard), Q8 DFlash2 drafter (`--draft-tap block-input --spec 8 --draft-conf 0.35`, `STRATA_DF2_HEAD=dynamic`), complement-only host expert caching (`--resident-experts --ram-keep-gib 8`), 256K INT8 KV cache (64K hot window in VRAM, rest in RAM), bounded conversation cache (`2 GiB`), automatic thinking-loop recovery, CPU-resident vision (`gpu: false`), and elastic VRAM (`--vram-elastic --vram-reserve-mib 1500`):

```json
{
  "exe": "build-q4lite/strata.exe",
  "tokenizer": "<models-dir>/pack-trunk40/tokenizer",
  "model_name": "qwen4-35b-a3b-ud-iq4_xs",
  "drafting": "dflash2",
  "reasoning_loop_recovery": "recover",
  "vram_elastic": true,
  "user_args": [
    "--draft-model", "<models-dir>/qwen4-dflash2-q8.pack",
    "--draft-tap", "block-input",
    "--spec", "8",
    "--draft-conf", "0.35"
  ],
  "env": {
    "STRATA_DF2_HEAD": "dynamic",
    "STRATA_ARENA_FALLBACK_RESIDENT": "0"
  },
  "args": [
    "--pack", "<models-dir>/pack-trunk40",
    "--native", "<models-dir>/qwen4-35b-a3b-trunk40.gguf",
    "--native-dense-gguf", "<models-dir>/qwen4-35b-a3b-trunk40.gguf",
    "--ple-gguf", "<models-dir>/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
    "--ple-io", "direct",
    "--expert-profile", "<models-dir>/expert-profile-40x256.bin",
    "--expert-cache", "auto",
    "--resident-experts",
    "--ram-keep-gib", "8",
    "--prefill", "8192",
    "--max-context", "262144",
    "--kv", "int8",
    "--kv-resident", "65536",
    "--prompt-cache", "4",
    "--conversation-cache-mib", "2048",
    "--conversation-cache-slots", "2",
    "--draft", "dflash2",
    "--draft-model", "<models-dir>/qwen4-dflash2-q8.pack",
    "--draft-tap", "block-input",
    "--draft-fallback", "none",
    "--mtp-draft-vocab", "<models-dir>/qwen4-draft-vocab-96k.bin",
    "--spec", "8",
    "--draft-conf", "0.35",
    "--vision",
    "--vram-elastic",
    "--vram-reserve-mib", "1500"
  ],
  "vision": {
    "exe": "build-vision/bin/strata-vision.exe",
    "mmproj": "<models-dir>/mmproj-BF16.gguf",
    "model": "<models-dir>/qwen4-35b-a3b-trunk40.gguf",
    "gpu": false,
    "max_tokens": 300,
    "threads": 12
  }
}
```

*(Optional: if you use a ComfyUI VRAM gate on `:8081`, add `"comfy_gate_url": "http://127.0.0.1:8081"` at the top level.)*

### RAM Tuning Knobs (32 GB vs. 64 GB RAM)

Measured on a single RTX 3090 (24 GB) with `UD-IQ4_XS` (`256K` context, `64K` VRAM KV window):

| Profile | Key RAM Flags | Process Working Set | Total System RAM Added | Host Expert Arena | Trade-off |
| --- | --- | ---: | ---: | ---: | --- |
| **32 GB RAM (Default above)** | `--resident-experts --ram-keep-gib 8 --prompt-cache 4 --conversation-cache-mib 2048 --conversation-cache-slots 2` | **~6.6 GiB** | **~10.7 GiB** | ~5.5 GiB *(complement only)* | Best all-around for 32 GB PCs — keeps full GPU speed while cutting RAM by ~70% vs. full arena. |
| **Ultra-low RAM (Dedicated GPU + SSD)** | `--ssd-experts --prefill 1024 --no-prefill-borrow --kv-resident 32768 --prompt-cache 4 --conversation-cache-mib 2048 --conversation-cache-slots 2` *(+ `STRATA_OWNED_PRICE=exact`)* | **~2–6 GiB** | **~3–6 GiB** | **0 GiB** | Lowest RAM footprint and skips the arena boot wait; `--no-prefill-borrow` prevents prompt reads from evicting experts back to SSD (critical on SATA SSDs). Best only when no other heavy GPU app shares VRAM. |
| **64 GB+ RAM (Full Arena)** | Omit `--resident-experts` / `--ram-keep-gib` / `--conversation-cache-mib`, use `--prompt-cache 12` | **~21.8 GiB** | **~22.1 GiB** | ~16.3 GiB *(all experts in RAM)* | Keeps a full RAM copy of all experts for instant elastic-VRAM refills after ComfyUI + up to 8 GiB parked chat cache. |

Other useful RAM/VRAM dials:
- **`--ple-io direct`** *(default above)*: streams the 10.7 GiB n-gram table directly from NVMe with **0 GiB** RAM overhead (`ram` locks all 10.7 GiB in RAM).
- **`--prefill 1024 --no-prefill-borrow`** (with `STRATA_OWNED_PRICE=exact`): keeps a small permanent prefill buffer instead of borrowing VRAM from experts during prompt reads — eliminates multi-second SSD expert reloads on `--ssd-experts` / SATA SSD setups.
- **`--kv k8v4`** vs. **`--kv int8`**: cuts KV memory by ~23% (`816` vs. `1,056` B/token) if you want even tighter RAM/VRAM at 256K+.
- **`--max-context 131072`**: halves pinned KV RAM from ~2.6 GiB (256K) to ~1.3 GiB (128K) on very tight systems.
- **`STRATA_CKPT_ASYNC=1`**: saves conversation checkpoints asynchronously in the background to shave turn-to-turn latency.

Launch with the live console wrapper from `terminal/`:

```bat
python -u serve\local_console.py --engine strata --config <path-to-config.json> --host 0.0.0.0 --port 8080
```
