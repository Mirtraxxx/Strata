# Strata — RTX 3090 Qwen4-35B-A3B Fork

> **Full disclosure:** This is a **vibe-coded fork** of [Niko1221/Strata](https://github.com/Niko1221/Strata), synced with upstream `main` at `209be8e61` and tuned to run **Qwen4-35B-A3B** (`GSQ-RCO IQ3_S` and `UD-IQ4_XS`) fast and reliably on a single **NVIDIA RTX 3090 (24 GB)** on Windows.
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
| **Native GSQ-RCO IQ2/IQ3 Kernels (`sm_86`)** | Adds fused Tensor Core `IQ2_S` / `IQ3_XXS` / `IQ3_S` down prefill and 64-dot paired LDS decode with zero register spills, enabling `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (`IQ3_S`) with all 10,240 experts resident in 24 GB VRAM and ~5 GB free. |
| **RTX 3090 (`sm_86`) Solo Optimizations** | Ports Alexey Fateev's (`alesha-pro/Strata`) solo 1×3090 upgrades onto `q4_lite`: 9th-route Q8_0 shared expert (`SH9`) folded into MoE, BV=8 1-warp GDN recurrence, control-vector pending-residual guard, 80+ SM `sm_86` interleaved MMVQ + hoisted Q8_0, `w2_3090` GR kernels (`STRATA_W2_3090=29`), 2.2× faster `prompt_attn_i8v3` `G<=8` IMMA, zero-borrow owned prefill, **SuffixDrafter v5** + lazy JSON/diff BPE shadow codec, DFlash2 `sm_86` Q4/Q8 GEMM tuning + skip-empty chunks, and wide (`>8`-row) lookup commit support (`--lookup-max-t 16`) with DFlash2. |
| **Split Thinking / Output Temperature** | Adds opt-in host-side temperature switching (`--think-temperature` / `sampling.thinking_temperature` in config, API requests, and Settings UI) that samples inside `<think>...</think>` at a higher temperature (e.g. `0.9`) to prevent reasoning stalls/loops, trims the speculative window cleanly at `</think>`, and switches immediately to the output temperature (e.g. `0.6`) with zero CUDA graph overhead. Greedy (`temperature: 0`) requests stay untouched. |
| **Qwen4 DFlash2 Drafting** | Adds `q4_lite` (16:2 GQA, hidden 2048) support to the DFlash2 8-token parallel block drafter, ports PR #7927's **causal block attention** (default on `q4_lite`) and **unified `--draft-tap block-input` taps** across prefill and decode, supports both Q8 packs (with `STRATA_DF2_HEAD=dynamic`, capped at 512 non-base tokens, graph-capturable) and compact 212 MB `q4_0-selector` packs (`dflash2-q4_0-sel4.pack`), plus `terminal/tools/make_qwen4_draft_vocab.py`. |
| **DFlash2 + Prompt Lookup Switching** | Compares prompt-lookup continuations independently of DFlash2's first token by default (`STRATA_DF2_LOOKUP_INDEP=1`), sets the CUDA lookup-skip threshold to 6 (`STRATA_DF2_LOOKUP_SKIP=6`), and updates lookup priors with unit test coverage. |
| **Qwen4 Reasoning-Loop Recovery** | Ports PR #8215 so `"reasoning_loop_recovery": "recover"` recognizes Qwen4's short system effort directive (`Reasoning effort is set to high/xhigh.`) and restarts looping thinking passes cleanly at low effort instead of burning the full budget. |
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
  -DSTRATA_GEOMETRY=q4_lite ^
  -DSTRATA_WINDOW_MAX_T=16
cmake --build build-q4lite --target strata -j 8

REM Optional CPU vision reader (0 MB VRAM):
cmake -S terminal/tools/vision -B build-vision -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_PORTABLE=OFF
cmake --build build-vision --target strata-vision -j 8
```

---

## Measured RTX 3090 Speed (`GSQ-RCO IQ3_S`)

### Synthetic Benchmarks (Single-Prompt)

Single RTX 3090 (24 GB) on Windows, all 10,240 experts resident in VRAM (~4.5–5 GB VRAM free with 128K hot KV, or ~3.5 GB free with all 256K KV in VRAM), 212 MB `dflash2-q4_0-sel4.pack` + `--lookup-max-t 16`, `STRATA_W2_3090=29`, `STRATA_GDN_SPLIT=16`:

| Workload | Speed |
| --- | ---: |
| **Fresh Coding** | **~295 tok/s** |
| **Code Edits (SuffixDrafter v5 + wide bursts)** | **~378–429 tok/s** |
| **40K Prompt Reading / Generation** | **4,410 tok/s** (9.1 s) / **216 tok/s** |
| **80K Prompt Reading / Generation** | **4,715 tok/s** (17.0 s) / **210 tok/s** |
| **Cold Server Startup** | **~15–16 s** |

*(Your Q8 DFlash2 pack `qwen4-dflash2-q8.pack` with `STRATA_DF2_HEAD=dynamic` performs within ~1–3% across all workloads and uses ~235 MiB more VRAM.)*

### Real-World Multi-Turn Agentic Runs (Oh My Pi + 7DTD Mod Porting)

Measured on real multi-file coding/porting sessions (including XML audits, C# porting, and live game verification):

| Run | Setup | Wall Time | Effective Output Speed | Context & Resets | Highlights |
| --- | --- | ---: | ---: | --- | --- |
| **4-part port + C# mod (`186` turns)** | `IQ3_S` + 4-bit PLE, `98K` OMP cap | `36m 25s` (`28m` GPU) | **175.8 tok/s** live GPU (`147.1` incl. prefill) | `90.2%` cache reuse, `7` resets at `~74K` | `254.5K` tokens generated, `203–234 tok/s` edit bursts, `0` crashes, `0` build errors |
| **4-part XML bugfix (`41` turns)** | `IQ3_S` + **`Q8_0` PLE**, **`256K` OMP**, **`128K` hot VRAM**, `high → high` | **`12m 54s`** (`8.2m` AI) | **165.7 tok/s** *(incl. prefill)* | Reached **`196.7K`** cleanly, **`1` reset** | `81.4K` tokens generated, `0` edit errors, `0` thinking stutters, passed server + client tests first try |

---

## Reference Config (24 GB RTX 3090 + 32–64 GB System RAM)

Ready-to-use copy saved at [`configs/qwen4-3090/strata-qwen4-3090.json`](configs/qwen4-3090/strata-qwen4-3090.json).

Default profile for `GSQ-RCO IQ3_S` (40-layer trunk pack + ISTA-DASLab **`Q8_0` DirectIO SSD PLE shard** `20.26 GiB`, 0 VRAM / 0 RAM overhead, all 10,240 experts in VRAM), 212 MB `dflash2-q4_0-sel4.pack` (`--draft-tap block-input --spec 8 --draft-conf 0.35 --lookup-max-t 16`), **256K** INT8 KV cache (**128K** hot window in VRAM, leaving ~4.5–5 GB VRAM free; omit `--kv-resident` to keep all 256K in VRAM with ~3.5 GB free), split thinking/output temperature (`0.9` thinking → `0.6` answer) + gentle `frequency_penalty: 0.15` over the last `64` tokens to stop deep-context `"hmm"` stuttering, automatic thinking-loop recovery, CPU-resident vision (`gpu: false`), and elastic VRAM (`--vram-elastic --vram-reserve-mib 1500`). For **32 GB RAM** PCs, add `--resident-experts --ram-keep-gib 8 --prompt-cache 4 --conversation-cache-mib 2048 --conversation-cache-slots 2`; on **64 GB RAM**, you can omit those to keep a full RAM copy for instant elastic-VRAM refills:

```json
{
  "exe": "build-q4lite/strata.exe",
  "tokenizer": "<models-dir>/gsq-rco-iq3_s/pack-trunk40/tokenizer",
  "model_name": "qwen4-35b-a3b-gsq-rco-iq3_s",
  "drafting": "dflash2",
  "reasoning_loop_recovery": "recover",
  "vram_elastic": true,
  "sampling": {
    "temperature": 0.6,
    "thinking_temperature": 0.9,
    "frequency_penalty": 0.15,
    "penalty_last_n": 64
  },
  "user_args": [
    "--draft-model", "<models-dir>/dflash2-q4_0-sel4.pack",
    "--draft-tap", "block-input",
    "--spec", "8",
    "--draft-conf", "0.35"
  ],
  "env": {
    "STRATA_DF2_HEAD": "dynamic",
    "STRATA_ARENA_FALLBACK_RESIDENT": "0",
    "STRATA_W2_3090": "29",
    "STRATA_GDN_SPLIT": "16"
  },
  "args": [
    "--pack", "<models-dir>/gsq-rco-iq3_s/pack-trunk40",
    "--native", "<models-dir>/gsq-rco-iq3_s/qwen4-35b-a3b-gsq-rco-iq3_s-trunk40.gguf",
    "--native-dense-gguf", "<models-dir>/gsq-rco-iq3_s/qwen4-35b-a3b-gsq-rco-iq3_s-trunk40.gguf",
    "--ple-gguf", "<models-dir>/Qwen4-35B-A3B-ngram-Q8_0.gguf",
    "--ple-io", "direct",
    "--expert-profile", "<models-dir>/expert-profile-40x256.bin",
    "--expert-cache", "auto",
    "--resident-experts",
    "--ram-keep-gib", "8",
    "--prefill", "8192",
    "--max-context", "262144",
    "--kv", "int8",
    "--kv-resident", "131072",
    "--prompt-cache", "4",
    "--conversation-cache-mib", "2048",
    "--conversation-cache-slots", "2",
    "--draft", "dflash2",
    "--draft-model", "<models-dir>/dflash2-q4_0-sel4.pack",
    "--draft-tap", "block-input",
    "--draft-fallback", "none",
    "--mtp-draft-vocab", "<models-dir>/qwen4-draft-vocab-96k.bin",
    "--spec", "8",
    "--draft-conf", "0.35",
    "--lookup-max-t", "16",
    "--vision",
    "--vram-elastic",
    "--vram-reserve-mib", "1500"
  ],
  "vision": {
    "exe": "build-vision/bin/strata-vision.exe",
    "mmproj": "<models-dir>/mmproj-BF16.gguf",
    "model": "<models-dir>/gsq-rco-iq3_s/qwen4-35b-a3b-gsq-rco-iq3_s-trunk40.gguf",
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
- **`--ple-io direct`** *(default above)*: streams the 20.3 GiB `Q8_0` (or 10.7 GiB 4-bit) n-gram table directly from NVMe with **0 GiB** RAM overhead (`ram` locks the table in RAM).
- **`--prefill 1024 --no-prefill-borrow`** (with `STRATA_OWNED_PRICE=exact`): keeps a small permanent prefill buffer instead of borrowing VRAM from experts during prompt reads — eliminates multi-second SSD expert reloads on `--ssd-experts` / SATA SSD setups.
- **`--kv k8v4`** vs. **`--kv int8`**: cuts KV memory by ~23% (`816` vs. `1,056` B/token) if you want even tighter RAM/VRAM at 256K+.
- **`--max-context 131072`**: halves pinned KV RAM from ~2.6 GiB (256K) to ~1.3 GiB (128K) on very tight systems.
- **`STRATA_CKPT_ASYNC=1`**: saves conversation checkpoints asynchronously in the background to shave turn-to-turn latency.

---

## Oh My Pi (OMP) Companion Config & Loop Guard

Companion OMP files are saved under [`configs/qwen4-3090/omp/`](configs/qwen4-3090/omp/):

- **[`models.yml`](configs/qwen4-3090/omp/models.yml)** (`~/.pi/agent/models.yml`):
  - Sets `contextWindow: 262144` and `maxTokens: 32768` so OMP compacts cleanly around `~196K` (75% threshold) instead of resetting every `~74K`.
  - Maps `high → high` (preventing runaway `xhigh` reasoning spirals) and `medium → low` (since Qwen4's chat template only accepts `off`, `low`, `high`, `xhigh`).
- **[`cycle-loop-guard.js`](configs/qwen4-3090/omp/cycle-loop-guard.js)** (`~/.pi/agent/extensions/cycle-loop-guard.js`):
  - Catches multi-step tool call cycles (1–4 step repeating patterns), verbatim thinking loops, repeated lines, and short deep-context filler stutters (e.g., `"hmm — hmm — hmm..."`).

---

Launch Strata with the live console wrapper from `terminal/`:

```bat
python -u serve\local_console.py --engine strata --config <path-to-config.json> --host 0.0.0.0 --port 8080
```
