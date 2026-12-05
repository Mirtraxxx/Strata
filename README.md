# Strata — RTX 3090 Qwen4-35B-A3B Fork

> **Full disclosure:** This is a **vibe-coded fork** of [Niko1221/Strata](https://github.com/Niko1221/Strata) (branched from Qwen4 PR #7774 commit `8dcff736f`), tuned to run **Qwen4-35B-A3B** (`UD-IQ4_XS`) fast and reliably on a single **NVIDIA RTX 3090 (24 GB)** on Windows.
>
> **Audit every change:** Fork commits sit cleanly on top of `8dcff736f`:
> ```sh
> git log --oneline 8dcff736f..HEAD
> git diff 8dcff736f..HEAD
> ```

*(Upstream Strata documentation is preserved verbatim in [`README.upstream.md`](README.upstream.md). The older Qwen3.8-Flash-Next fork remains archived on the [`mine`](../../tree/mine) branch.)*

---

## What's Different From Upstream (`8dcff736f`)

| Area | What This Fork Adds |
| --- | --- |
| **Qwen4 DFlash2 Drafting** | Adds `q4_lite` (16:2 GQA, hidden 2048) support to the DFlash2 8-token parallel block drafter, plus a dynamic per-request supplement head (`STRATA_DF2_HEAD=dynamic`, capped at 512 non-base tokens, graph-capturable, with `dflash2_dyn_head_test`) and `terminal/tools/make_qwen4_draft_vocab.py` to build compact draft vocabularies. |
| **DFlash2 + Prompt Lookup Switching** | Compares prompt-lookup continuations independently of DFlash2's first token by default (`STRATA_DF2_LOOKUP_INDEP=1`), sets the CUDA lookup-skip threshold to 6 (`STRATA_DF2_LOOKUP_SKIP=6`), and updates lookup priors with unit test coverage. |
| **RTX 3090 (`sm_86`) Optimizations** | Includes Alexey Fateev's `sm_86` decode, prefill, and MTP optimizations (`dfffa3ab3`) for `Qwen4-35B-A3B` on a single RTX 3090. |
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

## Reference Config (24 GB RTX 3090)

Daily-driver profile: Unsloth `Qwen4-35B-A3B-UD-IQ4_XS` (40-layer trunk pack + DirectIO PLE shard), Q8 DFlash2 drafter (`--spec 8 --draft-conf 0.35`, `STRATA_DF2_HEAD=dynamic`), 256K INT8 KV cache (64K hot window in VRAM, rest in RAM), CPU-resident vision (`gpu: false`), and elastic VRAM (`--vram-elastic --vram-reserve-mib 1500`):

```json
{
  "exe": "build-q4lite/strata.exe",
  "tokenizer": "<models-dir>/pack-trunk40/tokenizer",
  "model_name": "qwen4-35b-a3b-ud-iq4_xs",
  "drafting": "dflash2",
  "vram_elastic": true,
  "comfy_gate_url": "http://127.0.0.1:8081",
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
    "--prefill", "8192",
    "--max-context", "262144",
    "--kv", "int8",
    "--kv-resident", "65536",
    "--prompt-cache", "12",
    "--draft", "dflash2",
    "--draft-model", "<models-dir>/qwen4-dflash2-q8.pack",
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

Launch with the live console wrapper from `terminal/`:

```bat
python -u serve\local_console.py --engine strata --config <path-to-config.json> --host 0.0.0.0 --port 8080
```
