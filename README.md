# fgpu — FORTRAN on the Apple GPU

**fgpu** compiles FORTRAN compute kernels to Apple Silicon GPU code (Metal AIR → `.metallib`). You write the kernel in FORTRAN; you do not write Metal, C or Objective-C for it. The translator is itself written in FORTRAN, and FORTRAN host programs drive Metal directly through `objc_msgSend`. Calls to the M5 neural accelerator go through a small hand-written Metal 4 helper library (`compiler/fgnax.metal`, partly following MLX).

As a full-size test, the repository includes a **Qwen3 inference engine whose host program and GPU kernels are FORTRAN**. Tokenization is done in Python, and some kernels are emitted by Python generators. On an Apple M5 it reads a 2,596-token prompt at about the same speed as Apple's MLX, and generates at 99% of MLX's speed (numbers and caveats below).

[繁體中文說明](README.zh-TW.md)

> Status: experimental. Tested on one machine (MacBook Pro, Apple M5, 32 GB, macOS 27.2.1). Source comments are in Traditional Chinese.
>
> Development note: the code and documents were written with extensive help from an AI coding assistant. All numbers were measured on the machine above.

## M5 inference experiments

[Build and run](M5.md) · [ANE and GPU scheduling](parallel/README.md) · [Tree verification](tree/README.md) · [Measurements](tree/results/report.md)

The original single-model benchmark below is the baseline. The new experiments add native Fortran tokenization, a two-model decoder, prompt lookup and an optional MLX verifier. On six short prompts with three runs per prompt, the adaptive tree reached **1.37×** overall throughput versus MLX greedy generation on one M5. All 1,728 output tokens matched. None of the 18 trials reached 2×. The packed projection kernels are experimental and excluded from that result.

From the repository root, with the two Qwen3 checkpoints already in the Hugging Face cache, try the native decoder with these commands.

```zsh
./qwen3/build_m5.sh
./qwen3/run_m5 dual 'Explain why rainbows appear after rain.' 96 2
```

## How it works

```
kernel.f90 ─flang─▶ LLVM IR ─f2air─▶ AIR text ─xcrun metal─▶ .air ─xcrun metallib─▶ .metallib
```

- `compiler/fgpu`: the driver script (zsh). Builds `f2air` on first use. The `f2air` executable and the cached `fgnax` object go to `compiler/build/`; the `.ll`, `.air.ll`, `.air` and `.metallib` files are written next to the kernel source.
- `compiler/f2air.f90`: translator from flang's LLVM IR to Apple's AIR dialect (typed pointers, address spaces, GPU intrinsics, math functions).
- `compiler/fgpu.inc`: FORTRAN interfaces for GPU features. These include:
  - thread, threadgroup and SIMD ids;
  - SIMD reductions and shuffles, and barriers;
  - threadgroup memory (`tg_` arrays);
  - 8×8 simdgroup matrices;
  - the M5 neural accelerator (`fg_nax_*`, 16×32 += 16×16 · 16×32 matrix tiles).
- `compiler/fgnax.metal`: Metal 4 helpers for the neural-accelerator calls. They are linked in only when a kernel uses them.
- `compiler/objc_rt.f90`: minimal Objective-C runtime bindings so FORTRAN host programs can load a `.metallib`, allocate buffers and dispatch kernels.

Kernel rules in short:
- A `bind(C)` subroutine is a kernel.
- Its first argument (`integer(c_int), value`) is the thread index.
- The other arguments are buffers, in order.

Details and the full list of GPU features are in `docs/PERF_NOTES.zh-TW.md`.

## Requirements

- An Apple Silicon Mac running **macOS 27.2 or later**. The AIR target triple is fixed at `macosx27.2.0` in `f2air.f90`.
- Xcode command-line tools with Metal 4 (`xcrun metal`, `xcrun metallib`). Tested with Xcode 27.2 (27B52), `metal` 32023.922.
- `flang` (tested: Homebrew flang 23.1.7) and `gfortran` (tested: Homebrew GCC 16.2.0).
- An **Apple M5** for the neural-accelerator kernels and the Qwen3 engine.
- For the Qwen3 scripts, Python with the packages in `qwen3/requirements.txt`. `mlx` and `mlx_lm` are needed only for the comparison scripts.

## Quick start

```bash
cd compiler/tests
./run_tests.sh          # compiles the test kernels, runs them on the GPU, compares with the CPU
```

What the suite checks:
- saxpy and a mat-vec loop: every element equal to the CPU result;
- 16 floating-point math functions (≤ 4 ulp against a double-precision reference) and 9 rounding/integer operations (exact);
- softmax, GELU, RMSNorm: error thresholds;
- SIMD operations, 8×8 matrices and the neural-accelerator paths (aligned and unaligned): exact.

A mismatch makes the script exit non-zero. Three parts are not pass/fail checks:
- The fast math variants (`FGPU_FAST=1`) print their error without a threshold. tanh near 0 can be off by tens of thousands of ulp.
- `kernels/edge.f90` is only checked to compile.
- The neural-accelerator tests are skipped on chips other than M5.

Qwen3 engine (MLX-format 4-bit models):

```bash
hf download mlx-community/Qwen3-0.6B-4bit           # from huggingface_hub
cd qwen3
./build.sh
python3 chat.py "~/.cache/huggingface/hub/models--mlx-community--Qwen3-0.6B-4bit/snapshots/*" \
                "Explain why the sky is blue in one sentence." 100
```

`qwen3gpu` reads token ids on stdin and prints generated token ids; `chat.py` handles tokenization. `check.py <model> "<question>" [n]` compares logits and greedy tokens against MLX and exits non-zero if the tokens differ.

## Results (Apple M5, 2026-12-14)

Prompt reading, `qwen3/long_prompt.txt` (2,596 tokens after tokenization), tokens/s, mean of 3 runs interleaved with MLX in the same session:

| Model (4-bit) | fgpu | MLX 0.31.2 | ratio |
|---|---|---|---|
| Qwen3-0.6B | 9881 | 9292 | 1.06 |
| Qwen3-1.7B | 4064 | 3988 | 1.02 |
| Qwen3-8B | 872 | 842 | 1.04 |

Generation, prompt "請用三句話解釋為什麼天空是藍色的。" ("explain in three sentences why the sky is blue"), greedy, up to 150 tokens, tokens/s:

| Model | fgpu | MLX | ratio |
|---|---|---|---|
| Qwen3-0.6B | 300 | 303 | 0.99 |
| Qwen3-1.7B | 118 | 119 | 0.99 |
| Qwen3-8B | 28.7 | 28.9 | 0.99 |

To reproduce, run `PY=<python> qwen3/bench.sh <model folder>`. It runs both sides, three rounds, interleaved.

How these were measured, and what they do not show:

- **Each side uses its own timer, and the timers cover different spans.**
  - fgpu's number covers prompt processing up to the last position's logits.
  - MLX's `prompt_tps` (from `mlx_lm.stream_generate`, mlx_lm 0.29.1) runs until the first generated token is available. It therefore also includes sampling that token and starting the next step. We estimate this extra at about 15–20 ms.
  - For 0.6B and 1.7B, the fgpu lead (17 ms and 12 ms) is within that difference, so read those two as "on par". For 8B the lead is about 106 ms (3.4%), outside it, but this is one session: in another session the same day 8B measured 837 against MLX's 834 (100%), and MLX 8B alone ranged from 834 to 872 across sessions (`docs/PERF_NOTES.zh-TW.md`). Read all three models as on par with MLX.
- **One machine, one prompt length, batch size 1.** Thermal state and background load move results by several percent, which is why runs were interleaved.
- **The numerics differ.** MLX runs the model in bfloat16. fgpu keeps the residual stream and accumulations in float32 and stores some intermediates as half.
- **Correctness check against MLX.** `check.py` converts the MLX model to float32 and uses it as the reference. Long prompt: `check.py <model> "$(cat long_prompt.txt)" 30` (2,596 tokens, 30 generated). Short prompt: the generation prompt above with `10` (25 tokens, 10 generated). Run 2026-12-15 with this release's build; full record in `docs/PERF_NOTES.zh-TW.md` (last section):

  | Model | Prompt | Largest logit difference (last prompt position) | Logit range | Greedy tokens matched |
  |---|---|---|---|---|
  | 0.6B | long | 0.056 | −18.4 to 17.3 | 30/30 |
  | 0.6B | short | 0.032 | −19.2 to 22.8 | 10/10 |
  | 1.7B | long | 0.097 | −20.8 to 25.1 | 30/30 |
  | 1.7B | short | 0.054 | −21.0 to 33.8 | 10/10 |

  8B was not compared, because its float32 reference does not fit in 32 GB.
- **How optimizations were accepted.** The later optimizations are documented in `docs/PERF_NOTES.zh-TW.md`, from the gap-attribution section on. Each one was accepted only if:
  - the engine's logits stayed bit-for-bit identical to the previous version, or, for the few that change precision, still matched MLX;
  - a deliberately broken variant showed that the comparison could fail.

  Earlier steps in that log are not all documented to this standard.

## Repository layout

```
compiler/            fgpu, f2air.f90, fgpu.inc, fgnax.metal, objc_rt.f90
compiler/tests/      test kernels (kernels/*.f90), host programs (run_*.f90), run_tests.sh
qwen3/               qwen3gpu.f90 (host), qwen_kernels.f90 (GPU kernels), build.sh, chat.py, check.py, bench.sh
qwen3/gen_*.py       kernel generators; regen.sh reproduces every generated kernel with the parameters in use
tools/qmm_ab.swift   isolated GPU timing of one 4-bit matmul kernel, side by side with MLX's (tools/mlx_qmm_ref.metal)
docs/                development and performance log (Traditional Chinese, chronological)
```

`qwen3/regen.sh` regenerates the generated kernels. With the current parameters it leaves both source files byte-identical. The generators also rewrite the host's tile-size constants. `gen_qmm3.py` refuses to write if `k_qmm3` and `k_qmm3h` would end up with different tile sizes, because they share those constants.

## Limitations

- Kernels use a subset of FORTRAN. Not supported:
  - double precision (Apple GPUs have none);
  - scalar `value` arguments other than the thread index;
  - local arrays inside kernels: the error currently comes from `xcrun metal` and is hard to read; use `tg_` threadgroup arrays;
  - module or global variables, except `tg_` arrays;
  - kernel-to-kernel calls;
  - FORTRAN runtime calls (I/O, `allocate`, array intrinsics).
- Math functions are limited to the list in `docs/PERF_NOTES.zh-TW.md`: EXP, LOG, SQRT, trig and hyperbolic functions, ATAN2, `**`, HYPOT, MOD, rounding, ABS/MAX/MIN/SIGN. ERF, ASINH, ACOSH, ATANH, GAMMA and LOG1P are not supported.
- The neural-accelerator element layout follows MLX (`steel/gemm/nax.h`); Apple does not document it. Re-run `run_tests.sh` on a new GPU generation.
- The engine supports Qwen3 dense models in MLX 4-bit format with:
  - group size 64;
  - a single `model.safetensors` file (sharded checkpoints, such as 14B and larger, are not supported);
  - `head_dim` 128;
  - batch size 1 and greedy decoding.

  It has been tested with 0.6B, 1.7B and 8B.

## Prior work

Other projects compile LLVM IR to AIR for other languages, for example Julia's [Metal.jl](https://github.com/JuliaGPU/Metal.jl). A web search in 2026-12 found no public FORTRAN → Apple GPU compiler.

## License

MIT (see `LICENSE`). Parts adapted from MLX follow MIT-licensed upstream code; see `THIRD_PARTY_NOTICES.md`.
