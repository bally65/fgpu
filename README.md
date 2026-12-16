<p align="center">
  <img src="docs/figures/hero.svg" alt="fgpu — Fortran on the Apple GPU. Fortran to LLVM IR to AIR to a Metal library." width="100%">
</p>

<p align="center">
  <a href="README.zh-TW.md"><b>繁體中文</b></a> · <a href="#quick-start">Start</a> · <a href="#fgpu-vs-mlx">Results</a> · <a href="#inside-the-ane-and-gpu-pipeline">Design</a> · <a href="docs/guide.md">Guide</a>
</p>

**fgpu compiles Fortran kernels into Metal libraries and runs them on Apple Silicon.** The [LLVM-to-AIR translator](compiler/f2air.f90) is itself written in Fortran. So are the [Qwen3 inference engine](qwen3/qwen3gpu.f90), its [GPU kernels](qwen3/qwen_kernels.f90) and the [native tokenizer](qwen3/tokenizer.f90).

On a MacBook Pro with **Apple M5 and 32 GB of memory**, the native 8B decoder reached **28.7 tok/s** against MLX’s **28.9 tok/s** in the original generation test. A separate adaptive decoder paired a Fortran draft model with an MLX verifier and delivered **1.37×** the throughput of greedy MLX across six prompts.

## fgpu vs MLX

The adaptive decoder spends its three verification slots on a longer guess or a second branch, depending on how close the draft scores are. The 8B model makes the final decision. All **1,728 generated tokens** matched greedy MLX across 18 runs.

<picture>
  <source media="(max-width: 600px)" srcset="docs/figures/throughput-mobile.svg">
  <img src="docs/figures/throughput.svg" alt="Median tokens per second for six prompts. The adaptive tree ran 1.24× to 1.49× as fast as greedy MLX." width="100%">
</picture>

| Qwen3-8B · 4-bit | Greedy MLX | Adaptive tree | Change |
|:---|---:|---:|---:|
| Total time for 1,728 tokens | 71.95 s | **52.72 s** | 19.23 s saved |
| Overall throughput | 24.02 tok/s | **32.78 tok/s** | **1.37×** |

One M5, batch 1, MLX 0.31.2, three interleaved rounds per prompt, 96 output tokens per run. The chart shows medians per prompt. Overall throughput divides total tokens by total time. Timing includes prompt processing and verification, and excludes loading, warm-up and text conversion.

[All six prompts](tree/run_cases.py) · [Per-round results](tree/results/bench.jsonl) · [Method and controls](tree/results/report.md)

<details>
<summary><b>When does native Fortran exceed 2×?</b> Counting, copying and code generation</summary>

The native decoder can run without Python or MLX at inference time. These are separate task-specific tests on Qwen3-8B-4bit, with three rounds and a 96-token limit.

| Task | Native strategy | MLX tok/s | fgpu tok/s | Ratio |
|:---|:---|---:|---:|---:|
| Copy repeated Chinese text | Prompt lookup | 23.49 | 60.99 | **2.60×** |
| Count upward | 0.6B draft, three guesses | 25.35 | 60.06 | **2.37×** |
| Write binary search in Python | 0.6B draft, three guesses | 24.09 | 38.78 | **1.61×** |
| Count upward | Prompt lookup | 25.35 | 21.81 | **0.86×** |

The outputs matched MLX on these rows. In the sky explanation test, native fgpu and MLX produced different answers. No adaptive-tree run in the six-prompt suite reached 2×. [Native results and caveats](results/report.md) · [Original single-model tests](docs/guide.md#results-apple-m5-2026-12-14)

</details>

## Inside the ANE and GPU pipeline

The Apple Neural Engine (ANE) and GPU score different parts of the draft vocabulary at the same time. Fortran picks two candidates and extends both paths. Then MLX runs the 8B model on the GPU to verify the tree in one batch.

<picture>
  <source media="(max-width: 600px)" srcset="docs/figures/architecture-mobile.svg">
  <img src="docs/figures/architecture.svg" alt="Mode 6. A Fortran Qwen3-0.6B draft splits 16,384 vocabulary scores to the ANE and 135,552 to the GPU. Fortran selects two branches, and MLX verifies all five nodes on the GPU." width="100%">
</picture>

**Measured overlap.** In an Instruments trace of 31 trees, **61 of 62 ANE predictions** overlapped the draft GPU. The 8B verification step came afterward. The full five-node tree shown here reached **0.94×** MLX overall. The faster **1.37×** result above used the smaller adaptive tree.

[Fortran draft](tree/draft.inc) · [Branch selection](tree/tree.f90) · [MLX verification](tree/tree_engine.py) · [Hardware trace](tree/results/hardware.json) · [Scheduling experiments](parallel/README.md)

## Quick start

Use an Apple Silicon Mac with macOS 27.2+, Xcode with Metal 4, `flang` and `gfortran`. The Qwen3 engine requires an M5. The compiler supports a [subset of Fortran](docs/guide.md#limitations).

### Compile a GPU kernel

The first argument is the zero-based GPU thread index. Each thread updates one element of `y`.

```fortran
subroutine saxpy(i, x, y, a) bind(C)
  use iso_c_binding
  implicit none
  integer(c_int), value :: i
  real(c_float) :: x(0:*), y(0:*)
  real(c_float) :: a
  y(i) = a * x(i) + y(i)
end subroutine
```

```zsh
./compiler/fgpu compiler/tests/kernels/saxpy.f90
```

The compiler writes `saxpy.metallib` next to the [source file](compiler/tests/kernels/saxpy.f90). See the [compiler guide](docs/guide.md) for the CPU comparison suite, supported intrinsics and numerical limits.

<details>
<summary>If xcrun cannot find an already mounted Metal toolchain</summary>

Check that the Metal Toolchain component is installed in Xcode. This zsh fallback runs only when exactly one mounted toolchain is present. It changes the current shell environment only.

```zsh
bins=(/var/run/com.apple.security.cryptexd/mnt/*Metal*/Metal.xctoolchain/usr/bin(N))
if (( ${#bins} == 1 )); then
  export METAL_BIN=$bins[1]
  export SDKROOT=$(xcrun --sdk macosx --show-sdk-path)
  export MACOSX_DEPLOYMENT_TARGET=27.2
  ./compiler/fgpu compiler/tests/kernels/saxpy.f90
fi
```

</details>

### Run Qwen3 on M5

With the [8B](https://huggingface.co/mlx-community/Qwen3-8B-4bit) and [0.6B](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit) checkpoints in the Hugging Face cache, run from the repository root.

```zsh
./qwen3/build_m5.sh
./qwen3/run_m5 dual 'Explain why rainbows appear after rain.' 96 2
```

This runs the native decoder. To reproduce the **1.37×** experiment, follow the [tree setup](tree/README.md) and run `./tree/run --benchmark --modes 4 3 --rounds 3 -n 96`. That path needs Python, MLX and a locally converted Core ML model.

[M5 build options](M5.md) · [Performance notes](docs/PERF_NOTES.zh-TW.md) · [MIT license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)

Experimental research project. Code and documentation were developed with AI assistance. Results are from one machine.
