# Third-party notices

## MLX (Apple Inc.)

Several parts of this repository are adapted from MLX's Metal kernels (rewritten in FORTRAN or Metal, not copied verbatim), or follow techniques taken from them.

**`compiler/fgnax.metal`** (Metal 4 helpers)

- the per-thread element layout of neural-accelerator matrix fragments (`steel/gemm/nax.h`, `BaseNAXFrag::get_coord`),
- the register-resident online softmax used by attention (`steel/attn/kernels/steel_attention_nax.h`),
- the transposed-descriptor weight loading used by 4-bit matrix multiplication (`quantized_nax.h`).

**`qwen3/qwen_kernels.f90`** (FORTRAN ports; several are written by the generators in `qwen3/gen_*.py`)

| Kernel | Adapted from (MLX `mlx/backend/metal/kernels/`) |
|---|---|
| `k_qmv` (4-bit matrix × vector), including the pre-scaling of x by 1/16, 1/256, 1/4096 | `quantized.h`, `qmv_fast` |
| `k_attn1`, `k_attn1h` (attention for one query token) | `sdpa_vector.h` |
| `k_qmm2` (`gen_qmm.py`, 8×8 simdgroup-matrix tiling) | `steel/gemm/` |
| `k_qmm3`, `k_qmm3h` (`gen_qmm3.py`): transposed weight loads, k-loop of 32, half staging of dequantized weights | `quantized_nax.h`, `affine_qmm_t_nax` |
| `k_qmm_gluh` (`gen_glu.py`): same weight-loading scheme as above | `quantized_nax.h` |
| `k_attn_flash` | `steel/attn/` (steel attention) |
| `k_attn_nax`, `k_attn_naxh`, `k_attn_naxqh` (`gen_attn.py`): register softmax, shared loop bound across simdgroups | `steel/attn/kernels/steel_attention_nax.h` |
| fused row kernels (`k_rmsnorm1*`, `k_add_norm*`, `k_qk_prep*`): one threadgroup per row/head with SIMD reductions | MLX normalization kernels (`rms_norm.metal`) |

**`tools/mlx_qmm_ref.metal`** only `#include`s MLX headers and instantiates `affine_qmm_t_nax` for timing comparisons; it contains no MLX source itself.

The 4-bit weight layout (`packed (n_in/8, n_out)`, bf16 scales and biases per group of 64) is MLX's checkpoint format, read as-is.

MLX is distributed under the MIT License:

```
MIT License

Copyright © 2023 Apple Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Models and data

No model weights are included.

- The Qwen3 engine reads MLX-format checkpoints (for example from the `mlx-community` organization on Hugging Face); those are distributed under their own licenses.

## M5 experimental additions

The k_verify and k_shared3/4/5 kernels are derived from k_qmv and retain the MLX notices above. The tokenizer follows the vocabulary, byte-level merges, Unicode split expression and single-turn template of the local Qwen3 checkpoints. The optional local tanh.mlmodelc contains a converted first-layer MLP from mlx-community/Qwen3-0.6B-4bit. The source patch excludes weights. Refer to the [model card](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit) before distributing the converted model.

## Parallel draft experiment

The DFlash architecture and local converted projection are based on [z-lab/Qwen3-8B-DFlash-b16](https://huggingface.co/z-lab/Qwen3-8B-DFlash-b16/tree/9b41424b7109f9c5413454f481b09a82b85333f4), with MIT license noted on the model card. The split head is derived from the user's cached [Qwen3-0.6B-4bit](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit) weights. No model weights are distributed in the source archive.

## Tree decoder
The two additional sibling kernels are specializations of the fgpu Qwen3 attention and rotary kernels described above. The local Core ML projection uses selected rows from mlx-community/Qwen3-0.6B-4bit. It is excluded from the source package. The target implementation uses operators from the installed MLX and mlx-lm libraries.
