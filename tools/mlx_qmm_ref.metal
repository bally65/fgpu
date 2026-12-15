// mlx_qmm_ref.metal — 把 MLX 的 4-bit 矩陣乘核心（affine_qmm_t_nax，模板參數同 mlx 0.31.2 實際派工的 bk64 版）單獨編成 metallib，給 qmm_ab 對照
// 只 #include MLX 的標頭並實體化模板，本身不含 MLX 原始碼（MLX：MIT 授權，見 THIRD_PARTY_NOTICES.md）
// 編譯：xcrun metal -std=metal4.0 -O2 -I <python>/site-packages/mlx/include tools/mlx_qmm_ref.metal -o build/mlx_qmm_ref.metallib
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/quantized_utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/nax.h"
#include "mlx/backend/metal/kernels/quantized_nax.h"
template [[host_name("mlx_h64")]] [[kernel]] decltype(affine_qmm_t_nax<half, 64, 4, true, false, 64, 64, 64, 2, 2>) affine_qmm_t_nax<half, 64, 4, true, false, 64, 64, 64, 2, 2>;
template [[host_name("mlx_b64")]] [[kernel]] decltype(affine_qmm_t_nax<bfloat16_t, 64, 4, true, false, 64, 64, 64, 2, 2>) affine_qmm_t_nax<bfloat16_t, 64, 4, true, false, 64, 64, 64, 2, 2>;
