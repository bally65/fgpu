// fgnax.metal — fgpu 的神經加速器（M5 GPU，Metal 4 tensor ops）輔助函式庫
// f2air 把 FORTRAN 的 fg_nax_* 翻成呼叫這些函式；fgpu 把本檔另外編譯，再和核心連結成同一個 metallib。
// 一次乘法：C(16×32) += A(16×16) × B(16×32)，A、B 轉成 half，C 用 float 累加。
// 每條執行緒持有的元素：A 8 個、B 16 個、C 16 個；排列照 MLX steel/gemm/nax.h 的 BaseNAXFrag（16×16 塊，每條 8 個）：
//   qid = lane>>2；列 fm = (qid&4)|((lane>>1)&3)；行 fn = ((qid&2)|(lane&1))*4
//   第 i 個元素（i=0..7）= 第 fm + (i>>2)*8 列、第 fn + (i&3) 行；B、C 的第 8..15 個元素是右半塊（行 +16）
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
typedef vec<half, 8> h8;
typedef vec<half, 16> h16;
typedef vec<float, 16> f16v;

static inline short2 fg_nax_coord() {   // (列, 行)
  const ushort lane = __metal_get_thread_index_in_simdgroup(ushort());
  const short qid = lane >> 2;
  return short2(short((qid & 4) | ((lane >> 1) & 3)), short(((qid & 2) | (lane & 1)) * 4));
}

// 對齊檢查：指標是 4×元素大小的倍數、跨距 s 是 4 的倍數 → 整條 SIMD 群組都能用 4 個一組的向量讀寫（實測 x 讀取快約 0.2 ms／次 qmm）。
// 不對齊就走原本逐個讀的路；整個群組走同一條路，分支幾乎不花時間。
// 每個輔助函式都標 always_inline：本檔和核心分開編譯、只用 metallib 打包，GPU 驅動建立管線時看到這個標記才會把它內聯進核心。
// 沒標時是真的函式呼叫，群組同步等排程最佳化會失效（注意力核心 1.83 → 1.47 ms；qmm 等其他核心不變）
#define FG_FN extern "C" __attribute__((always_inline))
#define FG_AL(p, m) ((((ulong)(p)) & (m)) == 0)
#define LOADS(AS, SUF) \
FG_FN h8 fg_nax_load_a_##SUF(AS const float* p, int s) {          /* A(m,k) = p[m*s + k] */ \
  short2 c = fg_nax_coord(); h8 r; \
  if (FG_AL(p, 15) && (s & 3) == 0) {                                  /* 對齊：一次讀 4 個（快很多） */ \
    AS const float* q = p + c.x*s + c.y; \
    half4 u = half4(*(AS const float4*)q), v = half4(*(AS const float4*)(q + 8*s)); \
    return h8(u[0], u[1], u[2], u[3], v[0], v[1], v[2], v[3]); } \
  for (short i = 0; i < 8; i++) r[i] = half(p[(c.x + (i >> 2)*8)*s + c.y + (i & 3)]); return r; } \
FG_FN h8 fg_nax_load_a_h_##SUF(AS const half* p, int s) {        /* A(m,k) = p[m*s + k]，p 已經是 half */ \
  short2 c = fg_nax_coord(); h8 r; \
  if (FG_AL(p, 7) && (s & 3) == 0) { \
    AS const half* q = p + c.x*s + c.y; \
    half4 u = *(AS const half4*)q, v = *(AS const half4*)(q + 8*s); \
    return h8(u[0], u[1], u[2], u[3], v[0], v[1], v[2], v[3]); } \
  for (short i = 0; i < 8; i++) r[i] = p[(c.x + (i >> 2)*8)*s + c.y + (i & 3)]; return r; } \
FG_FN h8 fg_nax_load_a_t_##SUF(AS const float* p, int s) {        /* A(m,k) = p[k*s + m] */ \
  short2 c = fg_nax_coord(); h8 r; \
  for (short i = 0; i < 8; i++) r[i] = half(p[(c.y + (i & 3))*s + c.x + (i >> 2)*8]); return r; } \
FG_FN h16 fg_nax_load_b_##SUF(AS const float* p, int s) {         /* B(k,n) = p[k*s + n] */ \
  short2 c = fg_nax_coord(); h16 r; \
  if (FG_AL(p, 15) && (s & 3) == 0) { \
    AS const float* q = p + c.x*s + c.y; \
    for (short j = 0; j < 2; j++) for (short h = 0; h < 2; h++) { \
      half4 u = half4(*(AS const float4*)(q + h*8*s + 16*j)); \
      for (short e = 0; e < 4; e++) r[j*8 + h*4 + e] = u[e]; } \
    return r; } \
  for (short j = 0; j < 2; j++) for (short i = 0; i < 8; i++) r[j*8 + i] = half(p[(c.x + (i >> 2)*8)*s + c.y + (i & 3) + 16*j]); return r; } \
FG_FN h16 fg_nax_load_b_h_##SUF(AS const half* p, int s) {         /* 同 load_b，p 是 half */ \
  short2 c = fg_nax_coord(); h16 r; \
  if (FG_AL(p, 7) && (s & 3) == 0) { \
    AS const half* q = p + c.x*s + c.y; \
    for (short j = 0; j < 2; j++) for (short h = 0; h < 2; h++) { \
      half4 u = *(AS const half4*)(q + h*8*s + 16*j); \
      for (short e = 0; e < 4; e++) r[j*8 + h*4 + e] = u[e]; } \
    return r; } \
  for (short j = 0; j < 2; j++) for (short i = 0; i < 8; i++) r[j*8 + i] = p[(c.x + (i >> 2)*8)*s + c.y + (i & 3) + 16*j]; return r; } \
FG_FN h16 fg_nax_load_bt_h_##SUF(AS const half* p, int s) {        /* 同 load_bt，p 是 half */ \
  short2 c = fg_nax_coord(); h16 r; \
  if (FG_AL(p, 7) && (s & 3) == 0) { \
    AS const half* q = p + c.x*s + c.y; \
    for (short j = 0; j < 2; j++) for (short h = 0; h < 2; h++) { \
      half4 u = *(AS const half4*)(q + (h*8 + 16*j)*s); \
      for (short e = 0; e < 4; e++) r[j*8 + h*4 + e] = u[e]; } \
    return r; } \
  for (short j = 0; j < 2; j++) for (short i = 0; i < 8; i++) r[j*8 + i] = p[(c.x + (i >> 2)*8 + 16*j)*s + c.y + (i & 3)]; return r; } \
/* _al 版：呼叫端保證「起點是 4 個元素的倍數、步距是 4 的倍數」，不做執行時檢查（qmm 實測快 6%：檢查和慢路徑會拖累排程）。 */ \
/* 不對齊時結果未定義，所以只給維度一定是 64 倍數的核心用（主程式會檢查）。 */ \
FG_FN h8 fg_nax_load_a_al_##SUF(AS const float* p, int s) { \
  short2 c = fg_nax_coord(); AS const float* q = p + c.x*s + c.y; \
  half4 u = half4(*(AS const float4*)q), v = half4(*(AS const float4*)(q + 8*s)); \
  return h8(u[0], u[1], u[2], u[3], v[0], v[1], v[2], v[3]); } \
FG_FN h8 fg_nax_load_a_h_al_##SUF(AS const half* p, int s) { \
  short2 c = fg_nax_coord(); AS const half* q = p + c.x*s + c.y; \
  half4 u = *(AS const half4*)q, v = *(AS const half4*)(q + 8*s); \
  return h8(u[0], u[1], u[2], u[3], v[0], v[1], v[2], v[3]); } \
FG_FN h16 fg_nax_load_bt_al_##SUF(AS const float* p, int s) { \
  short2 c = fg_nax_coord(); h16 r; AS const float* q = p + c.x*s + c.y; \
  for (short j = 0; j < 2; j++) for (short h = 0; h < 2; h++) { \
    half4 u = half4(*(AS const float4*)(q + (h*8 + 16*j)*s)); \
    for (short e = 0; e < 4; e++) r[j*8 + h*4 + e] = u[e]; } \
  return r; } \
FG_FN h16 fg_nax_load_bt_h_al_##SUF(AS const half* p, int s) {     /* 同 load_bt_h，不檢查對齊 */ \
  short2 c = fg_nax_coord(); h16 r; AS const half* q = p + c.x*s + c.y; \
  for (short j = 0; j < 2; j++) for (short h = 0; h < 2; h++) { \
    half4 u = *(AS const half4*)(q + (h*8 + 16*j)*s); \
    for (short e = 0; e < 4; e++) r[j*8 + h*4 + e] = u[e]; } \
  return r; } \
FG_FN h16 fg_nax_load_b_t_##SUF(AS const float* p, int s) {       /* B(k,n) = p[n*s + k] */ \
  short2 c = fg_nax_coord(); h16 r; \
  for (short j = 0; j < 2; j++) for (short i = 0; i < 8; i++) r[j*8 + i] = half(p[(c.y + (i & 3) + 16*j)*s + c.x + (i >> 2)*8]); return r; } \
FG_FN h16 fg_nax_load_bt_##SUF(AS const float* p, int s) {      /* B(k,n) = p[n*s + k]，給 mma_bt 用的排列（列 = n、行 = k） */ \
  short2 c = fg_nax_coord(); h16 r; \
  if (FG_AL(p, 15) && (s & 3) == 0) { \
    AS const float* q = p + c.x*s + c.y; \
    for (short j = 0; j < 2; j++) for (short h = 0; h < 2; h++) { \
      half4 u = half4(*(AS const float4*)(q + (h*8 + 16*j)*s)); \
      for (short e = 0; e < 4; e++) r[j*8 + h*4 + e] = u[e]; } \
    return r; } \
  for (short j = 0; j < 2; j++) for (short i = 0; i < 8; i++) r[j*8 + i] = half(p[(c.x + (i >> 2)*8 + 16*j)*s + c.y + (i & 3)]); return r; } \
FG_FN void fg_nax_store_##SUF(f16v v, AS float* p, int s) {       /* C(m,n) → p[m*s + n] */ \
  short2 c = fg_nax_coord(); \
  if (FG_AL(p, 15) && (s & 3) == 0) { \
    AS float* q = p + c.x*s + c.y; \
    for (short j = 0; j < 2; j++) for (short h = 0; h < 2; h++) \
      *(AS float4*)(q + h*8*s + 16*j) = float4(v[j*8 + h*4], v[j*8 + h*4 + 1], v[j*8 + h*4 + 2], v[j*8 + h*4 + 3]); \
    return; } \
  for (short j = 0; j < 2; j++) for (short i = 0; i < 8; i++) p[(c.x + (i >> 2)*8)*s + c.y + (i & 3) + 16*j] = v[j*8 + i]; } \
FG_FN void fg_nax_store_h_##SUF(f16v v, AS half* p, int s) {     /* C(m,n) → p[m*s + n]，存成 half */ \
  short2 c = fg_nax_coord(); \
  if (FG_AL(p, 7) && (s & 3) == 0) { \
    AS half* q = p + c.x*s + c.y; \
    for (short j = 0; j < 2; j++) for (short h = 0; h < 2; h++) \
      *(AS half4*)(q + h*8*s + 16*j) = half4(v[j*8 + h*4], v[j*8 + h*4 + 1], v[j*8 + h*4 + 2], v[j*8 + h*4 + 3]); \
    return; } \
  for (short j = 0; j < 2; j++) for (short i = 0; i < 8; i++) p[(c.x + (i >> 2)*8)*s + c.y + (i & 3) + 16*j] = half(v[j*8 + i]); } \
FG_FN f16v fg_nax_scale_rows_##SUF(f16v v, AS const float* p) {  /* C(m,n) *= p[m] */ \
  short2 c = fg_nax_coord(); f16v r; const float f0 = p[c.x], f1 = p[c.x + 8];   /* 每條執行緒只有 2 列：先讀 2 個係數 */ \
  for (short j = 0; j < 2; j++) for (short i = 0; i < 8; i++) r[j*8 + i] = v[j*8 + i] * ((i >> 2) ? f1 : f0); return r; }
LOADS(device, p1)
LOADS(threadgroup, p3)

// 注意力的線上 softmax：S 留在暫存器（MLX steel_attention_nax 的做法），每列的狀態放在共享記憶體的 48 個 float
//   s 是 Q·Kᵀ 的 16×32 塊；第 r 列是位置 q0 + r 的 query，第 c 行是位置 k0 + c 的 key；k > q 的遮掉（因果）
//   st 是這個 SIMD 群組自己的 48 個 float：st[0..15] 每列目前最大值（以 2 為底）、st[16..31] 每列總和、st[32..47] 這次 O 要乘的係數
//   sc = 縮放 × log2(e)；回傳 P = exp2(s·sc − 新最大值)。同一列的 4 條執行緒在 lane 第 0、3 位元不同 → shuffle_xor 1、8 合併
//   （試過把狀態也放暫存器：用 32 個 float 的大向量帶著走，或拆成 row_max／row_sum 等小函式，都慢 2–3 倍，見 docs/PERF_NOTES.zh-TW.md）
#define SOFTMAX(AS, SUF) \
FG_FN f16v fg_nax_softmax_##SUF(f16v s, AS float* st, int q0, int k0, float sc) { \
  short2 c = fg_nax_coord(); float mo[2], mn[2], sm[2] = {0.f, 0.f}; \
  for (short r = 0; r < 2; r++) { mo[r] = st[c.x + 8*r]; mn[r] = mo[r]; } \
  for (short j = 0; j < 2; j++) for (short i = 0; i < 8; i++) { \
    const short r = i >> 2; float v = s[j*8 + i]*sc; \
    v = (k0 + c.y + (i & 3) + 16*j > q0 + c.x + 8*r) ? -1e30f : v; \
    s[j*8 + i] = v; mn[r] = max(mn[r], v); } \
  for (short r = 0; r < 2; r++) { mn[r] = max(mn[r], simd_shuffle_xor(mn[r], ushort(1))); mn[r] = max(mn[r], simd_shuffle_xor(mn[r], ushort(8))); } \
  for (short j = 0; j < 2; j++) for (short i = 0; i < 8; i++) { \
    const short r = i >> 2; float p = fast::exp2(s[j*8 + i] - mn[r]); s[j*8 + i] = p; sm[r] += p; } \
  for (short r = 0; r < 2; r++) { sm[r] += simd_shuffle_xor(sm[r], ushort(1)); sm[r] += simd_shuffle_xor(sm[r], ushort(8)); } \
  float f[2], l[2]; \
  for (short r = 0; r < 2; r++) { f[r] = fast::exp2(mo[r] - mn[r]); l[r] = st[16 + c.x + 8*r]*f[r] + sm[r]; } \
  simdgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device); \
  if ((__metal_get_thread_index_in_simdgroup(ushort()) & 9) == 0) for (short r = 0; r < 2; r++) { \
    st[c.x + 8*r] = mn[r]; st[16 + c.x + 8*r] = l[r]; st[32 + c.x + 8*r] = f[r]; } \
  simdgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device); \
  return s; }
SOFTMAX(device, p1)
SOFTMAX(threadgroup, p3)
// 同上，但遮罩改成「第 c 行的 key 位置 k0 + c ≥ kmax 就遮掉」（每列一樣；不是因果）：
//   給共用前綴用（所有查詢列都能看前 kmax 個 key；最後一塊多讀到的列遮掉）
#define SOFTMAX_LIM(AS, SUF) \
FG_FN f16v fg_nax_softmax_lim_##SUF(f16v s, AS float* st, int kmax, int k0, float sc) { \
  short2 c = fg_nax_coord(); float mo[2], mn[2], sm[2] = {0.f, 0.f}; \
  for (short r = 0; r < 2; r++) { mo[r] = st[c.x + 8*r]; mn[r] = mo[r]; } \
  for (short j = 0; j < 2; j++) for (short i = 0; i < 8; i++) { \
    const short r = i >> 2; float v = s[j*8 + i]*sc; \
    v = (k0 + c.y + (i & 3) + 16*j >= kmax) ? -1e30f : v; \
    s[j*8 + i] = v; mn[r] = max(mn[r], v); } \
  for (short r = 0; r < 2; r++) { mn[r] = max(mn[r], simd_shuffle_xor(mn[r], ushort(1))); mn[r] = max(mn[r], simd_shuffle_xor(mn[r], ushort(8))); } \
  for (short j = 0; j < 2; j++) for (short i = 0; i < 8; i++) { \
    const short r = i >> 2; float p = fast::exp2(s[j*8 + i] - mn[r]); s[j*8 + i] = p; sm[r] += p; } \
  for (short r = 0; r < 2; r++) { sm[r] += simd_shuffle_xor(sm[r], ushort(1)); sm[r] += simd_shuffle_xor(sm[r], ushort(8)); } \
  float f[2], l[2]; \
  for (short r = 0; r < 2; r++) { f[r] = fast::exp2(mo[r] - mn[r]); l[r] = st[16 + c.x + 8*r]*f[r] + sm[r]; } \
  simdgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device); \
  if ((__metal_get_thread_index_in_simdgroup(ushort()) & 9) == 0) for (short r = 0; r < 2; r++) { \
    st[c.x + 8*r] = mn[r]; st[16 + c.x + 8*r] = l[r]; st[32 + c.x + 8*r] = f[r]; } \
  simdgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device); \
  return s; }
SOFTMAX_LIM(device, p1)
SOFTMAX_LIM(threadgroup, p3)
// C 塊（16×32）的左半（j = 0）或右半（j = 1）直接當 A（16×16）用：兩者每條執行緒持有的元素排列相同
// A 片段（16×16）每條執行緒持有的 8 個元素：第 0–3 個在第 fm 列、第 4–7 個在第 fm+8 列（fm 見檔頭）。
// 這兩個函式回傳各自 4 個元素的平方和（用 float 算）：給「矩陣乘的 k 迴圈順便算每列平方和」（融合 RMSNorm）用，
// 同一列的 4 條執行緒在 lane 第 0、3 位元不同，呼叫端再 shuffle_xor 1、8 加總
FG_FN float fg_nax_sq_lo(h8 a) { float s = 0.f; for (short i = 0; i < 4; i++) s += float(a[i])*float(a[i]); return s; }
FG_FN float fg_nax_sq_hi(h8 a) { float s = 0.f; for (short i = 4; i < 8; i++) s += float(a[i])*float(a[i]); return s; }
FG_FN h8 fg_nax_load_a_c(f16v s, int j) {
  h8 r; for (short i = 0; i < 8; i++) r[i] = half(j ? s[8 + i] : s[i]); return r; }

template <bool TB> static inline f16v fg_nax_mma_impl(h8 a, h16 b, f16v acc) {
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, TB, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto ca = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto cc = op.template get_destination_cooperative_tensor<decltype(ca), decltype(cb), float>();
  for (short i = 0; i < 8; i++) ca[i] = a[i];
  for (short i = 0; i < 16; i++) { cb[i] = b[i]; cc[i] = acc[i]; }
  op.run(ca, cb, cc);
  f16v r;
  for (short i = 0; i < 16; i++) r[i] = cc[i];
  return r;
}
// GLU：g·sigmoid(g)·u（SiLU 閘門），逐元素；gate 和 up 的 C 塊排列相同，所以同一條執行緒持有的元素一一對應
// 函式內切成 safe 數學模式（precise exp、一般除法、不重排），順序 g/(1+e)·u：和 FORTRAN 的 k_silu_mulh 逐位元相同。exp 要另外寫 precise::exp（safe 模式下 exp 仍是 fast_exp）；只換 precise::exp 不加 safe 模式也不夠（除法、乘法會被重排）。
// 本檔以 fast-math 編譯，若寫 exp／「/」會變成 fast_exp、fdiv fast 並重排成 g·u/(1+e)，誤差略大（8B 整批 vs 逐字 3.4→5.1e-2）；速度差在雜訊內
FG_FN f16v fg_nax_glu(f16v g, f16v u) {
  _Pragma("METAL fp math_mode(safe)") f16v r; for (short i = 0; i < 16; i++) r[i] = g[i] / (1.0f + precise::exp(-g[i])) * u[i]; return r; }
FG_FN f16v fg_nax_mma(h8 a, h16 b, f16v acc) { return fg_nax_mma_impl<false>(a, b, acc); }
// B 用轉置描述子（B 以列 = n、行 = k 持有，配 fg_nax_load_bt）：MLX 的 4-bit 矩陣乘也是這樣做，權重可以沿 k 連續讀
FG_FN f16v fg_nax_mma_bt(h8 a, h16 b, f16v acc) { return fg_nax_mma_impl<true>(a, b, acc); }
