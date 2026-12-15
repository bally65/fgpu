# fgpu 開發與效能日誌

> 這份是依時間順序寫的開發日誌（2026-12-13～14），原本是開發時的 README。文中的「現況」「現用」「現在」指當時的狀態，後面的小節常常推翻前面的說法；最終的數字與說法以 repo 根目錄的 README 為準。量測都在同一台 Apple M5（32 GB）上做。

讓 FORTRAN 寫的運算核心直接在 Apple Silicon GPU 上執行，寫核心時不用寫 Metal、C 或 Objective-C（神經加速器的呼叫經過手寫的 Metal 4 輔助函式庫 `fgnax.metal`）。

## 管線

```
kernel.f90 ─flang─▶ LLVM IR ─f2air─▶ AIR 文字 ─xcrun metal─▶ .air ─xcrun metallib─▶ .metallib
```

翻譯器 `f2air` 本身也是用 FORTRAN 寫的（`f2air.f90`，`fgpu` 第一次執行時會自動編譯）。除了蘋果的 `xcrun` 工具、flang、zsh 寫的驅動腳本 `fgpu` 和 `fgnax.metal`，翻譯本身都是 FORTRAN。最早有一個 Python 原型，沒有收進這個 repo（FORTRAN 版移植時和它逐字元比對過）。

主程式（也是 FORTRAN）透過 `objc_rt.f90` 直接呼叫 `objc_msgSend` 指揮 Metal：載入 `.metallib`、配置記憶體、派工作。

## 核心寫法規則

- `bind(C)` 的 subroutine 就是一個 GPU 核心
- 第一個參數 `integer(c_int), value` 是執行緒編號（從 0 起）
- 其餘參數一律傳參考，依序對應 `buffer(0)`、`buffer(1)`……
- 不能呼叫 FORTRAN 執行環境（I/O、allocate、內建的陣列運算等）

### GPU 內建功能（2026-12-13 加入）

在核心的宣告區寫 `include 'fgpu.inc'`（放在 `implicit none` 之後），就能用：

| 類別 | 寫法 | 翻成 |
|---|---|---|
| 編號 | `fg_gid_y/z`、`fg_lid_x/y/z`、`fg_tgid_x/y/z`、`fg_tpg_x/y/z`、`fg_ntg_x/y/z` | 內建參數（`uint3`）；用到任何一個時，第一個參數也改成 `uint3` 取 x |
| 編號 | `fg_lane`、`fg_sgid` | `thread_index_in_simdgroup`、`simdgroup_index_in_threadgroup` |
| SIMD | `fg_simd_sum/max/min`、`fg_simd_prefix_sum/isum`、`fg_simd_shuffle_down/up/xor`、`fg_simd_broadcast`；整數版加 `_i` | `air.simd_*`（宣告加 `convergent`） |
| 同步 | `fg_barrier()`、`fg_barrier_dev()`、`fg_simd_barrier()` | `air.wg.barrier`、`air.simdgroup.barrier` |
| 共享記憶體 | 核心裡宣告 `real(c_float), save :: tg_名字(大小)`（一定要 `tg_` 開頭） | `addrspace(3)` 全域陣列 |
| 8×8 矩陣 | `fg_mat_zero/load/load_t/mma`、`call fg_mat_store(m, 起點, 步距)`；矩陣用 `real` 變數當代號 | `air.simdgroup_matrix_8x8_*`（`<64 x float>`，迴圈裡的 phi 也會改型別） |
| 神經加速器（M5） | `fg_nax_zero/load_a/load_a_t/load_b/load_b_t/mma`、`call fg_nax_store(c, 起點, 步距)`、`c = fg_nax_scale_rows(c, 起點)`（每列乘自己的係數）、`a = fg_nax_load_a_h(起點, 步距)`（起點是 half 陣列；FORTRAN 端用 `integer(c_short)`，以 `h = fg_f2h(x)` 寫入）：一次 C(16×32) += A(16×16)·B(16×32)，A、B 轉 half、C 用 float。B 以「輸出 × 輸入」存時改用成對的 `bt = fg_nax_load_bt(起點, 步距)`＋`c = fg_nax_mma_bt(a, bt, c)`（轉置描述子，沿 k 一次讀 4 個；MLX 的做法）。結果要存成 half 時用 `call fg_nax_store_h(c, 起點, 步距)`（起點是 `integer(c_short)` 陣列）。B 是 half 時用 `fg_nax_load_b_h`、`fg_nax_load_bt_h`；`x = fg_h2f(h)` 把 half 轉回 float。注意力用：`p = fg_nax_softmax(s, 狀態, q0, k0, 縮放×log2e)`（S 留在暫存器做線上 softmax 與因果遮罩，每列狀態放 48 個 float 的共享記憶體，之後 `o = fg_nax_scale_rows(o, 狀態(33 起))`）；`p = fg_nax_softmax_lim(s, 狀態, kmax, k0, 縮放×log2e)`（同上，但遮罩改成「key 位置 ≥ kmax 就遮掉」，每列一樣、不是因果；給共用前綴用）、`a = fg_nax_load_a_c(c, 0 或 1)`（C 塊的左／右半直接當 A）。`s = fg_nax_sq_lo(a)`／`s = fg_nax_sq_hi(a)`：A 片段中這條執行緒在第 fm 列／第 fm+8 列那 4 個元素的平方和（用 float 算；fm 見 fgnax.metal 檔頭），給「矩陣乘的 k 迴圈順便算每列平方和」（融合 RMSNorm）用，同一列的 4 條執行緒呼叫端再用 shuffle_xor 1、8 加總（這三個目前沒有隨附的測試）。起點 16 位元組對齊且步距是 4 的倍數時，讀寫自動用 float4（不對齊就逐個讀，結果相同） | 呼叫 `fgnax.metal` 的輔助函式（Metal 4 `mpp::tensor_ops::matmul2d`）；fgpu 偵測到就另外編譯它並連結進同一個 metallib |

主程式要用 `dispatchThreadgroups:threadsPerThreadgroup:` 指定群組大小。矩陣指令測試：`kernels/mat.f90`＋`run_mat.f90`（3 項逐值相同、3 個反向檢查）；神經加速器測試：`kernels/nax.f90`＋`run_nax.f90`（裝置記憶體、轉置載入、共享記憶體、load_bt＋mma_bt、存成 half、B 是 half 兩種、C 當 A、注意力 softmax、fg_h2f 十條路，再加 6 條不對齊位址的版本，共 16 項各 16384 個值和 CPU 相同（softmax 容許 1e-5，其餘逐值相同）；載入方式錯、累加斷掉、共享記憶體位移錯、load_bt 配錯 mma、對齊快路徑讀錯、不對齊慢路徑讀錯、store_h 快／慢路徑寫錯、half 載入快／慢路徑讀錯、C 當 A 左右對調、遮罩多遮一格、h2f 轉錯都會失敗）。神經加速器的元素排列照抄 MLX `steel/gemm/nax.h`，是 Apple 沒有公開文件的部分，換 GPU 世代要重跑 `run_nax`。測試：`kernels/simd.f90`＋`run_simd.f90`（群組加總、8 種 SIMD 運算、三維派工 12 個編號、樹狀加總、純 SIMD 編號，共約 17 萬個值和 CPU 逐一相同；拿掉 barrier、換錯 SIMD 函式、換錯內建參數三種反向檢查都會失敗）。

## 用法

```bash
cd compiler/tests
../fgpu kernels/saxpy.f90            # 產出 kernels/saxpy.metallib
./run_tests.sh                       # 編譯並執行全部測試（執行檔在 build/）
```

## 已驗證（2026-12-13，Apple M5，flang 23.1.7，Metal 工具鏈 27B47）

| 核心 | 結果 |
|---|---|
| saxpy | 100 萬個元素全部和 CPU 相同；故意改錯的版本會被核對抓到 |
| matvec（含迴圈） | 16384 個輸出全部相同；67 GB/s（手寫 Metal 版是 89–111 GB/s） |
| 25 個數學函式（`kernels/math.f90`） | 精確版誤差 ≤ 4 ulp；MOD、NINT、FLOOR、ABS 等和 CPU 完全相同 |
| softmax、GELU、RMSNorm（`kernels/nn.f90`） | 最大誤差分別為 5e-8（絕對）、3e-4（相對）、1e-6（相對） |

### 支援的數學函式

EXP、LOG、LOG10、SQRT、SIN、COS、TAN、ASIN、ACOS、ATAN、ATAN2、SINH、COSH、TANH、`**`（次方）、HYPOT、MOD、MODULO、NINT、INT、FLOOR、CEILING、AINT、ANINT、ABS、MAX、MIN、SIGN。

預設用精確版（`air.<名字>.f32`）。設 `FGPU_FAST=1` 改用快速版：比較快，但誤差大很多；快速版 tanh 在 0 附近的相對誤差可達數萬 ulp，神經網路不建議使用。

不支援：ERF（GPU 沒有對應函式）、雙精度（Apple GPU 硬體不支援 double）。編譯器遇到會直接報錯並說明原因。

## 編譯速度

四個步驟加起來約 0.4 秒（flang 0.27、f2air 約 0.01–0.03、metal 0.05、metallib 0.05）。翻譯器只在編譯時跑一次，GPU 執行時完全不經過它。

## FORTRAN 版翻譯器怎麼驗證

移植時，FORTRAN 版和（未收錄的）Python 原型對 6 個測試核心（含邊角案例 `kernels/edge.f90`）、精確和快速兩種模式，共 12 份輸出，用 `cmp` 比對逐位元組相同；遇到 erf、雙精度、`value` 參數三種錯誤時，報錯訊息和結束碼也相同。之後全部 GPU 測試改用 FORTRAN 版編譯，結果和原本一樣。

加入 GPU 內建功能後，用改之前的 FORTRAN 版輸出當基準：舊的 7 個核心檔（含 Qwen 的 14 個核心）精確與快速兩種模式共 14 份輸出逐位元組相同。

## 相關的前例

目前沒找到 FORTRAN 編譯到 Apple GPU 的公開專案（2026-12-13 查過）。走同一條路「LLVM IR → AIR → metallib」的其他語言，例如 Julia 的 Metal.jl（https://github.com/JuliaGPU/Metal.jl），也要處理同一個問題：AIR 用的是舊式有型別的指標。

## 踩過的坑

1. AIR 用舊式有型別的指標（`float addrspace(1)*`），flang 輸出的是新式 `ptr`。解法：所有指標統一表示成 `i8 addrspace(1)*`，要讀寫時才 bitcast。
2. flang 預設會針對 CPU 做向量化，產生 `llvm.vector.reduce.*`，GPU 驅動遇到會崩潰（XPC_ERROR_CONNECTION_INTERRUPTED）。解法：加 `-fno-vectorize -fno-slp-vectorize -fno-unroll-loops`。
3. 舊版 LLVM 規定文字裡的浮點常數必須能被 float 精確表示（例如 0.3 就不行），新版 LLVM 還會寫成 `f0x…` 的新格式。解法：一律改寫成 64 位元十六進位。
4. FORTRAN 的 MOD、MODULO 會呼叫執行環境，並額外傳原始檔名和行號；改寫成 `air.fmod`，再補上取符號的修正。
5. FORTRAN 不分大小寫：區域變數 `p` 會蓋掉模組常數 `P`，`t` 和 `T`、`l` 和 `L` 也一樣。
6. 對照方法：把一個小的 `.metal` 檔用 `xcrun metal -S -emit-llvm` 編譯，可以看到蘋果自己產生的 AIR。

## 還不支援

`value` 純量參數、核心裡的區域陣列（要用 `tg_` 共享記憶體或拆成純量）、多重索引的 getelementptr、核心之間互相呼叫、ERF、雙精度。

### 效能筆記：神經加速器的讀取寫法（2026-12-14，二分比對 MLX 找到）

同樣的 4-bit 矩陣乘（512 字 × 2048 → 6144），把 MLX 的核心單獨編出來，一次換一個零件成我們的寫法：

| 版本 | 時間 |
|---|---|
| MLX float32 | 1.25–1.27 ms |
| 我們原本 | 1.67 ms |
| ＋ x 用 float4 讀（對齊快路徑） | 1.40–1.44 ms |
| ＋ 權重用 load_bt／mma_bt | 1.34–1.40 ms |

- 讀的位址完全一樣，**一次讀 1 個、讀 8 次**比**一次讀 4 個（float4）、讀 2 次**慢約 0.2 ms；編譯器不會自己合併。`packed_float4`（不要求對齊）沒有用，一定要對齊的 float4。
- B 逐個轉置讀（load_b_t）比轉置描述子＋沿 k 連續讀慢約 0.05–0.2 ms。
- 權重解壓方式、累加器順序、輔助函式分開連結都不是原因（各自換掉時間不變）。
- 隔離量測程式：`tools/qmm_ab.swift`。

### 效能筆記：注意力核心（2026-12-14，二分比對 MLX `steel_attention_nax`）

整批因果注意力（2048 字、16 頭、8 組 K/V、head_dim 128），把 MLX 的核心單獨編出來，和我們的核心讀同一份資料：

| 版本 | 時間 |
|---|---|
| MLX（Q/K/V 都 half） | 1.43–1.45 ms |
| 我們原本（S 經共享記憶體逐個算 softmax，K/V float） | 3.2–3.3 ms |
| ＋ S 留在暫存器（fg_nax_softmax）、P 直接當 A（fg_nax_load_a_c） | 2.6–2.9 ms |
| ＋ K/V 快取存 half | 1.81–1.84 ms |
| ＋ 群組同步（整群同一個迴圈終點，P·V 中途 fg_barrier）＋ 輔助函式標 always_inline | **1.47–1.48 ms** |

- 收益最大的是 K/V 改 half：每組 16 個 query 都要把前面的 K/V 全讀一遍，讀取量就是瓶頸。
- 沒有用的：群組排法對調成 (字區塊, 頭)（half 沒差、float 慢 15%）；像 MLX 一樣每個 key 區塊重讀 Q（我們的 Q 是 float，慢一倍）。
- softmax 的每列狀態放共享記憶體最快。試過放暫存器：用 32 個 float 的大向量帶著走慢 2 倍，拆成 row_max／row_sum 等小函式慢 3 倍。原因是 fgnax 的輔助函式和核心在不同模組（metallib 只是打包），呼叫多了就貴。
- 最後 25% 的找法：把 MLX 的核心抄成可替換零件的版本（本機實驗檔 clone.metal，沒有收進 repo），一次換一個零件成我們的寫法。第一次抄的版本慢一倍，原因是漏了 MLX 每個內層迴圈的 `#pragma unroll`（沒展開時 `frag_at(0, ik)` 變成動態索引、放進記憶體），補上後和 MLX 一樣快。換零件的結果：我們的載入 +0.12 ms、乘法 +0.07 ms、softmax −0.03 ms、Q 留在暫存器 −0.13 ms，全部換成我們的反而比 MLX 快（1.37 ms）。所以差距不在零件，在結構。
- 結構差別是**群組同步**：MLX 讓 4 個 SIMD 群組跑一樣多圈，P·V 做到一半 `threadgroup_barrier` 一次，大家步調一致，讀進快取的 K/V 被 4 個群組共用。只統一迴圈終點不同步沒效（1.64 ms），要兩件一起。
- 但同步在我們的核心一開始沒作用：fgnax 的輔助函式和核心分開編譯、只用 metallib 打包時，每次呼叫都是真的函式呼叫，驅動沒辦法跨呼叫排程。在 fgnax.metal 的每個函式標 `__attribute__((always_inline))` 後，驅動建立管線時會把它們內聯，同步才生效（1.83 → 1.47 ms）。其他核心（qmm 等）時間不變。
- 試過但不用的：用 `xcrun air-link` 合併模組再 `air-opt -O2`（有的核心變快、有的變慢 2–3 倍）；合併後強制內聯再 O2（變慢）。只標 always_inline、不改 fgpu 流程就夠了。
- 早先「狀態放暫存器較慢」「群組同步沒效」的結論，都是在沒內聯（或沒展開）時量的，不可靠；內聯後狀態放暫存器和放共享記憶體一樣快，保留現在的寫法。
- 引擎逐核心計時（0.6B、2596 字）：注意力 162 → 119（K/V half）→ 79 ms（群組同步＋內聯）；MLX 同樣分塊 67 ms。同一時段交替量（接電源）：讀 prompt 0.6B 5206→6126 tok/s（+18%）、1.7B 2521→2719（+8%）、8B 595→614（+3%），MLX 8931／3644／764；長 prompt 後逐字生成 0.6B 117→158、8B 22.8→24.8。
- K/V half 那一步單獨量的引擎實測（接電源，交替多次）：讀 prompt 0.6B 5557→6083 tok/s（+9%）、1.7B 2682→2809（+5%）、8B 623→633（+2%）；長 prompt 後的逐字生成 0.6B 118→160 tok/s（+36%）、8B 23.1→25.3（+9%），短 prompt 不變。

### 效能筆記：qmm 迴圈結構（2026-12-14，二分比對 MLX `affine_qmm_t_nax`）

同樣把 MLX 的 4-bit 矩陣乘抄成可替換零件的版本（本機實驗檔，沒有收進 repo；x half、權重 float、輸出 float），逐項換成我們的寫法：

- 權重解壓換成我們的寫法：不變。
- 載入＋乘法換成我們的函式：+0.07–0.1 ms（約 8%）。
- **k 迴圈結構**影響最大：每圈 16 且全部展開 +0.5 ms（暫存器爆掉）；每圈 16 不展開 +0.16 ms；每圈 32（MLX 的做法）只 +0.07 ms。MLX 用 `volatile` 擋重排，我們不加也一樣。
- 我們的 FORTRAN 版原本是「每圈 16 不展開」，而且權重解壓的兩層小迴圈因為 flang 的 `-fno-unroll-loops` 沒展開。gen_qmm3.py 加了 `--ks 2`（每圈 32）和 `--wun`（解壓直接展開寫出），單獨量 1.33–1.43 → 1.21–1.24 ms；引擎現用這兩個選項。
- 剩下約 8% 在載入／乘法函式（每次執行時檢查對齊等），還沒處理。
- 引擎實測（安靜機器、接電源，讀 2596 字 prompt，tok/s，三次）：

  | 模型 | qmm 改前 @512 | 改後 @512 | 改後 @1024 | 改後 @2048 | MLX |
  |---|---|---|---|---|---|
  | 0.6B | 6531 | 6997 | 7312 | 7369 | 9403 |
  | 1.7B | 2982 | 3226 | 3291 | 3190 | 3919 |
  | 8B | 630 | 679 | 670 | 652 | 776 |

- 分塊大小（`QG_CHUNK`，預設改為 1024）：0.6B 的 GPU 時間合計在 512 和 2048 幾乎一樣（366 vs 362 ms），差異來自主程式每段的派工開銷；8B 分塊變大反而 qmm 慢一點。各分塊結果逐位相同。
- 當時：0.6B 為 MLX 的 77%（GPU 時間 qmm 57%、注意力 22%、add_norm 12%），8B 為 87%（qmm 89%）。

### 效能筆記：qmm 的對齊檢查（2026-12-14）

- 複製版逐項換回 MLX 的載入：x 和權重兩個載入函式的「執行時對齊檢查」佔了剩下的 0.06 ms（約 7%）。拿掉檢查的複製版 0.935 ms，和 MLX 0.924 只差 1%。
- 新增內建函式 `fg_nax_load_a_al`、`fg_nax_load_a_h_al`、`fg_nax_load_bt_al`：不檢查對齊，呼叫端保證起點與步距都是 4 個元素的倍數（不對齊時結果未定義）。共享記憶體陣列由 f2air 以 `align 64` 宣告；主程式檢查 qmm 的 n_in 是 64 的倍數。
- gen_qmm3.py 加 `--al`；引擎當時用 `--bk64 --bt --ks 2 --wun --al`（後來再加 `--wh --sw 4`，見 regen.sh）。單獨量 k_qmm3h：1.108（2026-12-14 開始時）→ 0.988（--ks 2 --wun）→ **0.931 ms**，MLX 0.925。
- 驗證：MLX 比對長 30/30、短 10/10、float 30/30、-fcheck=all 5/5，整批 vs 逐字三模型 20/20，誤差與改前逐位相同；反向（bt_al 偏 4 格）0/10；run_nax 全部通過。
- 整體讀 prompt（2596 字，tok/s，三次中位數）：

  | 模型 | 當天 qmm 改前 | 改後（當時） | MLX | 佔 MLX |
  |---|---|---|---|---|
  | 0.6B | 6514 | 7438 | 9533 | 78% |
  | 1.7B | 2892 | 3324 | 3842 | 87% |
  | 8B | 633 | 710 | 782 | 91% |

- 0.6B GPU 時間：qmm 53%、注意力 22%、add_norm 13%。剩下的差距主要在核心以外（派工、逐元素核心），單一核心已接近 MLX。

### 效能筆記：add_norm 改寫、gate/up/silu 融合（2026-12-14）

- **合併派工先量再做**：q/k/v 合成一次 qmm，0.6B 這段快 14%、整體約 2%；gate/up 合併、8B 的 q/k/v 合併都沒差（矩陣夠大）。暫不做。
- **k_add_normh**：舊版一列 1024 條執行緒＋群組同步，實際約 68 GB/s；改成一個 SIMD 群組一列、一個群組 4 列、只用 SIMD 內加總，44 → 12 ms（0.6B 讀 prompt +10%）。主程式要求 d_model 是 128 的倍數。
- **k_qmm_gluh**（gen_glu.py 產生）：gate、up 兩個 qmm＋silu 融合成一次派工。群組 64 字 × 64 輸出（後改為 128 字 × 32 輸出，見最後一節），tg_w 0–63 列 gate、64–127 列 up（half 存，float 會超過 32KB）；同一條執行緒的 gate、up 累加元素位置一一對應，收尾 `fg_nax_glu` 在暫存器算完直接寫 half。gate、up 權重仍是兩個緩衝區（不多用記憶體），逐字生成不受影響。`QG_NOGLU=1` 可關掉。新內建：`fg_nax_glu`、`fg_nax_load_bt_h_al`。
- 驗證：MLX 比對長 30/30、短 10/10、float 30/30、-fcheck=all 5/5、分塊 512 30/30；整批 vs 逐字三模型 20/20；反向（add_norm 第 4 段寫錯、glu 下半塊配錯 up）都 0/10。誤差略升的原因已查明並修好：fgnax.metal 以 fast-math 編譯，fg_nax_glu 的 exp 變成 fast_exp、除法變 fdiv fast 並重排。改成函式內 `METAL fp math_mode(safe)`＋`precise::exp` 後，0.6B、8B 的融合與不融合 logits **逐位元相同**，速度不變（0.6B 融合 8552 vs 不融合 8206 tok/s）。
- 讀 prompt（同一時段，tok/s）：

  | 模型 | 改前 | ＋add_norm | ＋融合 | MLX | 佔 MLX |
  |---|---|---|---|---|---|
  | 0.6B | 7030 | 7659 | 8125 | 8775 | 93% |
  | 1.7B | 3112 | 3139 | 3264 | 3699 | 88% |
  | 8B | 700 | 699 | 695 | 779 | 89% |

### 差距歸因（2026-12-14，分頭量測後再交叉複查）

- 0.6B 讀 prompt 同時段總差約 28.5 ms，約一半是**計時口徑**：我們的數字含 GPU 第一段冷啟動約 10–13 ms＋首次送出約 5 ms，MLX 的 speed_prefill 先暖機、不含。其餘：最後一層白算 9.1 ms（MLX lazy 剪枝，實測）、qk_preph 約為 MLX 2 倍（多約 8 ms）、CPU 算 RoPE 表＋每段等待約 7 ms；MLX 反而多付最後一字 _step 與 clear_cache 約 15–20 ms。
- 被推翻的說法：qmm「已打平」（8B 確認慢約 7%；0.6B／1.7B 三種量法方向矛盾，未定）、融合「贏 MLX 11 ms」（同條件下打平）、MLX 並行派工 3.5%（同熱狀態只差 1%）、背景 CPU 佔用拉長空檔（重現不了）。
- 最大方法問題：MLX 自己新開程式 vs 持續負載差 4–11%（熱）；只有同狀態交替量才可比。KPROF 每次派工的固定底（約 15–30 µs）會讓逐核心比較偏向對我們不利。
- 逐字生成：0.6B 88%、1.7B 96%、8B 打平；差在每字 commit 後等待＋CPU 取 argmax，沒有和 GPU 重疊。
- 未解釋：1.7B 約 29 ms（37%）、8B 約 170 ms（40%，8B 總差距從未在冷卻後同時段量過）。當時的下一步建議是用 `xcrun xctrace record --template 'Metal System Trace'` 兩邊各錄一次。
- 修法優先序（以下多數已在後面幾節完成）：載入時暖機（多半是口徑）、最後一層只算 K/V（約 3%）、RoPE 表預算（約 6.5 ms）、qk_preph 重寫（7–14 ms）、8B qmm tg_w／輸出改 half（約 2%）、逐字生成管線化（0.6B 生成約 +13%）。

### 效能筆記：三項主程式修法（2026-12-14）

- **RoPE 表載入時一次算好**（max_tok+chunk 列，第 t 列＝位置 t，公式和原本每段現算的完全相同），用 `bind_rope`（緩衝區位移）從目前位置那一列開始綁；整批、逐字、未融合路徑都改用它，核心不變。
- **最後一層剪枝**：不要 logits 的段（非最後一段），最後一層只算 k、v 的 qmm 和 qk_prep（寫 KV 快取），q 的 qmm、注意力、o、MLP 全跳過（MLX 的 lazy 計算也這樣剪）。`QG_NOPRUNE=1` 關掉。
- **載入後暖機**：跑 64 字 prompt＋一個逐字步，讓每個核心先跑過一次（第一段 GPU 工作固定多 10–13 ms）；算在載入時間，不算進讀 prompt；結束後把 KV 快取第 0..63 列清回 0（整批注意力會讀到 prompt 之後被遮罩的列）。max_tok<1 不暖機。`QG_NOWARM=1` 關掉。
- 驗證：新舊引擎 logits＋30 個生成 token **逐位元相同**——三模型長／短 prompt、整批／逐字／未融合／float／分塊 512、2048／不融合 GLU、各新功能單獨關掉、-fcheck=all；MLX 比對長 30/30、短 10/10。反向：最後一層不寫 K/V（11/30）、逐字 RoPE 固定第 0 列（1/30）、整批 RoPE 偏一列（3/30）都抓到；**逐字 RoPE 偏一列只比生成 token 抓不到（30/30），要用 QG_NOBATCH 比 logits 才抓得到**（RoPE 只看相對距離，偏一格對貪婪解碼影響很小）。獨立複查：RoPE、剪枝沒有錯；暖機的兩個邊界問題（空輸入、遮罩列留暖機值）已修。
- 讀 prompt（同時段交替，tok/s）：

  | 模型 | 改前 | 新（不暖機） | 新（暖機） | MLX | 佔 MLX |
  |---|---|---|---|---|---|
  | 0.6B | 8627 | 8869 | 9450 | 9521 | 99% |
  | 1.7B | 3564 | 3660 | 3751 | 3988 | 94% |
  | 8B | 795 | 803 | 791 | 843 | 94% |

  「不暖機」那欄是真的加速（RoPE＋剪枝，+1–3%）；暖機的部分主要是讓計時口徑和 MLX（speed_prefill 先暖機）一致。

### 效能筆記：QK 前處理重寫、逐字生成管線化（2026-12-14）

- **k_qk_prep4h**（取代 k_qk_preph）：一個 SIMD 群組管一個頭、每條 lane 管第 l、l+32、l+64、l+96 個元素，RoPE 配對 (j, j+64) 在同一條 lane，不用群組同步、不用共享記憶體。平方和照舊版順序（四段各自 simd_sum 再從 0 依序加）→ 和舊版逐位元相同。接預設注意力時 q 直接寫成 half（b_qh），注意力 `k_attn_naxqh`（`gen_attn.py --qh`）用 `fg_nax_load_a_h_al` 讀：神經加速器本來就先把 q 轉成 half 再乘，所以結果不變、讀的量減半。0.6B：QK 19.3→13.8 ms、注意力 69.7→66.5 ms；8B：QK 41.8→24.3 ms。`QG_OLDQK=1` 用舊版對照。Q 改 half 後再試「每個 key 區塊重讀 Q」仍然較慢（66.9→71.8 ms）。
- **逐字生成管線化**：量測發現 GPU 每個字的工作時間已經等於 MLX 每個字的總時間，差的全是兩步之間 GPU 閒著（CPU 排工作、等完成、把 15 萬個 logits 拿回來挑字）。改成 GPU 的 `k_argmax` 把下一個字寫進 b_toks、下一步的 k_embed 直接從那裡讀；CPU 先送出第 s+1 步再等第 s 步（同一個佇列、緩衝區預設追蹤相依，GPU 端自動排好先後）。`k_argmax` 照 gfortran maxloc 的語意：跳過 NaN、同值取最小索引、全是 NaN 回 0（另寫的 Swift 單元測試 30/30，沒有收進 repo；含 NaN、±inf、±0、n<1024，開 shader validation）。遇到結束字時多送的那一步會做完再離開，但不算進計時（MLX 也這樣算）。`QG_NOPIPE=1` 關掉。
- 驗證：新舊引擎 logits＋生成 token 逐位元相同（三模型長／短 prompt、結束字出現在不同位置、max_new 0/1/2/5、各開關、-fcheck=all）；MLX 比對長 30/30、短 10/10。反向：cos 欄錯位、平方和順序轉一格、half q 寫錯一格、argmax 偏一、沒等就讀下一個字，全部抓到。兩輪獨立複查（核心／主程式、GPU 順序／迴圈邏輯）：沒有會改變輸出的錯；量測分母、NaN、n<1024、最後一步多算等小問題已修。
- 速度（同時段交替，tok/s）：

  | 模型 | 讀 prompt 改前 | 讀 prompt 新 | MLX | 生成 改前 | 生成 新 | MLX |
  |---|---|---|---|---|---|---|
  | 0.6B | 9439 | 9699（102%） | 9502 | 276 | 300（99%） | 303 |
  | 1.7B | 3781 | 3824（96%） | 3966 | 113 | 118（99%） | 119 |
  | 8B | 822 | 825（95%） | 872 | 28.4 | 28.7（99%） | 28.9 |

- 剩下：1.7B／8B 讀 prompt 差 4–5%，主要在 qmm／GLU（8B 佔 90%）；生成剩約 1% 是逐字的矩陣乘向量核心本身。
- 附記：Metal 驗證層（MTL_DEBUG_LAYER=1）會擋「用 setBytes 綁到沒標 const 的指標」，引擎所有核心的 dims 都是這樣傳（flang 產生的參數沒有 const）；正式執行不開驗證層所以不影響，要開驗證層得先讓 f2air 對唯讀參數標 constant。

### 效能筆記：qmm 權重存 half＋分組排序（2026-12-14）

- **先修正比較對象**：之前說 qmm「追平 MLX」是對 MLX 的 bk32 版本；MLX 實際派工用的是 `affine_qmm_t_nax_bfloat16_t_gs_64_b_4_bm64_bn64_bk64_wm2_wn2_alN_true_batch_0`（mlx.metallib 裡直接拿來量，和自己編的同設定一樣快；repo 的 tools/ 用自己編的版本，見 tools/mlx_qmm_ref.metal）。對這個版本，我們一般尺寸慢 4–5%，K=12288 反而快 10%。另外：Python 一次 eval 串 20 個 quantized_matmul 量出的時間比單顆 GPU 時間短（MLX 會讓互不相依的操作部分並行），不能拿來比單一核心。
- **--wh**（`gen_qmm3.py`）：解壓後的權重在共享記憶體 tg_w 存 half（MLX 也是），讀取用 `fg_nax_load_bt_h_al`。神經加速器本來就把 B 轉成 half 再乘，兩邊都是就近偶數捨入、保留次正規數 → 結果逐位元相同。一般尺寸快 4–5%，追平 MLX。
- **--sw 4**（分組排序）：群組照派工順序重新對應，每 4 個字區塊一組、組內字區塊先變，再換下一個輸出區塊。權重矩陣比快取大時（8B 的 down 是 25 MB），原本每個字區塊都要把整個權重從主記憶體重讀一次；分組後一塊權重讀一次給 4 個字區塊用。half tg_w 讓同時執行的群組變多，K ≥ 10240 時原本反而變慢（9.66 vs float 8.85 ms，MLX 也有同樣的懸崖 9.58），加了分組排序後 8.35 ms。格數用 `fg_ntg_x/y` 讀實際派工的值。GLU 核心試過分組排序沒有幫助（略慢），維持原樣。
- 單顆核心（M=1024，ms）：

  | 尺寸 N×K | 改前 | 改後 | MLX |
  |---|---|---|---|
  | 4096×12288（8B down） | 8.72 | 8.35 | 9.58 |
  | 4096×4096（8B q/o） | 2.56 | 2.43 | 2.46 |
  | 12288×4096 | 7.65 | 7.23 | 7.33 |
  | 2048×6144（1.7B down） | 1.99 | 1.93 | 1.97 |
  | 6144×2048 | 1.84 | 1.75 | 1.75 |

- 驗證：新舊引擎逐位元相同（三模型長／短 prompt、分塊 512/1024/2048、各開關）；harness 七種尺寸輸出相同。反向：分組最後一組對應錯、權重讀錯一欄，都抓到。獨立複查：重新對應是一對一（窮舉 ntx 1–69 × ntk 1–1199）、half 逐位元等價的理由成立；建議的格數防護已改。
- 整體讀 prompt（tok/s，同時段交替）：0.6B 9729（MLX 9388，104%）、1.7B 3865（3943，98%）、8B 837（834，100%）。分塊 2048 對 0.6B／1.7B 小幅有利、8B 慢 3%，預設維持 1024。

### 效能筆記：GLU 改 128 字 × 32 輸出＋分組排序（2026-12-14）

- qmm 升級後，兩次單獨 qmm 比融合 GLU 還快（1.7B 3.49 vs 3.67 ms、8B 14.46 vs 14.78 ms），融合本該省一次 x 讀取卻輸了。
- `gen_glu.py` 加 `--tm/--tn`：群組改成 **128 字 × 32 輸出**（gate 32 列＋up 32 列，每列 2 條執行緒各解 4 個字；SIMD 群組 4×1，各 32 字 × 32 輸出，累加器仍是 4 個）。每列解壓後的權重用在 128 個字上，解壓量對乘法量減半。再加 **分組排序 8**（1024 字的分塊剛好 8 個字區塊 → 每一欄權重只從主記憶體讀一次）。
- 單顆（M=1024，ms）：8B 14.79 → **13.77**（−7%）、1.7B 3.66 → **3.45**、0.6B 0.935 → **0.894**，都比兩次單獨 qmm 快。結果逐位元相同。
- 主程式：`glu_bn`／`glu_bm` 常數（產生器會同步改寫），派工 (d_ff/glu_bn, ⌈ntk/glu_bm⌉)；分塊大小改成 128 的倍數。已知小代價：≤ 64 字的段 GLU 要補到 128 列（只影響很短的 prompt）。
- 驗證：新舊逐位元相同（三模型長／短、分塊 512/640/2048、各開關、-fcheck=all）；MLX 比對 30/30。反向：up 讀成 gate 的列、解壓半列錯位，都抓到。複查：無正確性問題；產生器預設值和派工綁定、註解、護欄已修。
- **整體讀 prompt（tok/s，同時段交替）：0.6B 9881（MLX 9292，106%）、1.7B 4064（3988，102%）、8B 872（842，104%）。**兩邊計時涵蓋的範圍不同（MLX 多算第一個生成字的取樣與下一步，約 15–20 ms），0.6B／1.7B 的領先落在這個差距之內，應讀成「相當」；8B 領先約 3.4%。
- 8B 只看單一時段：前一節同一天另一時段是 837 對 834（100%），MLX 8B 在不同時段量到 834～872。三個模型都讀成和 MLX「相當」。

### 正確性紀錄：check.py 和 MLX 比對（2026-12-15，發佈版建置）

- 環境：Apple M5、macOS 27.2.1；mlx 0.31.2、mlx_lm 0.29.1、transformers 4.53.3、numpy 2.5.1。引擎用發佈版編譯器重編（產生的 `qwen_kernels.air.ll` 和開發版的建置逐位元相同，所以上面的速度表仍適用）。MLX 端整個轉成 float32 當參考。
- 指令（在 `qwen3/` 下；`$M` 是模型資料夾，`$Q` 是「請用三句話解釋為什麼天空是藍色的。」）：
  - 長 prompt：`python3 check.py "$M" "$(cat long_prompt.txt)" 30`（切字後 2596 個 token）
  - 短 prompt：`python3 check.py "$M" "$Q" 10`（切字後 25 個 token）
- 結果（logits 最大差取最後一個 prompt 位置；四次結束碼都是 0）：

  | 模型 | prompt | logits 最大差 | logits 範圍 | 貪婪解碼一致 | 前 5 名 |
  |---|---|---|---|---|---|
  | 0.6B | 長 | 5.60e-2 | −18.4～17.3 | 30/30 | 第 4、5 名對調 |
  | 0.6B | 短 | 3.16e-2 | −19.2～22.8 | 10/10 | 相同 |
  | 1.7B | 長 | 9.65e-2 | −20.8～25.1 | 30/30 | 第 4、5 名對調 |
  | 1.7B | 短 | 5.41e-2 | −21.0～33.8 | 10/10 | 前 4 名相同，第 5 名不同 |

- 8B 沒比：float32 參考放不進 32 GB。
- 舊版 README 的「0.6B 短 0.037」，以及之前另一次 0.6B 核對得到的 3.77e-2，用的 prompt 沒有記下來，和這裡的短 prompt 不能直接比；README 的表已改用本節數字。README 原本列的 MLX 0.6B 單次數字（9392、9401、9083）沒有留下原始紀錄，已從 README 刪除。
