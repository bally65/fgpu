# fgpu：讓 FORTRAN 在 Apple GPU 上跑

**fgpu** 把 FORTRAN 寫的運算核心編譯成 Apple Silicon GPU 程式（Metal AIR → `.metallib`）。核心用 FORTRAN 寫，不用為它寫 Metal、C 或 Objective-C。翻譯器本身也是 FORTRAN 寫的；FORTRAN 主程式透過 `objc_msgSend` 直接指揮 Metal。M5 神經加速器的呼叫則經過一個小的手寫 Metal 4 輔助函式庫（`compiler/fgnax.metal`，部分照 MLX）。

這個 repo 附上一個完整規模的測試：**主程式和 GPU 核心都用 FORTRAN 寫的 Qwen3 推論引擎**。切字用 Python，部分核心由 Python 產生器寫出。在 Apple M5 上，它讀 2,596 個 token 的 prompt，速度和 Apple 的 MLX 相當；生成速度是 MLX 的 99%。數字與注意事項見下方。

[English](README.md)

> 狀態：實驗性質。只在一台機器上測過（MacBook Pro、Apple M5、32 GB、macOS 27.2.1）。
>
> 開發說明：程式和文件是在 AI 程式助理的大量協助下寫成的；所有數字都在上面這台機器上實測。

## M5 推論實驗

[建置與使用](M5.md) · [ANE 與 GPU 並行](parallel/README.md) · [樹狀驗證](tree/README.md) · [逐題數據](tree/results/report.md)

新增 Fortran 原生切詞、雙模型推論、前文比對與 MLX 驗證。六道短題各跑三輪，自適應樹狀版本在單台 M5 上的整體速度為 MLX 逐字生成的 **1.37 倍**。1,728 個輸出 token 全部一致，18 輪都未達兩倍。實驗中的合併投影核心另列，未納入這個數字。下方原始測試保留作為單模型基準。

## 原理

```
kernel.f90 ─flang─▶ LLVM IR ─f2air─▶ AIR 文字 ─xcrun metal─▶ .air ─xcrun metallib─▶ .metallib
```

- `compiler/fgpu`：驅動腳本（zsh）。第一次執行時編譯 `f2air`。`f2air` 執行檔和 fgnax 快取放在 `compiler/build/`；`.ll`、`.air.ll`、`.air`、`.metallib` 寫在原始核心旁邊。
- `compiler/f2air.f90`：把 flang 輸出的 LLVM IR 轉成 Apple 的 AIR。轉換內容包括有型別指標、位址空間、GPU 內建功能和數學函式。
- `compiler/fgpu.inc`：GPU 功能的 FORTRAN 介面。提供：
  - 執行緒、群組、SIMD 編號；
  - SIMD 加總與 shuffle、群組同步；
  - 共享記憶體（`tg_` 開頭的陣列）；
  - 8×8 矩陣指令；
  - M5 神經加速器（`fg_nax_*`，一次算 16×32 += 16×16 · 16×32）。
- `compiler/fgnax.metal`：神經加速器的 Metal 4 輔助函式，核心有用到才連結進去。
- `compiler/objc_rt.f90`：最小的 Objective-C 執行環境綁定，讓 FORTRAN 主程式能載入 `.metallib`、配置記憶體、派工。

核心寫法規則：
- `bind(C)` 的 subroutine 就是一個 GPU 核心。
- 第一個參數（`integer(c_int), value`）是執行緒編號。
- 其餘參數依序對應各個緩衝區。

細節和完整的 GPU 功能表見 `docs/PERF_NOTES.zh-TW.md`。

## 需要

- Apple Silicon Mac，**macOS 27.2 以上**（`f2air.f90` 把 AIR 的 target triple 固定為 `macosx27.2.0`）。
- 支援 Metal 4 的 Xcode 命令列工具（`xcrun metal`、`xcrun metallib`）。測過 Xcode 27.2（27B52），`metal` 32023.922。
- `flang`（測過 Homebrew flang 23.1.7）和 `gfortran`（測過 Homebrew GCC 16.2.0）。
- 神經加速器核心和 Qwen3 引擎需要 **Apple M5**。
- Qwen3 的腳本需要 Python，套件見 `qwen3/requirements.txt`。要和 MLX 比對時才需要 `mlx`、`mlx_lm`。

## 快速開始

```bash
cd compiler/tests
./run_tests.sh          # 編譯測試核心，在 GPU 上跑，和 CPU 的答案比對
```

測試內容：
- saxpy、含迴圈的矩陣乘向量：每個元素都要和 CPU 相同；
- 16 個浮點數學函式（和雙精度標準答案比，≤ 4 ulp），以及 9 個取整／整數運算（完全相同）；
- softmax／GELU／RMSNorm：誤差門檻；
- SIMD 運算、8×8 矩陣、神經加速器的各條路徑（對齊與不對齊）：完全相同。

任何一項不對，結束碼就不是 0。以下三項不判定通過與否：
- 快速版數學函式（`FGPU_FAST=1`）只印誤差，沒有門檻。快速版 tanh 在 0 附近可能差數萬 ulp。
- `kernels/edge.f90` 只檢查能不能編譯。
- 不是 M5 的晶片會跳過神經加速器測試。

Qwen3 引擎（MLX 格式的 4-bit 模型）：

```bash
hf download mlx-community/Qwen3-0.6B-4bit           # huggingface_hub 的指令
cd qwen3
./build.sh
python3 chat.py "~/.cache/huggingface/hub/models--mlx-community--Qwen3-0.6B-4bit/snapshots/*" \
                "用一句話解釋為什麼天空是藍色的。" 100
```

`qwen3gpu` 從標準輸入讀 token 編號，印出生成的 token 編號；切字由 `chat.py` 處理。`check.py <模型> "<問題>" [n]` 會拿 logits 和貪婪解碼的結果跟 MLX 比對，token 不一致時結束碼不是 0。

## 結果（Apple M5，2026-12-14）

讀 prompt：`qwen3/long_prompt.txt`（切字後 2,596 個 token），token/秒，和 MLX 在同一時段交替跑，取 3 次平均：

| 模型（4-bit） | fgpu | MLX 0.31.2 | 比值 |
|---|---|---|---|
| Qwen3-0.6B | 9881 | 9292 | 1.06 |
| Qwen3-1.7B | 4064 | 3988 | 1.02 |
| Qwen3-8B | 872 | 842 | 1.04 |

生成：prompt 是「請用三句話解釋為什麼天空是藍色的。」，貪婪解碼，最多 150 個 token，token/秒：

| 模型 | fgpu | MLX | 比值 |
|---|---|---|---|
| Qwen3-0.6B | 300 | 303 | 0.99 |
| Qwen3-1.7B | 118 | 119 | 0.99 |
| Qwen3-8B | 28.7 | 28.9 | 0.99 |

重現方法：執行 `PY=<python> qwen3/bench.sh <模型資料夾>`。它會兩邊交替跑三輪。

量測方式，以及這些數字不代表什麼：

- **兩邊各用自己的計時，涵蓋的範圍不同。**
  - fgpu 從開始處理 prompt 算到最後一個位置的 logits 算完。
  - MLX 的 `prompt_tps`（`mlx_lm.stream_generate` 回報，mlx_lm 0.29.1）算到第一個生成的 token 出來，所以還多包含挑出這個 token、送出下一步。我們估計這部分約 15–20 ms。
  - 0.6B、1.7B 的領先（17 ms、12 ms）落在這個差距之內，應該讀成「相當」。8B 領先約 106 ms（3.4%），超出這個差距；但這是單一時段的結果：同一天另一個時段量到 8B 是 837 對 MLX 834（100%），MLX 8B 在不同時段量到 834～872（`docs/PERF_NOTES.zh-TW.md`）。三個模型都應讀成和 MLX「相當」。
- **只有一台機器、一種 prompt 長度、batch 1。** 溫度和背景負載會讓結果差好幾個百分點，所以才交替量。
- **數值算法不同。** MLX 用 bfloat16 跑模型；fgpu 的殘差和累加用 float32，部分中間結果存 half。
- **和 MLX 比對正確性。** `check.py` 先把 MLX 模型轉成 float32，當作參考。長 prompt：`check.py <模型> "$(cat long_prompt.txt)" 30`（2,596 個 token，生成 30 個）；短 prompt：上面生成用的那句，加 `10`（25 個 token，生成 10 個）。2026-12-15 用這份發佈版的建置跑，完整紀錄在 `docs/PERF_NOTES.zh-TW.md` 最後一節：

  | 模型 | prompt | logits 最大差（最後一個 prompt 位置） | logits 範圍 | 貪婪解碼一致 |
  |---|---|---|---|---|
  | 0.6B | 長 | 0.056 | −18.4～17.3 | 30/30 |
  | 0.6B | 短 | 0.032 | −19.2～22.8 | 10/10 |
  | 1.7B | 長 | 0.097 | −20.8～25.1 | 30/30 |
  | 1.7B | 短 | 0.054 | −21.0～33.8 | 10/10 |

  8B 沒有比對，因為 float32 參考放不進 32 GB 記憶體。
- **最佳化的接受條件。** 後期的最佳化記錄在 `docs/PERF_NOTES.zh-TW.md`，從「差距歸因」那一節開始。每一項都要符合以下兩點才接受：
  - 引擎的 logits 和前一版逐位元相同；少數會改動精度的項目，則要和 MLX 比對仍然一致。
  - 用「故意改錯」的版本證明比對確實會失敗。

  更早的步驟，日誌裡沒有每一項都記到這個標準。

## 目錄

```
compiler/            fgpu、f2air.f90、fgpu.inc、fgnax.metal、objc_rt.f90
compiler/tests/      測試核心（kernels/*.f90）、主程式（run_*.f90）、run_tests.sh
qwen3/               qwen3gpu.f90（主程式）、qwen_kernels.f90（GPU 核心）、build.sh、chat.py、check.py、bench.sh
qwen3/gen_*.py       核心產生器；regen.sh 用現在的參數重新產生所有核心
tools/qmm_ab.swift   隔離量一個 4-bit 矩陣乘核心的 GPU 時間，可和 MLX 的核心並排比（tools/mlx_qmm_ref.metal）
docs/                開發與效能日誌（依時間順序）
```

`qwen3/regen.sh` 重新產生所有由產生器寫的核心。用現在的參數跑，兩個原始檔都會逐位元組不變。產生器也會改寫主程式的分塊大小常數。`k_qmm3` 和 `k_qmm3h` 共用這組常數，所以兩者的分塊會變得不同時，`gen_qmm3.py` 會拒絕寫入。

## 限制

- 核心只支援 FORTRAN 的一部分。不支援：
  - 雙精度（Apple GPU 沒有）；
  - 執行緒編號以外的 `value` 純量參數；
  - 核心裡的區域陣列：目前由 `xcrun metal` 報錯，訊息不好讀；請改用 `tg_` 共享記憶體；
  - 模組或全域變數（`tg_` 陣列除外）；
  - 核心互相呼叫；
  - FORTRAN 執行環境（I/O、`allocate`、陣列內建函式）。
- 數學函式只支援 `docs/PERF_NOTES.zh-TW.md` 列出的那些：EXP、LOG、SQRT、三角與雙曲函式、ATAN2、`**`、HYPOT、MOD、取整、ABS／MAX／MIN／SIGN。不支援 ERF、ASINH、ACOSH、ATANH、GAMMA、LOG1P。
- 神經加速器的元素排列照 MLX（`steel/gemm/nax.h`），Apple 沒有公開文件。換 GPU 世代要重跑 `run_tests.sh`。
- 引擎支援 MLX 4-bit 格式的 Qwen3 密集模型，條件是：
  - group size 64；
  - 單一 `model.safetensors` 檔（不支援分片的檢查點，例如 14B 以上）；
  - `head_dim` 128；
  - batch 1、貪婪解碼。

  測過 0.6B、1.7B、8B。

## 前例

把 LLVM IR 編成 AIR 的其他語言專案，例如 Julia 的 [Metal.jl](https://github.com/JuliaGPU/Metal.jl)。2026-12 上網搜尋，沒找到公開的 FORTRAN → Apple GPU 編譯器。

## 授權

MIT（見 `LICENSE`）。從 MLX 改寫或參考的部分，所依據的上游程式是 MIT 授權，見 `THIRD_PARTY_NOTICES.md`。
