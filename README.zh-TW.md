<p align="center">
  <img src="docs/figures/hero-zh.svg" alt="fgpu，用 Fortran 驅動 Apple GPU。從 Fortran 經 LLVM IR 和 AIR 編譯成 Metal 程式庫。" width="100%">
</p>

<p align="center">
  <a href="README.md"><b>English</b></a> · <a href="#快速開始">開始</a> · <a href="#與-mlx-實測比較">實測</a> · <a href="#ane-與-gpu-如何分工">架構</a> · <a href="docs/guide.zh-TW.md">指南</a>
</p>

**fgpu 把 Fortran 寫的運算核心編譯成 Metal 程式庫，直接在 Apple Silicon 的 GPU 上執行。** 從 [LLVM IR 到 AIR 的翻譯器](compiler/f2air.f90)、[Qwen3 推論主程式](qwen3/qwen3gpu.f90)和 [GPU 核心](qwen3/qwen_kernels.f90)，到[原生切詞器](qwen3/tokenizer.f90)，都用 Fortran 撰寫。

在 **Apple M5、32 GB 的 MacBook Pro** 上，原生 Fortran 單模型測試生成速度為 **28.7 tok/s**，MLX 為 **28.9 tok/s**。另一組實驗用 Fortran 小模型猜字，再由 MLX 大模型驗證，六道自然語言題的整體速度達到 MLX 逐字生成的 **1.37 倍**。

## 與 MLX 實測比較

自適應樹狀解碼每次驗證三個位置。小模型對下一個字有把握，就沿同一路徑多猜一個字。兩個候選分數接近，就把兩條路徑一起交給 8B 主模型判斷。六題各跑三輪，**1,728 個輸出 token 全部與 MLX 一致**。

<picture>
  <source media="(max-width: 600px)" srcset="docs/figures/throughput-mobile-zh.svg">
  <img src="docs/figures/throughput-zh.svg" alt="六題生成速度中位數。各題自適應解碼的速度為 MLX 的 1.24 到 1.49 倍。" width="100%">
</picture>

| Qwen3-8B · 4-bit | MLX 逐字生成 | 自適應樹狀解碼 | 差異 |
|:---|---:|---:|---:|
| 生成 1,728 個 token 的總時間 | 71.95 秒 | **52.72 秒** | 省下 19.23 秒 |
| 整體吞吐量 | 24.02 tok/s | **32.78 tok/s** | **1.37 倍** |

單台 M5，batch 1，MLX 0.31.2，每題交替測量三輪，每輪生成 96 個 token。圖中是各題中位數，表中是總 token 數除以總秒數。計時包含讀取提示詞和驗證，排除模型載入、暖機、切詞及文字還原。

[六道原題](tree/run_cases.py) · [逐輪原始紀錄](tree/results/bench.jsonl) · [測量方法與對照組](tree/results/report.md)

<details>
<summary><b>原生 Fortran 什麼時候能超過兩倍？</b> 展開數數、複製與程式生成測試</summary>

原生解碼器推論時可以不用 Python 或 MLX。以下是另一組依任務選擇解碼方式的測試，同樣使用 Qwen3-8B-4bit，每題三輪，最多生成 96 個 token。

| 題目 | 原生模式 | MLX tok/s | fgpu tok/s | 倍數 |
|:---|:---|---:|---:|---:|
| 複製重複中文段落 | 前文比對 | 23.49 | 60.99 | **2.60×** |
| 逐行數數 | 0.6B 每次猜三個 | 25.35 | 60.06 | **2.37×** |
| 用 Python 寫二分搜尋 | 0.6B 每次猜三個 | 24.09 | 38.78 | **1.61×** |
| 逐行數數 | 前文比對 | 25.35 | 21.81 | **0.86×** |

表內各列的輸出都和 MLX 一致。另測解釋天空顏色時，原生 fgpu 與 MLX 的答案不同。上方六道自然語言題的自適應測試中，18 輪都未達兩倍。[原生結果與限制](results/report.md) · [原始單模型測試](docs/guide.zh-TW.md#結果apple-m52026-12-14)

</details>

## ANE 與 GPU 如何分工

在草稿階段，Apple Neural Engine（ANE）和 GPU 同時為詞表的不同區段評分。Fortran 選出兩個候選，分別往下多猜一步。等候選樹建好，MLX 才在 GPU 上用 8B 主模型一次驗證整棵樹。

<picture>
  <source media="(max-width: 600px)" srcset="docs/figures/architecture-mobile-zh.svg">
  <img src="docs/figures/architecture-zh.svg" alt="模式 6。Fortran 的 Qwen3-0.6B 草稿模型把 16,384 個詞表分數交給 ANE，135,552 個交給 GPU。Fortran 選出兩條分支，再由 MLX 8B 同批驗證五個節點。" width="100%">
</picture>

**硬體追蹤結果**　Instruments 記錄了 31 棵樹。62 次 ANE 預測中，**61 次與草稿端的 GPU 計算重疊**。圖中完整五節點模式的整體速度是 MLX 的 **0.94 倍**。上方 **1.37 倍** 的成績來自節點較少的自適應模式。

[Fortran 草稿](tree/draft.inc) · [分支選擇](tree/tree.f90) · [MLX 驗證](tree/tree_engine.py) · [硬體時間區間](tree/results/hardware.json) · [其他並行實驗](parallel/README.md)

## 快速開始

需要 Apple Silicon Mac、macOS 27.2 以上、支援 Metal 4 的 Xcode，以及 `flang` 和 `gfortran`。Qwen3 引擎需要 M5。編譯器支援的語法請見 [Fortran 限制](docs/guide.zh-TW.md#限制)。

### 編譯第一個 GPU 核心

第一個參數是從 0 開始的 GPU 執行緒編號。每條執行緒只更新 `y` 的一個元素。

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

編譯完成後，[原始檔](compiler/tests/kernels/saxpy.f90)旁會出現 `saxpy.metallib`。CPU 比對測試、內建函式與數值精度請見[編譯器指南](docs/guide.zh-TW.md)。

<details>
<summary>xcrun 找不到已掛載的 Metal 工具鏈</summary>

先確認已安裝 Xcode 的 Metal Toolchain。以下 zsh 指令只在找到一個已掛載的工具鏈時執行，不會安裝或修改系統元件。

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

### 在 M5 上執行 Qwen3

先把 [8B](https://huggingface.co/mlx-community/Qwen3-8B-4bit) 與 [0.6B](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit) 模型放入 Hugging Face 快取，再從儲存庫根目錄執行。

```zsh
./qwen3/build_m5.sh
./qwen3/run_m5 dual '為什麼雨後會出現彩虹？' 96 2
```

這兩行會啟動原生雙模型解碼器。要重現 **1.37 倍** 的實驗，請先依[樹狀解碼說明](tree/README.md)準備 Python、MLX 和本機轉換的 Core ML 模型，再執行 `./tree/run --benchmark --modes 4 3 --rounds 3 -n 96`。

[M5 建置選項](M5.md) · [效能研究紀錄](docs/PERF_NOTES.zh-TW.md) · [MIT 授權](LICENSE) · [第三方聲明](THIRD_PARTY_NOTICES.md)

本專案為實驗性研究，程式與文件使用 AI 輔助開發。所有結果均來自同一台電腦。
