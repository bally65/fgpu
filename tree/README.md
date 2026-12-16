# M5 樹狀推測解碼

這是 fgpu 的獨立實驗路徑。請先按下方「驗證與重建」準備模型及執行檔。測試機為 M5 32 GB、macOS 27.2.1、MLX 0.31.2、mlx-lm 0.29.1。主模型是 mlx-community/Qwen3-8B-4bit，草稿模型是 Qwen3-0.6B-4bit，均為 group 64。單一請求、貪婪生成、關閉思考模式。

[分支實錄](results/branches.html) · [三輪速度與逐字比對](results/report.md) · [硬體時間區間](results/hardware.json) · [檢查紀錄](results/validate.txt)

## 在此目錄執行

```zsh
./run '為什麼海邊白天常吹海風？' -n 96
./run '用三句話說明為什麼雨後有時會出現彩虹。' -n 64 --mode 6
```

預設模式 4。這兩條命令會在生成後另跑一次標準 MLX，若有不同，只顯示基準答案。查看 stderr 的 first_diff 和 fallback。這項保護會增加實際等待時間。加上 --fast 可省去獨立重跑，保留每棵樹的主模型驗證。測速不包含事後重跑，並直接比對未回退的原始輸出。任意長文與不同模型版本仍可能分歧。限制為提示與輸出合計 4096 個 token，僅驗證短題。

## 真的有哪些工作在 ANE 上？

1. draft.inc 指揮原生 Fortran 0.6B 模型在 GPU 算隱藏向量。GPU 對詞表的兩段計算分數，ANE 透過 Core ML 對另外兩段做投影。ANE 的範圍是 ID 0–8191、99000–107191，共 16,384 列。選擇這兩段是為了涵蓋常見英文字、標點及部分中文。其餘 135,552 列交給 GPU。ANE 使用從同一組 4-bit 權重展開的 FP16 資料。
2. Fortran 選出 ANE 的前兩名與 GPU 的第一名，再從三者中挑兩個不同候選。兩者至少一個來自 ANE。這個規則會漏掉 GPU 區間的第二名，沒有聲稱是全詞表精確前兩名。候選分數不直接決定答案。
3. 模式 6 的兩個兄弟節點用相同的旋轉位置編碼。k_sibling_qk 寫入不同實體 KV 列，k_sibling_attn 只讓它們讀共同前綴與自己的列。ANE 同一次呼叫讀取兩個位置，為兩條路徑各自產生下一步分數。siblings.sh 從上游 Fortran 核心產生這兩個特化核心，整個程式庫共 37 個 GPU 核心。
4. tree.f90 產生節點編號、父節點與深度。tree_engine.py 將相同深度的位置設成相同，所有節點共用一次 8B 前向驗證。每層的 Q、K、V、輸出投影與前饋層各自批次處理所有節點，注意力將兩條前綴連續排列為同一批。這不是把整個模型壓成一個 Metal 指令。GPU 驗證等本棵候選備妥才開始。
5. Fortran 的 follow 只沿 8B 選中的分支前進。猜錯、到達葉節點或遇到 EOS 時停止，回傳主模型的更正或額外 token。選到 B 會搬移 B 的 KV 至連續前綴，捨棄 A。草稿端只保留可重用的共同歷史或 A 前綴，必要時重算 B 的輸入。

編譯程式、草稿主機與核心、候選排序、樹結構和選路使用 Fortran。Core ML 呼叫透過 bridge.m。Python 負責 MLX、文字切詞、批次注意力和測試。保留 MLX 的原始 8B 權重與算子，以原版 MLX 逐字結果作為唯一輸出基準。

## 模式

| 模式 | 同批驗證的候選，另含根節點 | 用途 |
|---|---|---|
| 1 | A、B | 單層分叉 |
| 2 | A、AA、B | 只延伸 A |
| 3 | A、AA、B、BB | 依序計算兩條草稿，驗證一次 |
| 4 | A、B 或 A、AA | 兩個候選分數差小於 1 時分叉，否則延伸 A |
| 5 | A、AA、B 或 A、AA | 只在不確定時加 B |
| 6 | A、AA、B、BB | 同批計算兩條草稿，驗證一次 |
| 7 | 三個候選 | 實驗性四節點，可在第二層分支 |
| 8 | 兩或三個候選 | 實驗性動態寬度 |

模式 7、8 自動啟用額外的 Metal 投影核心，也可在其他模式指定 `--packed`。這會額外配置合併權重，增加記憶體使用量。此路徑只有 [局部測試](results/packing.jsonl)，完整效能與跨快取邊界檢核尚未完成。下方速度報告涵蓋模式 3、4、6 的原始路徑。

1.0 是此次採用的啟發式門檻，未證明是最佳值。模式 0 在計時檔代表標準 MLX。第一組計時的模式 3、4 用的是新增兄弟核心之前的執行檔；第二組以新執行檔單獨對照模式 6。兩組各自輪替測量，每題三輪，並各自重跑基準。輸入已切詞，計入 prefill、草稿運算、跨程序傳輸、取捨、快取及 GPU 同步。排除啟動、載入、模型轉換、熱機、顯示文字。六個題目的原文見 run_cases.py。速度門檻是每題每輪都到兩倍，並且每個 token 完全一致。

## 驗證與重建

```zsh
./build.sh
./export.sh
./run --benchmark --modes 4 3 --rounds 3 -n 96
./run --benchmark --modes 6 --rounds 3 -n 96
"$PY" validate.py
./trace.sh /absolute/path/to/new/trace
```

建置需要 macOS、Xcode Metal 工具、gfortran 與 flang。PY、CORE_PY 可設為 Python 3.12 執行檔絕對路徑。PY 的環境依 ../qwen3/requirements.txt 安裝，CORE_PY 用 coremltools 9.0 與 numpy。預設讀取本機 Hugging Face 快取中各一份對應的模型，或以 TARGET、DRAFT 設定模型目錄。export.sh 僅需在沒有 branches.mlmodelc 的全新目錄或更換草稿權重後重新轉換。舊的模型轉換產物請另行保留。模型權重與二進位產物未納入原始碼包。

- validate.py 以 11,264 個小型排列檢查 EOS、長度限制與分支取捨，另以 12 組真實前綴比較選中分支的 logits 和每層 K、V，並檢查模式 3 與 6 的候選一致。早期只用稀疏遮罩時曾發生分歧，結果保留在 results/sparse-mask-failure.txt。
- trace.sh 以 Instruments Core ML 模板啟動彩虹題，evidence.py 僅取 branches 的 ANE Prediction 與指定程序的 GPU Compute Command 活動。ANE 事件無程序欄位，請勿同時執行其他同名模型。原始追蹤可能包含其他程序資訊，結果目錄只保存篩選後的區間。results/nodes.json 的 ane 位元 1 代表 A 來自 ANE，位元 2 代表 B 來自 ANE。gap 是候選分差乘 1000 後取整。
- profile_steps.py 單獨記錄草稿呼叫等待時間，用來估計相同樹形下的成本限制。這是另一輪診斷，不能和三輪正式速度表混算。
