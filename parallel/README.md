# M5 上的 ANE 與 GPU 並行推論

2026-12-16，Apple M5 32 GB，macOS 27.2.1。基準採 MLX 0.31.2、mlx-lm 0.29.1、Qwen3-8B-4bit、單一請求、關閉思考模式、貪婪解碼。保留原有 fgpu 啟動器與原生版本。這個實驗為了對齊 MLX 的逐字結果，由 MLX 8B 決定輸出，使用 Python、Fortran、Objective-C、Core ML 和 Metal。

[硬體時間軸](results/timeline.html) · [數據總表](results/report.md) · [題目與基準程式](run.py)

## 直接試用

在此目錄用終端機執行。請先依「重建」準備本機模型與執行檔，推論預設離線。第一次啟動需載入模型。每條命令接受一個問題。

```zsh
./run_split '為什麼海邊白天常吹海風？' -n 96 --check
./run '為什麼海邊白天常吹海風？' -n 96 --check
```

加上 --check 會另跑一次標準 MLX，發生分歧時只顯示基準答案。回報的 tps 不包含這次重跑，first_diff 為 null 表示相同。未加 --check 時只做推測解碼內建的逐位置驗證，不能對任意提示、模型版本與長度保證逐字相同。兩者均限制整體長度為 4096 個 token，結果只涵蓋本次測試的短提示。實測用 -k 2，每次提出兩個候選。

## 兩條路徑

### run_split　Fortran 草稿模型的詞表分工

MLX 8B 驗證，fgpu 0.6B 出草稿。單位置草稿步驟將最終向量交給兩個裝置。Fortran 先送出 Metal 指令處理編號 4096 到 151935，再呼叫 Core ML 處理 0 到 4095。等兩邊完成後比較分數，相等時保留較小 ID。多位置補快取走原來 GPU 路徑。前 4096 列從草稿模型的 4-bit 權重展開為 FP16。轉換誤差只影響草稿，主模型仍確認每一個接受的 token。

build_head.sh 依現有 qwen3gpu.f90 建立獨立的 split 執行檔，插入 head.inc。原 qwen3gpu 和 dual 仍可獨立運作。--control 的 unsplit 對照使用同一版本的原生 fgpu 草稿 worker，全詞表交給 GPU。split 和 unsplit 的比較才是詞表分工本身的效果。

### run　DFlash 的特徵投影分工

依 [DFlash 論文](https://arxiv.org/abs/2602.06036) 與 [Qwen3-8B 草稿模型](https://huggingface.co/z-lab/Qwen3-8B-DFlash-b16) 實作。驗證器使用相同 MLX 模型的原有層和 LM head，並保留提示詞最後一個 token 獨立運算的切法。取得第 2、10、18、26、34 層輸出。先在第 10 層送出前兩組特徵，讀回後立即提交餘下 26 層和 logits 給 GPU，同一時間透過 Fortran 整理資料並呼叫 Core ML，計算前兩組特徵的投影。GPU 處理剩餘三組投影，合併後輸入五層 DFlash 草稿網路。最初長段提示詞使用 GPU，從最後一個提示 token 開始並行。Core ML 分支只計算草稿的部分特徵，沒有在 ANE 上執行整個 8B。

Fortran 的 commit_count 決定只提交連續命中的前綴，再加一個主模型更正或額外 token。提前停止時包含 EOS。草稿的非因果佔位符不進入下輪快取，驗證器也會剔除猜錯之後的 KV。test_commit.py 共測 199,290 個小詞表組合。

## 如何判讀

- 硬體追蹤取自 Xcode Instruments Core ML 模板。overlap.py 只取指定模型的 ANE Prediction、Active 狀態和該 Python 程序的 Metal Compute Command。先合併 GPU 區間再求交集。排除模型載入。這是獨立的 64-token 彩虹題追蹤，並未在計時跑分時開啟 Instruments。
- 同一題另以 serial 模式讓 GPU 先做完再執行同一個 Core ML 投影。gpu 模式則用 4-bit GPU 投影，精度略有不同。只有 serial 和 ane 能直接隔離排程差異。這些對照另用兩題、每題 64 token、三輪。請勿把硬體重疊比例當成模型的整體速度提升。
- 基準為同一個 MLX 模型的 generate_step。題目包含科普、書信、小說、建議、概念解釋與利弊分析。兩個主實驗各自重跑基準，不跨時段相除。每題三輪，輪替執行順序，先暖機，每次都從空 KV 快取開始。計時包含提示詞處理、驗證、草稿、回退及同步。排除載入權重、首次編譯、輸入切詞與字串解碼。每次上限 96 token。
- 穩定兩倍的判準是每題每輪逐 token 相同，且每輪速度至少是同輪標準 MLX 的兩倍。結果表保留低於基準的組合。每次驗證平均推進量是扣掉首字後的生成數除以驗證次數；若每步需要的時間比逐字版多，僅推進兩個字仍然不足。
- bench.jsonl 為 DFlash，head.jsonl 為詞表分工，ablation.jsonl 為排程對照。first_diff 是第一個不同 token 的位置，從 1 開始。每輪另外保存 token ID 序列 SHA-256。未評估多輪對話、採樣、長篇品質或耗電。

## 重建

建議使用 Python 3.12。可指定 PY 與 CORE_PY 為兩個環境的 Python 絕對路徑。前者依 ../qwen3/requirements.txt 安裝。後者安裝 coremltools==9.0 與 numpy==2.5.5。使用原 fgpu 的編譯工具鏈。TARGET 和 DRAFT 分別指向本機 mlx-community/Qwen3-8B-4bit 與 Qwen3-0.6B-4bit 目錄。若預設 Hugging Face 快取各只有一份可省略。

```zsh
./setup.sh --head-only
# 若要 DFlash，再執行下行。需要約 2.10 GB 模型下載
./setup.sh
./run_split --benchmark --rounds 3 --control -n 96 -k 2
./run --benchmark --rounds 3 -n 96 -k 2
./run --benchmark --rounds 3 --cases science explain --ablation -n 64 -k 2
./trace.sh /path/to/new/parallel ane 2
./trace.sh /path/to/new/serial serial 2
```

weights.py 固定模型版本與 SHA-256，只使用 safetensors 資料，不載入遠端 Python。模型的前兩組投影為 FP16，其他草稿線性層從 BF16 在載入時轉至 4-bit。更換模型須重新匯出相符的 Core ML 模型。程序內的 Core ML 輸入緩衝區只支援單一請求。追蹤原始檔可能包含其他程序的資訊，分享前請先篩選。

## 詞表分工追蹤與除錯

用 record_head.py 記下固定科普題的 worker 請求，再由 trace_head.sh 重放同樣的資料。這個追蹤只量草稿 worker，不含 8B 主模型。Instruments 的 ANE 紀錄沒有程序欄位，單獨執行，不要同時執行相同名稱的 Core ML 模型。重放時應比較 .expected 的 token 與 .out 去除開頭 READY 的 token，並確認 ANE 次數和單位置請求數相符。

```zsh
"$PY" record_head.py /path/to/new/head-run
./trace_head.sh /path/to/new/head-run
```

初次測量後發現 Fortran 結束時有浮點旗標。分段重放定位為載入 Core ML 模型可能留下除零旗標，及有限且極小的輸入轉為 FP16 時的下溢。head.m 已加上範圍與有限值檢查，且只在載入成功和轉型的範圍內清理新產生的相應旗標。修改後重跑詞表分工 worker，所有回傳值一致，另跑 32 token 的海風題比對。計時表保留修改前的整組測量，未重跑全套。

來源包不包含執行檔、Core ML 編譯產物、原始 Instruments 系統追蹤或權重。results 內有已篩選的硬體區間與所有計時。DFlash 權重約 2.10 GB，僅供本機試驗使用。不要將權重加入 Git。
