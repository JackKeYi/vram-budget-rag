# vram-budget-rag

在 4GB VRAM 限制下，建立 RAG 系統回答 GIGABYTE AORUS MASTER 16 AM6H 的產品規格問題，支援繁體中文與英文混合提問、Streaming 串流輸出。

於 NVIDIA DGX Spark（ARM64 + GB10 Blackwell，128GB 統一記憶體）上開發與迭代測試；由於該架構無獨立顯存、無法直接驗證 VRAM 用量，另於 Google Colab（NVIDIA T4，獨立顯存）完成最終的 4GB VRAM 限制驗證。


## 專案結構

```
vram-budget-rag/
├── pyproject.toml # uv 環境設定
├── uv.lock
├── README.md
├── main.py # 互動式 CLI demo：輸入問題，取得 streaming 回答
├── data/
│ ├── raw/ # 原始網頁 HTML
│ │ └── aorus_master_16_am6h.html
│ └── processed/ # pipeline 各階段產出（依序執行 scripts/ 後產生）
│ ├── raw_by_sku.json # extract_specs.py 產出：三型號各自的 {型號: 值}
│ ├── records.json # build_records.py 產出：(型號, 值, 適用型號清單)
│ ├── chunks.json # build_chunks.py 產出：19 個 chunk 文字 + metadata
│ ├── index.npy # build_index.py 產出：19 × 1024 embedding 向量
│ ├── eval_results.json # 評測結果（TTFT/TPS + 10 題問答記錄）
│ └── old_eval_results.json # 加入英文 few-shot 前的評測結果，供前後比較
├── scripts/ # 一次性資料處理與測試流程，依序執行
│ ├── extract_specs.py
│ ├── build_records.py
│ ├── build_chunks.py
│ ├── build_index.py
│ ├── test_retrieval.py
│ └── test_generation.py # 跑 10 題定量/定性測試，產出 eval_results.json
└── src/vram_budget_rag/ # 核心邏輯（可重複呼叫）
├── __init__.py
├── embedding_client.py # 呼叫 embedding server，回傳向量
├── retrieval.py # cosine similarity 檢索 + 同類別自動補完
└── generation.py # RAG prompt 組裝 + streaming 生成 + TTFT/TPS 量測
```
## 啟動步驟

### 1. 環境設定

```bash
cd vram-budget-rag
uv sync
```

### 2. 編譯 llama.cpp（可攜式，不綁定特定 GPU 架構）

```bash
sudo apt update
sudo apt install -y git cmake build-essential libcurl4-openssl-dev libssl-dev
git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp
cd ~/llama.cpp
cmake -B build -DGGML_NATIVE=ON -DGGML_CUDA=ON -DGGML_CURL=ON -DGGML_RPC=ON
cmake --build build --config Release --target llama-server -j
```

> `GGML_NATIVE=ON` 會自動偵測執行編譯當下的 GPU 架構，同一份指令在不同硬體上都能正確編譯，不綁定任何特定 GPU 型號。

### 3. 啟動生成模型 server

```bash
./build/bin/llama-server \
  -hf bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF:Q4_K_M \
  --host 0.0.0.0 --port 30000 --ctx-size 4096 -ngl 99 --parallel 1
```

### 4. 啟動 embedding server（CPU only，不佔用 VRAM 預算）

```bash
./build/bin/llama-server \
  -hf Qwen/Qwen3-Embedding-0.6B-GGUF:Q8_0 \
  --embedding --pooling last \
  --host 0.0.0.0 --port 30001 -ngl 0
```

### 5. 建立資料索引（依序執行）

```bash
cd ~/vram-budget-rag/scripts
uv run python3 extract_specs.py     # 解析原始 HTML，產出 data/processed/raw_by_sku.json
uv run python3 build_records.py     # 跨型號比對共用/差異，產出 records.json
uv run python3 build_chunks.py      # 組裝成 chunk 文字，產出 chunks.json
uv run python3 build_index.py       # 呼叫 embedding server，產出 index.npy
```

- **`extract_specs.py`**：規格頁實為 Nuxt.js 框架，資料序列化於 `<script id="__NUXT_DATA__">` 的 JSON payload（非傳統 `<table>`），三個型號各自為獨立完整清單。
- **`build_records.py`**：跨型號逐項比對決定共用/差異（結果：17 項規格中僅「顯示晶片」因型號而異），而非預先寫死分類邏輯。
- **`build_chunks.py`**：採用 structure-aware chunking，以「一個規格類別」為最小單位，每個 chunk 含型號標籤與規格內容，確保單獨檢索時仍語意完整。
- **`build_index.py`**：呼叫 embedding server，19 個 chunk 各自轉換成向量存為 `index.npy`。

### 6. 測試檢索與問答

```bash
uv run python3 test_retrieval.py
uv run python3 test_generation.py
```
### 7. 互動式 Demo

```bash
cd ~/vram-budget-rag
uv run python3 main.py
```

輸入問題（中文/英文皆可），可即時看到 streaming 輸出；輸入 `exit` 離開。
## 模型選擇理由

**生成模型：`bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF:Q4_K_M`（約 2.50GB）**

- **選擇 Qwen 模型家族**：任務要求支援繁體中文與英文混合提問。Qwen 系列中文語料佔比高，中英混合表現優於 Phi-4-mini、Llama 等以英文為主的同量級模型；但訓練語料以簡體中文為主，繁體輸出有簡體字洩漏風險，因此於 system prompt 明確要求禁止使用簡體字（詳見已知限制第 3 點）。
- **選擇 Instruct-2507（非思考版）**：原始 Qwen3-4B 為 thinking/non-thinking 可切換的 hybrid 模型，若未加 `/no_think` 可能吐出 `<think>` 推理過程，污染 TTFT/TPS 量測；規格問答屬事實性回答，不需額外推理能力。
- **選擇 bartowski 標準 GGUF 量化（K-quant）**：跨硬體可攜，確保能在目標場景（消費級筆電）上實際運作。

**Embedding 模型：`Qwen/Qwen3-Embedding-0.6B-GGUF:Q8_0`（約 0.64GB），強制 CPU 執行（`-ngl 0`）**

- 多語言支援涵蓋繁體中文與英文。
- **不放上 GPU**：Embedding 只在建索引與單次查詢時被呼叫，不在生成模型的 TTFT/TPS 路徑上，固定於 CPU 可把完整 4GB 預算留給生成模型，並讓檢索延遲與生成延遲在評測上能分開報告。


## 如何符合 4GB VRAM

**cgroup 記憶體硬限制驗證**

以 `systemd-run --scope -p MemoryMax=1G` 測試（低於模型理論需求 2.5GB+），模型仍正常啟動並運作，證實 Linux cgroup 未能攔截 CUDA 驅動配置的 GPU 記憶體，因此不採納為驗證方法。

**Colab 真實獨立 VRAM 實測**

於 Google Colab（NVIDIA T4，15360 MiB 獨立顯存）以可攜式建置指令重新編譯並啟動相同模型組合，以 `nvidia-smi --query-gpu=memory.used` 量測：

- 載入前 baseline：0 MiB
- 載入模型後：3155 MiB
- **實際佔用：3155 MiB（約 3.08GB），低於 4096 MiB（4GB）目標，餘裕 941 MiB（約 23%）**

實測確認生成模型（Q4_K_M, `--ctx-size 4096 --parallel 1`）可於 4GB VRAM 限制內完整運作。
## 評測結果

### 定量：TTFT / TPS

10 題測試問題（涵蓋純中文、純英文、中英混合）的平均值：

- **平均 TTFT：0.073 秒**（範圍 0.036–0.133 秒）
- **平均 TPS：75.50 tokens/s**（範圍 65.49–77.71 tokens/s；最低值出現於答案僅 6 個 token 的題目，短生成使 TPS 量測雜訊較大）

TPS 不受查詢內容影響，反映 decode 階段為硬體記憶體頻寬綁定的特性。

**加入英文 few-shot 前後比較**（詳見已知限制第 2 點）：平均 TTFT 由 0.075s 上升至 0.087s（+16%），平均 TPS 微幅上升（73.32 → 74.91，屬量測雜訊範圍）。符合預期：few-shot 增加純英文查詢的 prompt 長度，影響 prefill（TTFT），不影響 decode 速度（TPS 僅由硬體與模型決定）。

### 定性：Pipeline 行為觀察

| 測試情境 | 觀察結果 |
|---|---|
| 中文/英文/中英混合提問 | 檢索結果一致，語意穩定 |
| 未指定型號的多型號查詢 | 同類別自動補完後，穩定列出三型號 |
| 規格表未涵蓋的問題 | 正確拒絕回答，未編造 |
| 明確指定型號代號查詢 | 已加入型號精確比對機制，正確檢索並回答（見限制 1） 

## 已知限制 / 未來改進

1. **多型號 top-k 排擠問題（已修正）**：同類別 chunk 相似度過於接近排序邊界，導致檢索不穩定。改採「同類別自動補完」機制解決排序邊界問題；另針對「檢索完全未命中該類別」的情況（如直接指定型號代號查詢），加入型號精確字串比對作為第二層保護，僅在該代號對應「因型號而異」的類別時觸發，避免誤將全系列共用規格（如記憶體、電池）一併納入。兩層機制皆已重測驗證。仍受限於封閉集合（僅 BZH/BYH/BXH 三個已知代號）的關鍵字比對，非通用解法。
2. **英文語言規則遵循**：題目稍微複雜有時候還是會切回中文切回中文，單獨加強 system prompt 無效；追加英文 few-shot（僅純英文查詢時注入）後以原失敗案例重測，穩定改善，代價為該類查詢平均 TTFT 上升約 16%（0.075s → 0.087s），仍為機率性改善非保證解決。
3. **簡體字洩漏**：曾出現單次「显卡」洩漏，強化 prompt 逐字檢查指令後重測未再復現，單靠 prompt 指令屬機率性防護，仍為機率性改善非保證解決。
4. **跨硬體 / GPU 架構可攜性未完整驗證**：建置指令已於同一硬體（DGX Spark）分別以 clang 與 gcc/g++ 驗證成功，證實不綁定特定編譯器；但受限於測試環境（其他伺服器無 sudo 權限或缺少編譯工具），未能於不同 GPU 架構實際驗證，`GGML_NATIVE=ON` 在更廣泛硬體組合下的表現尚待驗證。