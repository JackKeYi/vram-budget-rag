# vram-budget-rag

在 4GB VRAM 限制下，手寫 RAG 系統回答 GIGABYTE AORUS MASTER 16 AM6H 的產品規格問題，支援繁體中文與英文混合提問、Streaming 串流輸出。Chunking、Retrieval、Generation 三個 RAG 核心模組皆為純 Python 手寫實作，未使用 LangChain / LlamaIndex 等高階框架。
## 專案結構

```
vram-budget-rag/
├── pyproject.toml          # uv 環境設定
├── uv.lock
├── README.md
├── data/
│   ├── raw/                 # 原始網頁 HTML
│   │   └── aorus_master_16_am6h.html
│   └── processed/           # pipeline 各階段產出（依序執行 scripts/ 後產生）
│       ├── raw_by_sku.json  # extract_specs.py 產出：三型號各自的 {類別: 值}
│       ├── records.json     # build_records.py 產出：(類別, 值, 適用型號清單)
│       ├── chunks.json      # build_chunks.py 產出：19 個 chunk 文字 + metadata
│       ├── index.npy        # build_index.py 產出：19 × 1024 embedding 向量
│       └── eval_results.json # 評測結果（TTFT/TPS + 10 題問答記錄）
├── scripts/                 # 一次性資料處理流程
│   ├── extract_specs.py
│   ├── build_records.py
│   ├── build_chunks.py
│   ├── build_index.py
│   └── test_retrieval.py
└── src/vram_budget_rag/     
    ├── __init__.py  
    ├── embedding_client.py  # 呼叫 embedding server，回傳向量
    ├── retrieval.py         # 手寫 cosine similarity 檢索
    └── generation.py        # RAG prompt 組裝 + streaming 生成 + TTFT/TPS 量測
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
sudo apt install -y git clang cmake libcurl4-openssl-dev libssl-dev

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
- **`build_index.py`** 及檢索邏輯：使用 cosine similarity，不依賴向量資料庫；19 個 chunk 規模以 numpy 向量化一次計算全部相似度。

### 6. 測試檢索與問答

```bash
uv run python3 test_retrieval.py
uv run python3 ../src/vram_budget_rag/generation.py
```

## 模型選擇理由

**生成模型：`bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF:Q4_K_M`（約 2.50GB）**

- **選擇 Qwen 模型家族**：任務硬性要求支援繁體中文與英文混合提問。Qwen 系列由中文語料佔比高的團隊訓練，中文（尤其是中英混合語境）表現顯著優於 Phi-4-mini、Llama 等以英文語料為主的同量級模型。但 Qwen 訓練語料以簡體中文為主，繁體輸出存在簡體字洩漏風險，所以後續有在 system prompt 明確要求「務必使用繁體中文，禁止使用簡體字」。
- **選擇 Instruct-2507（非思考版）而非官方原始 Qwen3-4B**：原始 Qwen3-4B 是 thinking/non-thinking 可切換的 hybrid 模型，若未每次手動加上 `/no_think`，可能吐出 `<think>` 推理過程，污染 TTFT/TPS 量測，且規格問答屬於檢索後的事實性回答任務，不需要額外推理能力。Instruct-2507 架構上就不會有思考模式，不需要仰賴使用者每次記得加特殊 token。
- **選擇 bartowski 標準 GGUF 量化（K-quant）**：確保能在目標場景（消費級筆電）上實際運作，使用跨硬體可攜的標準 GGUF 格式。

**Embedding 模型：`Qwen/Qwen3-Embedding-0.6B-GGUF:Q8_0`（約 0.64GB），強制 CPU 執行（`-ngl 0`）**

- 多語言支援涵蓋繁體中文與英文，滿足語系需求。
- **不放上 GPU**：Embedding 只在建索引與單次查詢時被呼叫，不在生成模型的 TTFT/TPS 路徑上。將其固定於 CPU，把完整 4GB VRAM 預算保留給生成模型的權重、KV cache 與 compute buffer，同時讓「檢索延遲」與「生成延遲」在評測方法論上能被清楚拆分報告，而非混在一起。


## 如何符合 4GB VRAM

**cgroup 記憶體硬限制驗證**

以 `systemd-run --scope -p MemoryMax=1G` 測試（低於模型理論需求 2.5GB+），模型仍正常啟動並運作。此結果證實 Linux cgroup 的記憶體 controller 未能攔截 CUDA 驅動程式配置的 GPU 記憶體，因此沒有採納 cgroup 作為容量驗證方法。

**Colab 真實獨立 VRAM 實測**

於 Google Colab（NVIDIA T4，15360 MiB 獨立顯存）以可攜式建置指令重新編譯 llama.cpp 並啟動相同的生成模型組合，以 `nvidia-smi --query-gpu=memory.used` 量測：

- 載入前 baseline：0 MiB
- 載入模型後：3155 MiB
- **實際佔用：3155 MiB（約 3.08GB），低於 4096 MiB（4GB）目標，餘裕 941 MiB（約 23%）**

實測確認生成模型（Qwen3-4B-Instruct-2507, Q4_K_M, `--ctx-size 4096 --parallel 1`）可於 4GB VRAM 限制內完整運作。


## 評測結果

### 定量：TTFT / TPS

10 題測試問題（涵蓋純中文、純英文、中英混合）的平均值：

- **平均 TTFT：0.082 秒**（範圍 0.068–0.096 秒）
- **平均 TPS：74.36 tokens/s**（範圍 64.99–77.14 tokens/s）


### 定性：Pipeline 行為觀察

| 測試情境 | 觀察結果 |
|---|---|
| 中文/英文/中英混合提問 | 檢索結果一致，驗證跨語言查詢的語意穩定性 |
| 未指定型號的多型號規格查詢 | 多數情況下可撈出全部三個型號並分別列出答案 |
| 規格表未涵蓋的問題（如觸控螢幕） | 正確拒答，未編造答案 |
| 明確指定型號代號查詢 | 未如預期提升檢索精確度，顯示問題根源在於 chunk 間相似度過高，而非查詢缺乏關鍵字 |


## 已知限制 / 未來改進

1. **多型號類別的 top-k 排擠問題**：同一類別下高度相似的 chunk（如三個顯示晶片變體），彼此相似度分數過於接近 top-k 截斷邊界，導致同一查詢在不同執行時機可能得到不一致的檢索結果。
2. **英文提問的語言規則遵循不穩定**：簡短事實性問題能正確以英文回答，但需列舉多筆資訊的複雜問題有較高機率仍以繁體中文回答，違反 system prompt 的語言規則。推測與答案複雜度相關，可能需要加強 prompt 指令強度或加入 few-shot 範例改善。
3. **曾觀察到單次簡體字洩漏**（「显卡」），非源自檢索內容，推測為生成階段的局部字元選擇問題。後續兩輪共 20 題完整回歸測試中未再復現，判斷為低頻率、非系統性問題。