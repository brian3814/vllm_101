# M1 報告：LLM 推論基礎與記憶體估算

環境：RTX 5070 12 GB（WSL2）、PyTorch 2.14 + CUDA 13.0、transformers 5.25、vLLM 0.35.0。

## 1. KV cache 公式驗證

每個 token 的 KV bytes = `2（K 和 V）× 層數 × KV heads × head_dim × bytes`

| 驗證方式 | Qwen3-0.6B（28 層、8 KV heads、head_dim 128、bf16） |
|---|---|
| 公式 | 2 × 28 × 8 × 128 × 2 = **114,688 bytes = 112 KiB** |
| HF `DynamicCache` 實測（`generate_loop.py`） | 28 層 × K,V 形狀 `(1, 8, 1534, 128)` bf16 = 167.8 MiB / 1534 token = **112.0 KiB/token** |
| vLLM 啟動 log（`--gpu-memory-utilization 0.5`） | 3.94 GiB 可以放 **36,864 token** |
| `llm-mem --gpu-mem 11.94 --util 0.5` | **36,136 token**（誤差 −2.0%） |

**為什麼是 KV heads 而不是 attention heads：** GQA 讓多個 query head 共用同一組 K/V，所以只需要存 KV heads。
Qwen3-8B 有 32 個 query head、8 個 KV head，KV cache 只有傳統 multi-head attention 的 1/4。
Llama-2-7B 沒有 GQA，每個 token 要 512 KiB，是 Qwen3-8B（144 KiB）的 3.6 倍。
KV cache 決定能同時服務多少請求，這就是 GQA 成為標準的原因。

## 2. 有沒有 KV cache 的差別

![per-token latency](img/m1_kv_cache_latency.png)

Qwen3-0.6B，prompt 535 token，生成 1000 token（忽略 EOS）：

| | 第一步 | decode 中位數 | 總時間 |
|---|---|---|---|
| 不用 cache | 19 ms | 35.5 ms（從 19 ms 線性爬升到 43 ms） | 35.6 s |
| KV cache | 20 ms | 21.1 ms（持平） | 22.8 s |

- **不用 cache：** 每一步都把整段序列重新跑一次 transformer，所以每步成本隨長度增加，總工作量是 O(n²)。
- **KV cache：** 第一步（prefill）處理整段 prompt；之後每步（decode）只輸入一個新 token，attention 直接讀取快取的 K/V。
- **出乎意料的地方：** 用了 cache 的 decode 每步還要 21 ms。理論上限是「讀一遍權重」：1.2 GB ÷ 672 GB/s ≈ 1.8 ms。
  慢 10 倍的時間都花在 Python 和逐一發送 CUDA kernel（28 層 × 每層十幾個 kernel）的額外開銷上。
  **vLLM 用 CUDA graphs 把整個 decode step 錄成一次呼叫，消除的就是這段開銷**（M2 用 `--enforce-eager` 對照）。
- **數值上的小插曲：** 長 prompt 下，不用 cache 的版本在幾十個 token 後可能和 `model.generate` 不一致。
  這不是程式錯誤：矩陣形狀不同時，bf16 的捨入誤差也不同，兩個分數幾乎相同的 token 之間的 argmax 就可能翻轉。

**踩到的坑：** 一開始不用 cache 的 loop 在第 377 步 CUDA OOM。實際使用的記憶體只有 1.3 GiB，但 PyTorch 的 caching allocator
reserved 了 18 GiB：每一步的張量形狀都比上一步大一點，舊的區塊剛好都不夠大、無法重用，只能一直配置新區塊。
WSL 允許 GPU 記憶體溢出到系統 RAM，所以撐了很久才失敗。解法是設定 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`，
並且只計算最後一個位置的 logits（`logits_to_keep=1`）。vLLM 避開這類問題的方式是：KV cache 預先配置成固定大小的 block，
batch 形狀也固定下來給 CUDA graphs 使用。

## 3. Sampling

`sampling.py` 的 demo，prompt「The capital of France is」：

| 設定 | 保留的 token 數 | ' Paris' 的機率 |
|---|---|---|
| 原始（T=1.0） | 151,936 | 0.63 |
| T=0.3 | 151,934 | 1.00 |
| T=1.5 | 151,936 | 0.14 |
| top_k=5 | 5 | 0.88 |
| top_p=0.9 | 44 | 0.70 |

- **temperature** 不改變排名，只改變分布的尖銳程度。T→0 等於 greedy，T 越大越接近均勻分布。
- **top-k** 固定保留 k 個，不管模型有多確定。**top-p** 會隨模型的信心調整：這裡模型很確定，所以 44 個 token 就累積到 90%。
- 順序是 penalty → temperature → top-k → top-p → softmax → 抽樣。temperature 要先做，因為它會改變 top-p 看到的機率。
- **repetition penalty** 對正的 logit 用除、負的用乘。如果一律用除，負的 logit 反而會變大，讓重複的 token 更容易出現。

## 4. `llm-mem`：PLAN.md 3.1 表格的模型

條件：RTX 5070（11.94 GiB）、`--gpu-memory-utilization 0.9`、overhead 1 GiB、KV cache bf16、每個請求 4096 token。

| 模型 | 參數 | 權重 | KV/token | 最大 KV token | 4k 併發 |
|---|---|---|---|---|---|
| Qwen3-0.6B | 0.60 B | 1.11 GiB | 112 KiB | 80,850 | 19 |
| Llama-3.2-1B | 1.24 B | 2.30 GiB | **32 KiB** | 243,928 | 59 |
| Qwen3-1.7B | 1.72 B | 3.20 GiB | 112 KiB | 61,240 | 14 |
| Llama-3.2-3B | 3.21 B | 5.98 GiB | 112 KiB | 35,218 | 8 |
| Qwen3-4B-FP8 | 4.02 B | 4.83 GiB（checkpoint） | 144 KiB | 35,762 | 8 |
| Qwen3-4B bf16 | 4.02 B | 7.49 GiB | 144 KiB | 16,409 | 4 |
| Gemma-3-4B ⚠️ | 4.55 B | 8.48 GiB | 136 KiB | 9,780 | 2 |
| **Qwen3-8B-AWQ** | 8.19 B | 5.68 GiB（checkpoint） | 144 KiB | **29,596** | **7** |
| Llama-3.1-8B-AWQ | 8.03 B | 5.33 GiB（checkpoint） | 128 KiB | 36,139 | 8 |
| Mistral-Nemo-12B-AWQ | 12.25 B | 7.78 GiB（checkpoint） | 160 KiB | 12,902 | 3 |
| Qwen3-8B bf16 | 8.19 B | 15.26 GiB | 144 KiB | **放不下** | 0 |

Llama 和 Gemma 是 gated 模型，所以用內容相同的非 gated 鏡像（`unsloth/...`）讀取 config。

**觀察：**
- **量化模型不能用「參數 × 0.5 byte」估算。** Qwen3-8B-AWQ 用公式算是 3.81 GiB，實際是 5.68 GiB：AWQ 只量化 transformer block 裡的
  linear 層，embedding 和 lm_head 留在 fp16（2 × 151,936 × 4,096 × 2 bytes = 2.5 GB，佔了檔案的四成多），另外還有每 128 個權重一組的 scale。
  所以 `llm-mem` 遇到量化模型時，會改讀 checkpoint 的實際大小。
- **Llama-3.2-1B 每個 token 只要 32 KiB：** 16 層、8 KV heads、head_dim 64。同樣的 VRAM 能放 Qwen3-0.6B 三倍的 token。
  KV 大小由架構決定，參數量只是其中一個因素。
- **小模型的 embedding 佔比很高：** Qwen3-0.6B 有 1/4 的參數（155.6M）是 embedding，這是 152k 大詞彙表的代價。
- ⚠️ **Gemma-3 的估算偏保守：** 它每 6 層裡有 5 層是 sliding window（只看最近 1024 個 token），實際的 KV 用量少很多；
  權重也沒算進 vision tower。`llm-mem` 只處理標準的 dense decoder 架構。
- PLAN.md 3.1 說 Qwen3-8B-AWQ 約可容納 2.5 萬 token，這裡算出 29,596。差距來自 overhead 和桌面佔用的假設，M2 用 vLLM 的啟動 log 來確認。
