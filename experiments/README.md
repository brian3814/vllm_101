# experiments

學習與實驗用的程式碼（M1–M2）。這個 workspace member 依賴 vLLM（含 CUDA 版 PyTorch），只在本機 GPU 環境安裝；
CI 不安裝它，所以 `experiments/tests` 在 CI 會被略過。

> `~/.bashrc` 載入的 ROS 會設定 `PYTHONPATH`。直接執行 `uv run` 前先 `unset PYTHONPATH`（`make` 會自動處理）。

## M1：LLM 推論基礎

結果和解讀在 [`docs/reports/m1-basics.md`](../docs/reports/m1-basics.md)。

| 檔案 | 內容 | 執行 |
|---|---|---|
| `../tools/src/llm_tools/mem.py` | `llm-mem`：參數量、權重、KV/token、最大併發 | `uv run --no-sync llm-mem Qwen/Qwen3-8B-AWQ` |
| `basics/sampling.py` | greedy、temperature、top-k、top-p、repetition penalty | `uv run --no-sync python experiments/basics/sampling.py` |
| `basics/generate_loop.py` | 手寫 generate loop：不用 cache 和使用 KV cache 對照 | `uv run --no-sync python experiments/basics/generate_loop.py` |

建議閱讀順序：`mem.py`（公式）→ `sampling.py`（tensor 操作）→ `generate_loop.py`（prefill / decode）。
每個函式的 docstring 和註解都會解釋「為什麼」。
