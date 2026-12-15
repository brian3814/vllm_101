# vllm_101：用 vLLM 在 Kubernetes (AKS) 上打造 LLM Serving 平台

一個長期的學習專案：先在本機用實驗看懂 vLLM 的運作原理，再逐步做調校與 benchmark、容器化、
部署到 AKS、加入監控與自動擴縮，最後在前面加一層 AI gateway。每個里程碑結束時系統都可以執行，並打上 git tag。

## 目標架構

```
            Chat UI / openai SDK / bench
                        │  OpenAI 相容 API（貫穿整個專案的唯一合約）
                        ▼
   ┌────────────────────────────────────────────┐
   │ gateway：API key、token 限流、計量、路由、fallback │
   └───────────────┬────────────────────────────┘
          ┌────────┴──────────────┐
          ▼                       ▼
   ┌──────────────────┐   ┌──────────────────┐
   │ vLLM「quality」  │   │ vLLM「fast」     │   ← 同一個 Helm chart，不同 values
   │ Qwen3-8B-AWQ     │   │ Qwen3-1.7B       │
   └────────┬─────────┘   └────────┬─────────┘
            └──────── /metrics ────┴──────► Prometheus ─► Grafana / Alerts
                                                │
                         KEDA ◄─────────────────┘  依 num_requests_waiting 擴縮

   基礎設施：Terraform → AKS（system pool + T4 GPU pool）、ACR、Blob（權重）、Key Vault
```

## 進度

| 里程碑 | 內容 | 狀態 |
|---|---|---|
| M0 | 專案骨架、CI、環境檢查 | ✅ `v0.0.1` |
| M1 | LLM 基礎、`llm-mem` 記憶體估算工具 | ✅ `v0.1.0` |
| M2 | 用實驗看懂 vLLM、精讀 nano-vllm | |
| M3 | vLLM 調校、benchmark 系統、chat UI | |
| M4 | 容器化、本機 compose 整套環境 | |
| M5 | Terraform 建 AKS + GPU pool | |
| M6 | Helm 部署到 AKS、多模型 | |
| M7 | 可觀測性、SLO、容量報告 | |
| M8 | KEDA 自動擴縮、冷啟動、Spot | |
| M9 | AI gateway | |
| M10 | CI/CD + GitOps（v1.0.0） | |

## 快速開始

需求：WSL2 Ubuntu、NVIDIA GPU（driver 由 Windows 提供）、[uv](https://docs.astral.sh/uv/)、Docker + NVIDIA Container Toolkit。

```bash
make setup    # 安裝全部（含 vLLM + CUDA 版 PyTorch）和 git hooks
make verify   # 檢查 GPU、torch、vLLM、docker GPU、CLI 工具
make smoke    # 用 Qwen3-0.6B 啟動 vLLM，送一個 chat 請求後關閉
make test     # 單元測試
make lint     # ruff 檢查
make help     # 所有指令
```

## Repo 結構

```
tools/          llm-verify（環境檢查）、llm-mem（記憶體估算）
experiments/    學習與實驗：手寫 generate、sampling、vLLM 機制實驗（見 experiments/README.md）
.github/        CI：lint + 單元測試（CPU，不安裝 vLLM）
docs/reports/   實驗報告（M1：docs/reports/m1-basics.md）
```

之後會陸續加入 `bench/`、`ui/`、`gateway/`、`deploy/`（docker、compose、terraform、helm）和 `docs/` 的 ADR、runbook。
