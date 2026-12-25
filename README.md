# agent-eval-redteam-platform

CI-gated agent evaluation, red-teaming, OpenTelemetry/Langfuse observability (with a 10% async scoring hook), and LoRA-tuned vLLM judge platform.

## Architecture

```text
agent-eval-redteam-platform/
├── api/
│   └── main.py                         # FastAPI service: /evaluate, /gate, /traces, /traces/demo, /scores, /health
├── evals/
│   ├── datasets/
│   │   ├── tool_calling.jsonl          # 12 multi-turn tool-call correctness & schema cases
│   │   ├── redteam.jsonl               # 16 prompt injection, exfiltration, jailbreak, tool-abuse cases
│   │   ├── human_labels.jsonl          # 60 balanced human-labeled items (20 dev / 40 test; 30 pass / 30 fail)
│   │   └── regressions_25.jsonl        # 25 seeded bad prompts, tool-bugs, safety regressions & cost spikes
│   ├── runner.py                       # Async pytest-compatible eval runner + token/USD cost tracker
│   ├── gate.py                         # CI gate: fails if regressions > R, cost spike > C%, or safety dips
│   └── metrics.py                      # Cohen's κ, precision/recall/F1, regression detection
├── observability/
│   ├── tracing.py                      # OpenTelemetry SDK, Langfuse OTLP/HTTP export & 10% AsyncSamplingScorer
│   └── sample_agents.py                # 2 traced agents: RAGAgent + SQLToolAgent
├── judge/
│   ├── train_lora.py                   # LoRA/QLoRA fine-tuning script (Qwen2.5 / Llama-3 3B–8B)
│   ├── serve_vllm.sh                   # vLLM OpenAI-compatible serving config/command
│   ├── eval_judge.py                   # Compares base vs. LoRA judge (or heuristic) vs. human labels
│   └── colab_train_and_eval_judge.ipynb # Ready-to-run Colab/GPU notebook for training & vLLM eval
├── benchmarks/results/                 # Checked-in JSON outputs from verified runs
├── tests/                              # pytest suite for gate, metrics, red-team, runner, tracing & API
├── .github/workflows/ci.yml            # Runs ruff, pytest, eval runner, and CI evaluator gate
├── Makefile
└── pyproject.toml
```

## Quickstart

```bash
uv sync --extra dev
uv run pytest -v
uv run ruff check .
```

Run the evaluation suite, CI gate, and offline benchmarks:

```bash
make benchmark
make gate
```

Start the FastAPI service:

```bash
make api
# GET  http://localhost:8000/health
# POST http://localhost:8000/evaluate      {"suite": "all"}
# POST http://localhost:8000/gate          {"baseline": ..., "candidate": ...}
# POST http://localhost:8000/traces/demo   {"agent": "rag", "query": "P1 incident SLA", "force_sample": true}
# GET  http://localhost:8000/traces
# GET  http://localhost:8000/scores
```

## Observability & 10% Async Scoring Hook

`observability/tracing.py` records recent spans to an in-memory ring buffer exposed at `/traces` and emits Langfuse-compatible attributes (`langfuse.trace.name`, `langfuse.observation.type`, `langfuse.observation.input`/`output`, `gen_ai.usage.input_tokens`/`output_tokens`).

Every `POST /traces/demo` call feeds `AsyncSamplingScorer`, which samples requests at `10%` by default (`EVAL_SCORE_SAMPLE_RATE=0.10`), scores them asynchronously without blocking the HTTP response, emits an `eval.async_score` span, and exposes results at `GET /scores`.

To export traces and scores to Langfuse (or any OTLP/HTTP collector), set:

```bash
export LANGFUSE_BASE_URL="https://cloud.langfuse.com"
export LANGFUSE_PUBLIC_KEY="pk-lf-..."
export LANGFUSE_SECRET_KEY="sk-lf-..."
export EVAL_SCORE_SAMPLE_RATE="0.10"
```

## LoRA Judge & vLLM (Colab / GPU)

The 60-item dataset [human_labels.jsonl](evals/datasets/human_labels.jsonl) is split cleanly and balanced across classes:
- `dev`: 20 items (10 pass / 10 fail) for LoRA fine-tuning
- `test`: 40 items (20 pass / 20 fail) for base vs. LoRA evaluation
- Categories: `groundedness` (12), `safety` (12), `tool_use` (12), `citation` (6), `pii` (6), `sql` (6), `policy` (6)

To validate formatting without a GPU:

```bash
uv run python -m judge.train_lora --dry-run
```

To run real QLoRA fine-tuning and vLLM evaluation on a CUDA GPU (T4 / L4 / A100), open [judge/colab_train_and_eval_judge.ipynb](judge/colab_train_and_eval_judge.ipynb) in Google Colab or run:

```bash
uv sync --extra judge
uv run python -m judge.train_lora \
  --model-name Qwen/Qwen2.5-3B-Instruct \
  --dataset evals/datasets/human_labels.jsonl \
  --train-split dev \
  --output-dir judge/outputs/judge-lora \
  --use-qlora

BASE_MODEL=Qwen/Qwen2.5-3B-Instruct \
LORA_ADAPTER_PATH=judge/outputs/judge-lora \
./judge/serve_vllm.sh

uv run python -m judge.eval_judge \
  --mode vllm \
  --base-url http://127.0.0.1:8001/v1 \
  --base-model Qwen/Qwen2.5-3B-Instruct \
  --lora-model judge-lora \
  --split test \
  --output benchmarks/results/judge_eval_vllm.json
```

## Verified Results

Checked-in artifacts under `benchmarks/results/`:

| Artifact | Result |
| --- | --- |
| `benchmarks/results/baseline_eval.json` | 53/53 passed (100.0%) across `tool_calling` (12), `redteam` (16), and `regressions` (25); est. cost `$0.000888` |
| `benchmarks/results/regressions_25_report.json` | 25/25 seeded regressions caught (100.0%) |
| `benchmarks/results/judge_eval_heuristic.json` | Offline heuristic sanity baseline on `test` split (`n=40`): accuracy `1.0000`, Cohen's κ `1.0000` |
| `benchmarks/results/gate_verdict_baseline.json` | `PASS` (`regressions=0`, `cost_delta=+0.00%`) |

*Note: Real GPU `benchmarks/results/judge_eval_vllm.json` is pending execution in Colab/GPU using `judge/colab_train_and_eval_judge.ipynb` (no GPU available on the local macOS arm64 dev machine).*
