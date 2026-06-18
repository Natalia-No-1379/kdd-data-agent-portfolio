# KDD Cup 2026 Data Agents Portfolio

This repository is a public, sanitized portfolio version of an independent KDD Cup 2026 Data Agents engineering project. It is not presented as an award-winning competition entry. The goal is to show how I built, packaged, evaluated, and reviewed a complex data-analysis LLM agent under realistic benchmark constraints.

## Project Overview

The system is a ReAct-style LLM agent for complex data analysis tasks. Each task provides a natural-language question and a context package; the agent inspects the context, calls data tools, reasons across multiple sources, and writes a structured `prediction.csv` answer for downstream evaluation.

The implementation supports:

- Natural-language task loading from `task.json`.
- Multi-source context inspection across CSV, SQLite/DB, JSON, and text documents.
- Tool calling for file previews, SQL execution, Python execution, and final CSV submission.
- Structured `prediction.csv` generation with task-level trace output.
- Dockerized execution for official-style `/input` to `/output` delivery.

## Problem Setting

The benchmark input is a directory of `task_*` folders. Each task contains `task.json` plus a `context/` data package. Context files may include CSV tables, SQLite databases, JSON files, documents, and `knowledge.md`.

The agent must automatically iterate through tasks, understand the question, inspect the available data, call tools, compute an answer, and write `/output/task_<id>/prediction.csv`.

The local public evaluator approximates the official column signature matching rule: column names and row order are not the primary signal; sorted column value signatures are matched against gold columns. Redundant columns are penalized, so adding an ID or label column "for clarity" can lower the score.

## Key Technical Challenges

| Challenge | Why It Matters | Engineering Response |
| --- | --- | --- |
| Multi-source reasoning | Answers often require joining facts across CSV, SQLite, JSON, and documents. | Context tree inspection, file previews, SQL schema inspection, and Python execution against the task context. |
| Tool calling stability | LLM tool calls can return malformed JSON or fenced code blocks. | JSON action parser with fenced-block recovery, response scanning, and string fallback for Python actions. |
| Output metric alignment | The scorer ignores names but penalizes redundant columns and malformed CSVs. | CSV writer, `answer_csv`, output validation, ID-like column narrowing, null/number normalization in evaluator. |
| Hidden-set generalization | Public demo tasks and hidden A/B boards can differ in size and distribution. | Selective consistency, semantic repair mode, board-specific timeout budgets, and failure review. |
| Controlled runtime delivery | The official runtime is offline, API-driven, Dockerized, and time-limited. | Linux/amd64 Dockerfile, env-driven model config, `/input` read path, `/output` publishing, per-task subprocess timeout. |

## System Architecture

```mermaid
flowchart LR
    A["Task Loader"] --> B["Context Inspector"]
    B --> C["Planner / ReAct Agent"]
    C --> D1["CSV Reader"]
    C --> D2["SQLite Executor"]
    C --> D3["JSON Reader"]
    C --> D4["Doc Reader"]
    C --> D5["Python Executor"]
    D1 --> C
    D2 --> C
    D3 --> C
    D4 --> C
    D5 --> C
    C --> E["Output Validator"]
    E --> F["prediction.csv Writer"]
    F --> G["Evaluation"]
```

## Implementation Highlights

- Automatic traversal of `task_*` directories through `DABenchPublicDataset`.
- Context-source discovery via `list_context`, CSV/JSON/doc previews, and SQLite schema inspection.
- Read-only SQL execution with SQLite URI `mode=ro`.
- Python execution in a child process with captured stdout/stderr and timeout handling.
- ReAct JSON action parser with fenced JSON recovery, scanned-object recovery, and `execute_python` string fallback.
- Missing-answer retry guard, task-level timeout, and runtime trace output.
- Selective consistency and semantic repair for high-risk scalar/list questions.
- Output post-processing to narrow over-wide list predictions to ID-like columns when appropriate.
- Docker/Linux amd64 packaging with `MODEL_API_URL`, `MODEL_API_KEY`, and `MODEL_NAME` read from environment variables.

## Evaluation Metrics

These numbers are split by source to avoid overstating reproducibility.

| Metric | Value | Source |
| --- | ---: | --- |
| Public benchmark task count | 50 | Verified from retained local `data/public/input` and `data/public/output` counts before sanitization. |
| Retained Docker smoke public50 avg score | 0.6698 | `artifacts/final_safety/*manifest.txt`; full run traces are not retained in this repo. |
| Retained Docker smoke valid prediction.csv | 47/50 | Same retained manifest. |
| Retained Docker smoke missing prediction count | 3/50 | Same retained manifest. |
| Retained Docker smoke malformed CSV count | 0 | Same retained manifest. |
| Historical local public avg score | approximately 0.7047 | Manual project record, not automatically reproduced from retained logs. |
| Historical local valid prediction.csv | 46/50 | Manual project record, not automatically reproduced from retained logs. |
| Historical local perfect tasks | approximately 34/50 | Manual project record, not automatically reproduced from retained logs. |
| Historical p50 / p90 / max runtime | approximately 44.63s / 114.63s / 210.02s | Manual project record, not automatically reproduced from retained logs. |
| Tool parse error / SQL error / Python error counts | not available | Full traces were excluded from the public repo. |
| Official hidden A-board / B-board / Phase-1 score | 0.3333 / 0.4222 / 0.4088 | Manual competition record, not automatically reproduced from current logs. |
| Official rank | #155 | Manual competition record, not automatically reproduced from current logs. |

## Failure Analysis

The main failure modes were dtype mismatch, semantic drift, SQL filter mistakes, missing predictions, over-redundant columns, long-context omission, tool-call JSON parsing failures, timeout pressure, and public-to-hidden distribution shift. See [docs/failure_analysis.md](docs/failure_analysis.md) for a structured review.

## What I Would Improve Next

- Automated failure taxonomy from trace and prediction artifacts.
- Multi-strategy routing by task type and data-source profile.
- Task difficulty classifier before selecting agent budget and tools.
- Stronger output verifier aligned to column signature matching.
- SQL self-check and query-plan sanity checks.
- Semantic repair guard for target-vs-parent entity ambiguity.
- Long-document retrieval memory for multi-file contexts.
- Synthetic benchmark generation for hidden-set generalization.
- Trace-level evaluation dashboard for errors, runtime, and score deltas.

## Repository Map

| Path | Purpose |
| --- | --- |
| `src/data_agent_baseline/` | Core agent, tools, dataset loader, runtime, and benchmark runner. |
| `configs/example.yaml` | Public placeholder config without secrets. |
| `configs/.env.example` | Environment variables expected by the Docker entrypoint. |
| `scripts/run_public_benchmark.sh` | Local benchmark runner wrapper. |
| `scripts/validate_outputs.py` | Prediction CSV structural validator. |
| `scripts/summarize_run_metrics.py` | Local public scoring and metrics summarizer when gold files are available locally. |
| `docs/` | Architecture, evaluation, constraints, failure analysis, and resume material. |

## Safety Note

This portfolio repo intentionally excludes API keys, local model endpoints, `.env` files, official hidden data, gold files, prediction outputs, traces, logs, Docker archives, and full benchmark datasets.
