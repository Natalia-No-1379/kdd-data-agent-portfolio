# Engineering Constraints

## Runtime Environment

| Constraint | Requirement | Design Impact |
| --- | --- | --- |
| Docker delivery | Submit a Linux/amd64 Docker image/archive. | `Dockerfile` uses `--platform=linux/amd64` and a slim Python base through `uv`. |
| No external data access | Runtime should operate on mounted benchmark input, not internet retrieval. | Agent tools only read local context files and call the configured model API. |
| Unified model API | Model endpoint is provided by environment variables. | `scripts/run_submission.sh` requires `MODEL_API_URL`, `MODEL_API_KEY`, and `MODEL_NAME`. |
| `/input` read path | Official tasks are mounted read-only at `/input`. | Submission config points dataset root to `/input`. |
| `/output` write path | Predictions must be published under `/output/task_<id>/prediction.csv`. | Entrypoint copies generated predictions from a temp run directory into `/output`. |
| Total runtime | Approximate 12-hour total limit for hidden evaluation. | Runner has board-specific global budgets and per-task soft timeouts. |
| Compute profile | 16 CPU / 64GB memory class environment. | Parallelism is controlled by `SUBMISSION_MAX_WORKERS`; Python tool calls are subprocess-isolated. |
| Private data handling | Hidden data, gold files, traces, and logs should not be published. | Public repo excludes `data/`, `artifacts/runs/`, `output/`, logs, archives, and CSV outputs. |

## Agent Design Consequences

The agent cannot rely on manual task inspection during official evaluation. It must autonomously discover files, choose tools, compute answers, and write CSVs.

Strict scoring makes output minimality a first-class product requirement. The best human explanation is often the wrong machine output if it includes redundant columns.

The model API can fail or return malformed tool calls, so the runtime needs retry logic, resilient parsing, and terminal-answer safeguards.

The runtime budget turns task routing into an engineering decision. More repair attempts can improve hard tasks but also consume budget that may be needed for later hidden tasks.
