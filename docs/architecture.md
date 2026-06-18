# Architecture

## Module Map

| Module | Responsibility |
| --- | --- |
| `src/data_agent_baseline/benchmark/dataset.py` | Discovers `task_*` directories and loads `task.json` records. |
| `src/data_agent_baseline/benchmark/schema.py` | Defines task and answer table data structures. |
| `src/data_agent_baseline/agents/react.py` | Runs the ReAct loop and parses model JSON actions. |
| `src/data_agent_baseline/agents/model.py` | Wraps an OpenAI-compatible chat-completions API. |
| `src/data_agent_baseline/agents/prompt.py` | Builds system, task, and observation prompts. |
| `src/data_agent_baseline/tools/registry.py` | Registers tools and validates terminal answer payloads. |
| `src/data_agent_baseline/tools/filesystem.py` | Lists context files and previews CSV, JSON, and document assets. |
| `src/data_agent_baseline/tools/sqlite.py` | Inspects schemas and executes read-only SQL. |
| `src/data_agent_baseline/tools/python_exec.py` | Executes Python in a child process with captured streams and timeout. |
| `src/data_agent_baseline/run/runner.py` | Orchestrates task retries, timeouts, candidate selection, traces, and predictions. |
| `scripts/run_submission.sh` | Docker entrypoint that builds runtime config from environment variables. |

## Data Flow

```mermaid
flowchart TD
    A["task_*/task.json"] --> B["DABenchPublicDataset"]
    A2["task_*/context/*"] --> B
    B --> C["run_benchmark"]
    C --> D["run_single_task"]
    D --> E["ReActAgent"]
    E --> F["ToolRegistry"]
    F --> G1["list_context / read_csv / read_json / read_doc"]
    F --> G2["inspect_sqlite_schema / execute_context_sql"]
    F --> G3["execute_python"]
    G1 --> E
    G2 --> E
    G3 --> E
    E --> H["answer / answer_csv"]
    H --> I["prediction.csv"]
    D --> J["trace.json"]
    C --> K["summary.json"]
```

## Key Runtime Decisions

The agent uses a strict JSON action contract, but the parser is tolerant of common model failure patterns: fenced JSON, prose around JSON, multiple object candidates, and Python code encoded as a raw `action_input` string.

Each task can run in a subprocess with an effective timeout. Python tool execution also runs in a separate child process, so runaway analysis code does not block the parent agent loop.

For high-risk questions, the runner can trigger selective consistency. It may run an additional attempt or semantic-repair prompt, compare candidate outputs, and select the safer prediction based on structural signals such as missing CSV, error count, scalar validity, over-wide columns, and trace quality.

## Output Contract

The terminal `answer` tool accepts a header and rows. The `answer_csv` tool reads a CSV generated in a task scratch directory. Both converge to the same `AnswerTable` structure, which the runner writes as `prediction.csv`.
