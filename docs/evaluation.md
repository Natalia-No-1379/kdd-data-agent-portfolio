# Evaluation

## Official-Style Scoring Mechanism

The public evaluator in this repository approximates the benchmark scoring rule with column signature matching:

- Each predicted column is represented by the sorted multiset of its normalized values.
- Column names are ignored.
- Row order is ignored.
- A gold column is counted as matched when its value signature appears in the predicted table.
- Extra predicted columns are penalized.
- Malformed, missing, or structurally suspicious CSVs receive low or zero score.

This creates an important product/engineering constraint: the agent should output the minimal answer table required by the question. Extra ID, name, or explanatory columns can reduce score even when the intended value is present.

## Local Public Benchmark Metrics

The sanitized repo does not include official data, gold files, traces, or prediction outputs. Metrics below are therefore separated by provenance.

| Metric | Value | Provenance |
| --- | ---: | --- |
| Public/demo task count | 50 | Verified from the original local project before sanitization. |
| Retained Docker smoke avg score | 0.6698 | Retained safety manifest, full traces excluded. |
| Retained Docker smoke prediction.csv count | 47/50 | Retained safety manifest. |
| Retained Docker smoke missing count | 3/50 | Retained safety manifest. |
| Retained Docker smoke malformed count | 0 | Retained safety manifest. |
| Historical local avg score | approximately 0.7047 | Manual project record, not automatically reproduced from current logs. |
| Historical local valid prediction.csv count | 46/50 | Manual project record, not automatically reproduced from current logs. |
| Historical local perfect task count | approximately 34/50 | Manual project record, not automatically reproduced from current logs. |
| Historical p50 runtime | approximately 44.63s | Manual project record, not automatically reproduced from current logs. |
| Historical p90 runtime | approximately 114.63s | Manual project record, not automatically reproduced from current logs. |
| Historical max runtime | approximately 210.02s | Manual project record, not automatically reproduced from current logs. |
| Tool-call parse error count | not available from retained logs | Full traces excluded. |
| SQL error count | not available from retained logs | Full traces excluded. |
| Python execution error count | not available from retained logs | Full traces excluded. |
| Timeout count | not available from retained logs | Full traces excluded. |

## Official Hidden Board Record

This was a completed official-evaluation engineering practice project, not an award/finalist repo.

| Hidden Metric | Value | Provenance |
| --- | ---: | --- |
| Hidden A-board task count | 57 | Manual competition record. |
| Hidden B-board task count | 324 | Manual competition record. |
| Total hidden task count | 381 | Manual competition record. |
| Team 1140 A-board score | 0.3333 | Manual competition record, not reproduced from current logs. |
| Team 1140 B-board score | 0.4222 | Manual competition record, not reproduced from current logs. |
| Phase-1 score | 0.4088 | Manual competition record, not reproduced from current logs. |
| Rank | #155 | Manual competition record, not reproduced from current logs. |

## What The Metrics Mean

The public metric shows that the system can complete many tasks and produce valid structured outputs under local evaluation. The hidden-board drop highlights the core lesson: public benchmark performance was not enough to guarantee hidden-set generalization. The most valuable engineering work was not only raising the public score, but identifying why an LLM data agent fails under distribution shift, runtime limits, and strict output scoring.
