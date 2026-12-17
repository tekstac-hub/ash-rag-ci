# Alpine Ski House · RAG CI lab starter (Lab 16)

Starter files for Lab 16 of the AI-Aware Data Engineering programme. Clone this repo into a
Databricks Git folder named `ash-rag-ci` (Step 2.2). **Do not commit or push**: the repo is shared by
all learners, and your changes stay in your own workspace.

| Path | What it is |
| --- | --- |
| `legacy/helpers.py` | Chunking helpers you move into the `rag_lib` package (Step 3.1) |
| `tests/` | Empty: your unit tests go here (Step 3.2) |
| `config/thresholds.json` | Quality thresholds you set (Step 4.2) |
| `data/` | 6 Alpine Ski House policy documents and 10 golden questions (fictional) |
| `notebooks/01_setup` | Creates schema `ash_rag`, volumes, tables and the live knowledge base |
| `notebooks/02_run_tests` | Runs the unit tests (gate task `unit_tests`) |
| `notebooks/03_build_candidate` | Builds the candidate knowledge base (gate task `build_candidate`) |
| `notebooks/04_evaluate` | Scores hit rate, faithfulness and context recall (gate task `evaluate`) |
| `notebooks/05_promote`, `05_reject` | Gate outcomes |
| `notebooks/00_submit_change`, `00_read_change` | Write and read change requests |
| `notebooks/06_gate_review` | Compare the promoted and rejected changes |
| `notebooks/_common` | Shared settings and helpers, loaded by the other notebooks |
| `requirements.txt` | Cluster libraries for `ash-rag-cluster` |

## Cluster rules (read before Step 2.1)

- The only cluster library on `ash-rag-cluster` is `pytest==8.3.5`.
- Never install `ragas`, `langchain…`, `openai` or `numpy` as cluster libraries, and leave **Dependent
  libraries** empty on every task of `ash-rag-gate`. They upgrade NumPy to 2.x, and then every notebook
  and job task fails with `Failure starting repl … numpy.dtype size changed`.
- `04_evaluate` installs RAGAS for itself in its first cell, pinned to the NumPy 1.23.5, pandas 1.5.3 and
  pyarrow 14.0.1 that ship with Databricks Runtime 15.4 LTS, and then restarts Python.
- If the cluster was changed by mistake: uninstall everything except `pytest` under **Libraries**, then
  **Restart** the cluster (an uninstall only takes effect after a restart).

Models used: `databricks-gte-large-en`, `databricks-meta-llama-3-1-8b-instruct`, `databricks-gemma-3-12b`.
