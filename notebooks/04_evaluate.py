# Databricks notebook source
# MAGIC %md
# MAGIC # 04 · Evaluate the candidate knowledge base
# MAGIC Answers the 10 golden questions from `kb_chunks_candidate` and scores three metrics:
# MAGIC
# MAGIC | Metric | Meaning | Computed by |
# MAGIC | --- | --- | --- |
# MAGIC | `hit_rate` | Share of questions whose source document is in the top 3 chunks | Python |
# MAGIC | `faithfulness` | Share of answer statements supported by the context | RAGAS, judge Gemma 3 12B |
# MAGIC | `context_recall` | Share of the reference answer found in the context | RAGAS, judge Gemma 3 12B |
# MAGIC
# MAGIC Model calls are rate limited, so a run takes 3–4 minutes. The last cell is yours to complete (Step 4.3).

# COMMAND ----------

# MAGIC %pip install -q ragas==0.2.15 langchain==0.2.3 langchain-community==0.2.4 langchain-core==0.2.43 langchain-openai==0.1.25 langchain-text-splitters==0.2.4 datasets==2.19.2 numpy==1.23.5 pandas==1.5.3 pyarrow==14.0.1

# COMMAND ----------

# The cell above installs RAGAS and its LangChain packages for this notebook only. numpy, pandas and
# pyarrow are pinned to the Databricks Runtime 15.4 LTS versions, because upgrading them crashes Python.
# Restart Python so pydantic 2 and the new LangChain packages replace the runtime's built-in versions.
dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./_common

# COMMAND ----------

change_id = widget("change_id", "BASELINE")
chunk_size = int(widget("chunk_size", "200"))
chunk_overlap = int(widget("chunk_overlap", "20"))
RUN_TS = datetime.datetime.utcnow()

from rag_lib import truncate_words

chunks = spark.table(f"{S}.kb_chunks_candidate").toPandas()
found = set(chunks["change_id"])
if found != {change_id}:
    raise RuntimeError(f"kb_chunks_candidate holds {found}, not {change_id}. Run 03_build_candidate first.")
golden = add_embeddings(spark.table(f"{S}.golden_qa"), "question").toPandas()
print(f"{len(chunks)} candidate chunks, {len(golden)} golden questions")

# COMMAND ----------

# Retrieval: top 3 chunks per question, then the 400-word context budget
top = cosine_top_k(list(golden["embedding"]), list(chunks["embedding"]))
golden["retrieved_docs"] = [",".join(chunks["doc_id"].iloc[idx]) for idx in top]
golden["hit"] = [d in r.split(",") for d, r in zip(golden["doc_id"], golden["retrieved_docs"])]
golden["context"] = [truncate_words(" ".join(chunks["text"].iloc[idx]), CONTEXT_WORDS) for idx in top]
hit_rate = float(golden["hit"].mean())
print(f"hit_rate = {hit_rate:.2f}")

# COMMAND ----------

# Answers from the answer model, using only the retrieved context
client = openai_client()
SYSTEM = ("You are the Alpine Ski House guest-help assistant. Answer the guest's question in at most "
          "three sentences using only the context. If the context does not contain the answer, say you do not know.")

def answer(question, context):
    r = with_retry(lambda: client.chat.completions.create(
        model=ANSWER_MODEL, temperature=0, max_tokens=200,
        messages=[{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}]))
    return r.choices[0].message.content.strip()

golden["answer"] = [answer(q, c) for q, c in zip(golden["question"], golden["context"])]
display(golden[["question_id", "question", "retrieved_docs", "hit", "answer"]])

# COMMAND ----------

# RAGAS faithfulness and context recall, judged by Gemma 3 12B
os.environ["RAGAS_DO_NOT_TRACK"] = "true"   # no usage telemetry
from langchain_openai import ChatOpenAI
from ragas import evaluate, EvaluationDataset, RunConfig
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness, LLMContextRecall

ctx = dbutils.notebook.entry_point.getDbutils().notebook().getContext()
judge = LangchainLLMWrapper(ChatOpenAI(
    model=JUDGE_MODEL, temperature=0, max_tokens=1024,
    api_key=ctx.apiToken().get(), base_url=f"{ctx.apiUrl().get()}/serving-endpoints"))

dataset = EvaluationDataset.from_list([
    {"user_input": q, "retrieved_contexts": [c], "response": a, "reference": r}
    for q, c, a, r in zip(golden["question"], golden["context"], golden["answer"], golden["reference_answer"])])

result = evaluate(dataset, metrics=[Faithfulness(), LLMContextRecall()], llm=judge,
                  run_config=RunConfig(max_workers=2, max_retries=8, max_wait=60, timeout=240),
                  show_progress=False, raise_exceptions=False)
scores = result.to_pandas()
golden["faithfulness"] = scores["faithfulness"].astype(float).values
golden["context_recall"] = scores["context_recall"].astype(float).values

def mean_or_zero(series):
    """Average of the scored questions; a question the judge could not score counts as 0."""
    return float(series.fillna(0).mean())

faithfulness = mean_or_zero(golden["faithfulness"])
context_recall = mean_or_zero(golden["context_recall"])
unscored = int(golden[["faithfulness", "context_recall"]].isna().any(axis=1).sum())
print(f"{change_id}: hit_rate={hit_rate:.2f}  faithfulness={faithfulness:.2f}  "
      f"context_recall={context_recall:.2f}  (questions not scored by the judge: {unscored})")

# COMMAND ----------

def save_eval_row(gate_passed, failed_checks):
    """Write this run's summary to rag_eval_runs and per-question details to rag_eval_details."""
    spark.createDataFrame(
        [(RUN_TS, change_id, chunk_size, chunk_overlap, hit_rate, faithfulness, context_recall,
          bool(gate_passed), failed_checks)],
        "run_ts timestamp, change_id string, chunk_size int, chunk_overlap int, hit_rate double, "
        "faithfulness double, context_recall double, gate_passed boolean, failed_checks string") \
        .write.mode("append").saveAsTable(f"{S}.rag_eval_runs")
    details = golden[["question_id", "question", "retrieved_docs", "hit", "context", "answer",
                      "faithfulness", "context_recall"]].copy()
    details.insert(0, "change_id", change_id)
    details.insert(0, "run_ts", RUN_TS)
    details["hit"] = details["hit"].astype(bool)
    spark.createDataFrame(details, spark.table(f"{S}.rag_eval_details").schema) \
        .write.mode("append").saveAsTable(f"{S}.rag_eval_details")
    print(f"Saved {change_id} to rag_eval_runs (gate_passed={bool(gate_passed)})")

# COMMAND ----------

# TODO (Step 4.3): compare hit_rate, faithfulness and context_recall with ../config/thresholds.json,
# call save_eval_row(gate_passed, failed_checks), and publish gate_passed ("true"/"false") and
# failed_checks as task values. Replace this whole cell with your code.
raise NotImplementedError("Complete Step 4.3 in the lab guide")
