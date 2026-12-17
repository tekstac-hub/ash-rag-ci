# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Set up the Alpine Ski House lab data
# MAGIC Run all cells once (Step 2.3). It creates schema `ash_rag` in your workspace catalog, the volumes,
# MAGIC the documents, the golden questions, the live settings and the live knowledge base.
# MAGIC
# MAGIC Cluster: `ash-rag-cluster`, with `pytest` as its only cluster library (see README, Cluster rules).

# COMMAND ----------

# MAGIC %run ./_common

# COMMAND ----------

print("Workspace catalog:", CATALOG)
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {S} COMMENT 'Alpine Ski House RAG CI lab'")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {S}.source_docs")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {S}.change_requests")
dbutils.fs.mkdirs(INCOMING)
dbutils.fs.mkdirs(PROCESSED)

# COMMAND ----------

# Documents: one Markdown file per document in the source_docs volume, and the kb_docs table
docs = json.load(open(os.path.join(REPO_ROOT, "data", "kb_docs.json")))
for d in docs:
    dbutils.fs.put(f"{VOL}/source_docs/{d['doc_id']}.md", d["text"], overwrite=True)
spark.createDataFrame([(d["doc_id"], d["title"], d["text"]) for d in docs],
                      "doc_id string, title string, text string") \
     .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{S}.kb_docs")

qa = json.load(open(os.path.join(REPO_ROOT, "data", "golden_qa.json")))
spark.createDataFrame([(q["question_id"], q["doc_id"], q["question"], q["reference_answer"]) for q in qa],
                      "question_id string, doc_id string, question string, reference_answer string") \
     .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{S}.golden_qa")

# COMMAND ----------

# Live settings and empty result tables
LIVE_SIZE, LIVE_OVERLAP = 200, 20
spark.sql(f"""CREATE OR REPLACE TABLE {S}.pipeline_config AS
  SELECT 'live' AS config_name, 'INITIAL' AS change_id, {LIVE_SIZE} AS chunk_size,
         {LIVE_OVERLAP} AS chunk_overlap, current_timestamp() AS updated_at""")

spark.sql(f"""CREATE TABLE IF NOT EXISTS {S}.rag_eval_runs (
  run_ts TIMESTAMP, change_id STRING, chunk_size INT, chunk_overlap INT,
  hit_rate DOUBLE, faithfulness DOUBLE, context_recall DOUBLE,
  gate_passed BOOLEAN, failed_checks STRING)""")
spark.sql(f"""CREATE TABLE IF NOT EXISTS {S}.rag_eval_details (
  run_ts TIMESTAMP, change_id STRING, question_id STRING, question STRING,
  retrieved_docs STRING, hit BOOLEAN, context STRING, answer STRING,
  faithfulness DOUBLE, context_recall DOUBLE)""")
spark.sql(f"""CREATE TABLE IF NOT EXISTS {S}.promotions (
  promoted_at TIMESTAMP, change_id STRING, chunk_size INT, chunk_overlap INT,
  hit_rate DOUBLE, faithfulness DOUBLE, context_recall DOUBLE, promoted_by STRING)""")

# COMMAND ----------

# Live knowledge base, built with the live settings
build_chunks("INITIAL", LIVE_SIZE, LIVE_OVERLAP) \
    .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{S}.kb_chunks_live")

# COMMAND ----------

for t in ["kb_docs", "golden_qa", "pipeline_config", "kb_chunks_live"]:
    print(f"{t:16} {spark.table(f'{S}.{t}').count()}")
print("Change requests folder:", INCOMING)
