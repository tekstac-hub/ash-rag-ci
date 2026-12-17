# Databricks notebook source
# MAGIC %md
# MAGIC # 05 · Promote the candidate (gate task `promote`)
# MAGIC Runs only when `check_gate` is true. Replaces the live knowledge base with the candidate,
# MAGIC updates the live settings, and records the promotion.
# MAGIC
# MAGIC Cluster: `ash-rag-cluster`, with `pytest` as its only cluster library (see README, Cluster rules).

# COMMAND ----------

# MAGIC %run ./_common

# COMMAND ----------

change_id = widget("change_id", "")
chunk_size = int(widget("chunk_size", "0"))
chunk_overlap = int(widget("chunk_overlap", "0"))

found = {r[0] for r in spark.sql(f"SELECT DISTINCT change_id FROM {S}.kb_chunks_candidate").collect()}
if found != {change_id}:
    raise RuntimeError(f"Candidate holds {found}, expected {change_id}. Nothing promoted.")

ev = spark.sql(f"""SELECT * FROM {S}.rag_eval_runs WHERE change_id = '{change_id}'
                   ORDER BY run_ts DESC LIMIT 1""").collect()
if not ev or not ev[0]["gate_passed"]:
    raise RuntimeError(f"No passing evaluation for {change_id}. Nothing promoted.")
ev = ev[0]

spark.table(f"{S}.kb_chunks_candidate").write.mode("overwrite") \
     .option("overwriteSchema", "true").saveAsTable(f"{S}.kb_chunks_live")
spark.sql(f"""UPDATE {S}.pipeline_config
              SET change_id = '{change_id}', chunk_size = {chunk_size}, chunk_overlap = {chunk_overlap},
                  updated_at = current_timestamp()
              WHERE config_name = 'live'""")
spark.sql(f"""INSERT INTO {S}.promotions VALUES (current_timestamp(), '{change_id}', {chunk_size},
              {chunk_overlap}, {ev['hit_rate']}, {ev['faithfulness']}, {ev['context_recall']}, current_user())""")
print(f"Promoted {change_id}: live chunk_size = {chunk_size}, chunk_overlap = {chunk_overlap}")
