# Databricks notebook source
# MAGIC %md
# MAGIC # 05 · Reject the change (gate task `reject`)
# MAGIC Runs only when `check_gate` is false. Changes nothing in the live tables and fails the run
# MAGIC with the checks that failed, so the rejection is visible in the job's run history.
# MAGIC
# MAGIC Cluster: `ash-rag-cluster`, with `pytest` as its only cluster library (see README, Cluster rules).

# COMMAND ----------

# MAGIC %run ./_common

# COMMAND ----------

change_id = widget("change_id", "")
ev = spark.sql(f"""SELECT failed_checks FROM {S}.rag_eval_runs WHERE change_id = '{change_id}'
                   ORDER BY run_ts DESC LIMIT 1""").collect()
failed = ev[0]["failed_checks"] if ev else "no evaluation found"
live = spark.sql(f"SELECT chunk_size FROM {S}.pipeline_config WHERE config_name = 'live'").first()[0]
print(f"Live knowledge base unchanged (chunk_size = {live}).")
raise Exception(f"Gate failed for {change_id}: {failed}")
