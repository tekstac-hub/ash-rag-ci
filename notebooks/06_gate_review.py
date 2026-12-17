# Databricks notebook source
# MAGIC %md
# MAGIC # 06 · Gate review
# MAGIC Compare the promoted change with the rejected one (Step 6.3).
# MAGIC
# MAGIC Cluster: `ash-rag-cluster`, with `pytest` as its only cluster library (see README, Cluster rules).

# COMMAND ----------

# MAGIC %run ./_common

# COMMAND ----------

display(spark.sql(f"""
  SELECT change_id, chunk_size, chunk_overlap, round(hit_rate, 2) AS hit_rate,
         round(faithfulness, 2) AS faithfulness, round(context_recall, 2) AS context_recall,
         gate_passed, failed_checks, run_ts
  FROM {S}.rag_eval_runs ORDER BY run_ts"""))

# COMMAND ----------

# The three CR-2000 questions with the lowest context recall, next to the same questions for CR-300
display(spark.sql(f"""
  WITH latest AS (
    SELECT *, row_number() OVER (PARTITION BY change_id, question_id ORDER BY run_ts DESC) AS rn
    FROM {S}.rag_eval_details WHERE change_id IN ('CR-300', 'CR-2000')),
  bad AS (SELECT question_id FROM latest WHERE change_id = 'CR-2000' AND rn = 1
          ORDER BY context_recall ASC LIMIT 3)
  SELECT l.question_id, l.change_id, l.question, round(l.context_recall, 2) AS context_recall,
         size(split(l.context, ' ')) AS context_words, l.context, l.answer
  FROM latest l JOIN bad b USING (question_id)
  WHERE l.rn = 1 ORDER BY l.question_id, l.change_id DESC"""))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Gate review
# MAGIC
# MAGIC _Replace this text: which metric failed for CR-2000, its value, and why a 2,000-word chunk causes it._
