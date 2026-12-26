# -*- coding: utf-8 -*-
"""
F1 and EM of every saved agent on the validation set. No LLM call. Run `get_questions.py` first.

    python improved/scripts/score_answers.py

The test set is not scored here on purpose: it is opened once, after the system is fixed.
"""
import os
import sys

import pandas as pd

HERE = os.path.abspath(os.path.dirname(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA = os.path.abspath(os.path.join(ROOT, "..", "data"))
sys.path.insert(0, ROOT)

from agentrouter_train.batch_prompts import normalize_vi_yes_no    # noqa: E402
from agentrouter_train.text_utils import exact_match, f1_score     # noqa: E402


def score(task):
    q, a = os.path.join(DATA, "questions", "validation", task), os.path.join(DATA, "llm_answers", "validation", task)
    if not os.path.exists(os.path.join(q, "gold.parquet")):
        sys.exit("No questions yet. Run: python improved/scripts/get_questions.py")
    qs = pd.read_parquet(os.path.join(q, "questions.parquet"), columns=["qid", "question"]).merge(pd.read_parquet(os.path.join(q, "gold.parquet")), on="qid")
    rows = pd.concat([pd.read_parquet(os.path.join(a, f + ".parquet")) for f in ("agent_answers", "large_llm_answers")]).merge(qs, on="qid")
    # ViMQA: LLMs, and a few gold answers, say "có" / "sai" where the label is "đúng" / "không"
    clean = normalize_vi_yes_no if task == "vimqa" else (lambda text, question: text)
    pairs = [(clean(x, q), clean(g, q)) for x, g, q in zip(rows.answer, rows.gold, rows.question)]
    rows["F1"], rows["EM"] = [100 * f1_score(*p) for p in pairs], [100 * float(exact_match(*p)) for p in pairs]
    return rows.groupby(["llm", "prompt"])[["F1", "EM"]].mean().round(2).sort_values("F1", ascending=False)


if __name__ == "__main__":
    for t in ("hotpotqa", "vimqa", "newsqa", "viquad"):
        print(f"\n## {t}\n{score(t).to_string()}")
