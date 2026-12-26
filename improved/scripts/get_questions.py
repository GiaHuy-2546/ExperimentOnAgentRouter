# -*- coding: utf-8 -*-
"""
Rebuild the questions, passages and gold answers that belong to `data/llm_answers`, from the public datasets.

    python improved/scripts/get_questions.py                          # validation, all four datasets
    python improved/scripts/get_questions.py --split test --tasks vimqa

The repository holds the LLM answers only. This script downloads the original datasets from Hugging Face and keeps the
questions whose id appears in the answer files. It stops when one is missing. The result goes to `data/questions`, which
git ignores: never commit it.
"""
import argparse
import hashlib
import os
import sys

import pandas as pd

HERE = os.path.abspath(os.path.dirname(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
REPO = os.path.abspath(os.path.join(ROOT, ".."))
sys.path[:0] = [HERE, ROOT]

import run_confirm                                           # noqa: E402
import run_upgrade as base                                   # noqa: E402
from agentrouter_train.evidence import build_views           # noqa: E402
from agentrouter_train.text_utils import normalize_space     # noqa: E402

ANSWERS, QUESTIONS = os.path.join(REPO, "data", "llm_answers"), os.path.join(REPO, "data", "questions")
VIEW = run_confirm.VIEW


def md5(text):
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:12]


def validation_questions(task):
    from graph_build.dataloaders import load_data_samples
    out = {}
    for split, a, b in base.TASKS[task]["splits"]:
        for r in load_data_samples(task, split=split, max_samples=10 ** 9, start=a, end=b):
            q = normalize_space(r["question"])
            out.setdefault(md5(q), {
                "qid": md5(q), "question": q, "gold": normalize_space(r["answer"]), "context": r["context"],
                "reading": build_views(q, r["context"], base.TASKS[task]["budget"], [VIEW[task]])[VIEW[task]],
                "group": md5(normalize_space(r["context"])), "source_split": split})
    return list(out.values())


def test_questions(task):
    return [{"qid": q["qid"], "question": q["question"], "gold": q["gold"], "context": q["context"],
             "reading": q["views"][VIEW[task]], "group": q["group"], "source_split": q["split"]}
            for q in run_confirm.load_confirm(task)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=("validation", "test"), default="validation")
    p.add_argument("--tasks", default="hotpotqa,vimqa,newsqa,viquad")
    a = p.parse_args()
    for task in a.tasks.split(","):
        folder = os.path.join(ANSWERS, a.split, task)
        wanted = set(pd.read_parquet(os.path.join(folder, "agent_answers.parquet"), columns=["qid"]).qid)
        rows = pd.DataFrame((validation_questions if a.split == "validation" else test_questions)(task))
        rows = rows[rows.qid.isin(wanted)]
        if len(rows) != len(wanted):
            sys.exit(f"{task}: {len(wanted) - len(rows)} questions were not found. The source dataset has changed.")
        if a.split == "validation":
            rows = rows.merge(pd.read_csv(os.path.join(folder, "folds.csv")), on="qid", validate="one_to_one")
        out = os.path.join(QUESTIONS, a.split, task)
        os.makedirs(out, exist_ok=True)
        rows[["qid", "gold"]].to_parquet(os.path.join(out, "gold.parquet"), index=False)
        rows.drop(columns="gold").to_parquet(os.path.join(out, "questions.parquet"), index=False)
        print(f"{a.split}/{task}: {len(rows)} questions, all found")


if __name__ == "__main__":
    main()
