# -*- coding: utf-8 -*-
"""
Rows 1 to 4 of the paper's table: one model (gpt-oss-20b) on cut, full, keyword-selected and KG-selected text, on test.

Rows 1-3 come from the Colab run (`colab_vllm_runner.py --readings cut,full,tfidf_inq`), row 4 from the saved test answers.
Also splits every comparison by whether the gold answer is still in the KG-selected text. Needs a few seconds and no GPU.

    python upgrades/large4/score_readings.py --answers <folder that holds cut/, full/ and tfidf_inq/> --out <dir>
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "upgrades"), str(REPO / "improved")]
from agentrouter_train.evidence import multiword_names  # noqa: E402
from agentrouter_train.text_utils import canon_for_match, f1_score  # noqa: E402
from large4.common import boot_ci, clean_ans, detect_yesno, fmt_ci, pct, write_json  # noqa: E402

PROMPT = {"hotpotqa": "cot", "vimqa": "react_reflect"}
PAIRS = [("full", "cut"), ("graph", "cut"), ("graph", "tfidf_inq"), ("graph", "full"), ("tfidf_inq", "full")]


def kept(question: str, gold: str, text: str) -> bool:
    """Is the answer still in the text? For yes/no questions: are the names of the question still there?"""
    g, t = canon_for_match(gold), canon_for_match(text)
    if g in ("yes", "no", "đúng", "không"):
        return all(canon_for_match(n) in t for n in multiword_names(question))
    return bool(g) and g in t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--answers", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out, res, rows = Path(a.out), {}, []
    out.mkdir(parents=True, exist_ok=True)
    for task, prompt in PROMPT.items():
        q = pd.read_parquet(REPO / f"data/questions/test/{task}/questions.parquet").merge(pd.read_parquet(REPO / f"data/questions/test/{task}/gold.parquet"), on="qid")
        gold = [clean_ans(g, x, task) for g, x in zip(q.gold, q.question)]
        f1 = {}
        for name in ("cut", "full", "tfidf_inq", "graph"):
            path = REPO / f"data/llm_answers/paper_models/test/{task}/agent_answers.parquet" if name == "graph" else Path(a.answers) / name / task / "parts/agent_answers_gpt_oss_20b.parquet"
            d = pd.read_parquet(path)
            d = d[(d.llm == "gpt_oss_20b") & (d.prompt == prompt)].set_index("qid").answer
            if set(d.index) != set(q.qid) or d.index.has_duplicates:
                raise SystemExit(f"{task}/{name}: {len(d)} answers for {len(q)} questions")
            answer = [clean_ans(d[i], x, task) for i, x in zip(q.qid, q.question)]
            f1[name] = np.array([f1_score(p, g) for p, g in zip(answer, gold)])
            q[f"{name}_answer"], q[f"{name}_f1"] = answer, f1[name]
        yn = np.array([detect_yesno(x, task) for x in q.question])
        has = np.array([kept(x, g, r) for x, g, r in zip(q.question, gold, q.reading)])
        parts = {"all": np.ones(len(q), bool), "answer in KG text": has, "answer not in KG text": ~has}
        if task == "vimqa":
            parts.update({"yes/no": yn, "not yes/no": ~yn})
        g = q.group.to_numpy()
        res[task] = {s: {"n": int(m.sum()), "f1": {k: pct(v[m]) for k, v in f1.items()}, "diff_95ci": {f"{x} - {y}": boot_ci((f1[x] - f1[y])[m], g[m]) for x, y in PAIRS}} for s, m in parts.items() if m.any()}
        rows.append(q.drop(columns=["context", "reading"]).assign(task=task, is_yesno=yn, answer_in_kg_text=has))
    names = ["cut", "full", "tfidf_inq", "graph"]
    lines = ["# Rows 1 to 4: what the model reads", "", "| Dataset | Questions | n | " + " | ".join(names + [f"{x} - {y}" for x, y in PAIRS]) + " |", "|" + ":--|" * (3 + len(names) + len(PAIRS))]
    lines += ["| " + " | ".join([t, s, str(v["n"])] + [f"{v['f1'][k]:.2f}" for k in names] + [fmt_ci(c) for c in v["diff_95ci"].values()]) + " |" for t, r in res.items() for s, v in r.items()]
    (out / "rows_1_4_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(res, out / "rows_1_4_results.json")
    pd.concat(rows).to_parquet(out / "rows_1_4_per_question.parquet", index=False)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
