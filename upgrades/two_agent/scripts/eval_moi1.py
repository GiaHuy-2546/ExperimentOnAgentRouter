# -*- coding: utf-8 -*-
"""
CPU evaluator & contract validator for Mới 1 (plan_he_thong_moi §3, §5, §6, §7).

    python upgrades/two_agent/scripts/eval_moi1.py --data_dir <frozen_validation_dir> --work <moi1_work_dir>

Strict checks performed before printing any table:
  - Every question ID and read view matches across frozen Round-1 and Round-2 outputs.
  - Fold assignments match `id_tap_hien_tai.json` (for HotpotQA/ViMQA) and `make_folds(groups, 5)` (for NewsQA/ViQuAD).
  - Zero missing Round-2 predictions for any evaluated branch.

Outputs `<work>/eval_summary.json` and `<work>/eval_report.md`:
  - Out-of-fold 5-fold × 3-seed AnswerScorer metrics (F1, EM, avg calls, prompt/read tokens) for
    A, B, C, D, E, F, G, 1-agent, optional HotpotQA Pair #2 (A2, C2, D2, E2), and saved Routers (if present).
  - 95% paired passage-clustered bootstrap CIs (`n=4000, seed=0`) for all primary & secondary comparisons.
  - ViMQA split: all / yes-no / non-yes-no (+ always-"đúng" baseline).
  - Two-way flip tables (`wrong->right`, `right->wrong`, `switched_to_peer`) by F1>=0.5 and EM==1.
  - KG-active subset delta (`E - D` where KG evidence actually differed from TF-IDF).
  - Automatic Plan §6 stop-condition verdict.
"""
import argparse
import glob
import json
import os
import random
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.abspath(os.path.dirname(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "improved"))       # the shared code; its programs run from there
sys.path[:0] = [HERE, os.path.join(HERE, ".."), ROOT, os.path.join(ROOT, "scripts")]

from agentrouter_train.answer_scorer import cross_validated_answers
from agentrouter_train.batch_prompts import BASE_LLMS, REASON, SETTINGS, agent_id, is_vi_yes_no_question, normalize_vi_yes_no
from two_agent_lib.debate_config import (
    EXTRA_LLMS,
    LOCKED_PAIRS,
    MAIN_TASKS,
    ORDER,
    PAIR2,
    SINGLE_G_AGENT,
    VIEW,
    answers_agree,
    clean_answer,
)
from agentrouter_train.text_utils import canon_for_match, exact_match, f1_score
from run_upgrade import TASKS, write_json

try:
    from upgrade_report import Answers, boot, make_folds, read_json
except ModuleNotFoundError as _e:
    if _e.name not in ("torch", "torch_geometric"):
        raise

    def read_json(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    def make_folds(groups, k=5, seed=42):
        order = sorted(set(groups))
        random.Random(seed).shuffle(order)
        size = {}
        for g in groups:
            size[g] = size.get(g, 0) + 1
        order.sort(key=lambda g: -size[g])
        load, fold = [0] * k, {}
        for g in order:
            j = min(range(k), key=lambda t: load[t])
            fold[g] = j
            load[j] += size[g]
        return np.array([fold[g] for g in groups])

    def boot(diff, groups, n=4000, seed=0):
        diff = np.asarray(diff, float) * 100
        ids = {g: i for i, g in enumerate(dict.fromkeys(groups))}
        g = np.array([ids[x] for x in groups])
        s, c = np.bincount(g, diff), np.bincount(g).astype(float)
        pick = np.random.default_rng(seed).integers(0, len(s), (n, len(s)))
        m = s[pick].sum(1) / c[pick].sum(1)
        return [round(float(diff.mean()), 2), round(float(np.percentile(m, 2.5)), 2), round(float(np.percentile(m, 97.5)), 2)]

    class Answers:
        def __init__(self, work, task, cfg):
            self.task, self.cfg = task, cfg
            self.questions = read_json(os.path.join(work, task, "questions.json"))
            out = defaultdict(dict)
            for path in sorted(glob.glob(os.path.join(work, "answers", "*.jsonl"))):
                with open(path, encoding="utf-8") as f:
                    for line in f:
                        r = json.loads(line)
                        if r["task"] == task and "ans" in r:
                            out[(r["view"], r["llm"], r["set"])][r["qid"]] = r
            self.data = out
            self.gold = [self.clean(q["gold"], q) for q in self.questions]
            self.groups = [q["group"] for q in self.questions]

        def clean(self, ans, q):
            return normalize_vi_yes_no(ans, q["question"]) if self.task == "vimqa" else ans

        def record(self, view, llm, setting, q):
            r = self.data.get((view, llm, setting), {}).get(q["qid"])
            if r is None and self.task == "newsqa" and view == "full" and q["chars"] <= self.cfg["budget"]:
                r = self.data.get(("cut", llm, setting), {}).get(q["qid"])
            return r

        def column(self, view, llm, setting, clean=True):
            rec = [self.record(view, llm, setting, q) for q in self.questions]
            return [("" if r is None else self.clean(r["ans"], q) if clean else r["ans"]) for r, q in zip(rec, self.questions)]


def fmt_ci(ci):
    return f"{ci[0]:+.1f} [{ci[1]:+.1f}; {ci[2]:+.1f}]"


def locate_task_dirs(data_dir: str, tasks):
    roots = [data_dir] if data_dir else sorted(glob.glob("/kaggle/input/*"))
    found = {}
    for task in tasks:
        matches = []
        for root in roots:
            if not root or not os.path.exists(root):
                continue
            for p in glob.glob(os.path.join(root, "**", task, "questions.json"), recursive=True):
                parent = os.path.dirname(os.path.dirname(p))
                norm = parent.replace("\\", "/")
                if os.path.isdir(os.path.join(parent, "answers")) and "hotpotqa_1700" not in norm and "cu_" not in norm:
                    matches.append((0 if "/validation/" in norm else 1, parent))
        if not matches:
            raise FileNotFoundError(f"Cannot locate validation folder for task '{task}' in {roots}")
        matches.sort()
        found[task] = matches[0][1]
    return found


def load_round2(work: str):
    """Return `{(task, pair_id, branch, agent_idx, qid): record}`."""
    got = {}
    for path in sorted(glob.glob(os.path.join(work, "answers", "*.jsonl"))):
        if os.path.basename(path).startswith(".tmp_"):
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                got[(r["task"], r["pair_id"], r["branch"], int(r["agent_idx"]), r["qid"])] = r
    return got


def resolve_folds(task, questions, id_map):
    groups = [q["group"] for q in questions]
    computed = make_folds(groups, k=5, seed=42)
    if id_map and task in id_map:
        expected_by_qid = {row["qid"]: int(row["fold"]) for row in id_map[task]}
        qids = {q["qid"] for q in questions}
        if qids != set(expected_by_qid):
            missing = len(set(expected_by_qid) - qids)
            extra = len(qids - set(expected_by_qid))
            raise ValueError(f"Contract mismatch on {task} qids vs id_tap_hien_tai.json (missing={missing}, extra={extra})")
        ref = np.array([expected_by_qid[q["qid"]] for q in questions])
        # Verify group consistency and match fold IDs verbatim
        if not np.array_equal(computed, ref):
            # Different fold ordering is a contract violation; fail loudly
            raise ValueError(f"Contract mismatch on {task} folds vs id_tap_hien_tai.json")
        return ref
    return computed


def mean_arrays(arr_list):
    return np.mean(np.stack(arr_list, axis=0), axis=0)


def score_predictions(preds_per_seed, gold, indices=None):
    """Return `(f1_per_q, em_per_q)` averaged across seeds."""
    idx = list(range(len(gold))) if indices is None else list(indices)
    f1s = []
    ems = []
    for preds in preds_per_seed:
        f1s.append(np.array([f1_score(preds[i], gold[i]) for i in idx], dtype=float))
        ems.append(np.array([exact_match(preds[i], gold[i]) for i in idx], dtype=float))
    return mean_arrays(f1s), mean_arrays(ems)


def compute_flips(questions, gold, task, r1_pair_cols, r2_pair_cols, final_preds_seed0, r1_agree_mask):
    """Two-way flip counts per agent and at system level (`F1 >= 0.5` and `EM == 1`)."""
    stats = {
        "n_disagree": int((~r1_agree_mask).sum()),
        "agents": {},
        "system": {},
    }
    for j in (0, 1):
        w2r_f1 = r2w_f1 = w2r_em = r2w_em = sw_peer = changed = 0
        for i, q in enumerate(questions):
            if r1_agree_mask[i]:
                continue
            a1 = r1_pair_cols[j][i]
            p1 = r1_pair_cols[1 - j][i]
            a2 = r2_pair_cols[j][i]
            if canon_for_match(a2) != canon_for_match(a1):
                changed += 1
                if canon_for_match(a2) == canon_for_match(p1):
                    sw_peer += 1
            c1_f1 = f1_score(a1, gold[i]) >= 0.5
            c2_f1 = f1_score(a2, gold[i]) >= 0.5
            w2r_f1 += int((not c1_f1) and c2_f1)
            r2w_f1 += int(c1_f1 and (not c2_f1))
            c1_em = exact_match(a1, gold[i]) >= 1.0
            c2_em = exact_match(a2, gold[i]) >= 1.0
            w2r_em += int((not c1_em) and c2_em)
            r2w_em += int(c1_em and (not c2_em))
        stats["agents"][f"agent_{j}"] = {
            "changed": changed,
            "switched_to_peer": sw_peer,
            "wrong_to_right_f1": w2r_f1,
            "right_to_wrong_f1": r2w_f1,
            "wrong_to_right_em": w2r_em,
            "right_to_wrong_em": r2w_em,
        }

    # Compare system decision (post-R2 with scorer) vs Branch A (pre-R2 with scorer) handled by caller if needed
    stats["system_r2_agree_after"] = int(
        sum((not r1_agree_mask[i]) and answers_agree(r2_pair_cols[0][i], r2_pair_cols[1][i], task, q["question"])
            for i, q in enumerate(questions))
    )
    return stats


def system_flips(base_preds, new_preds, gold, disagree_mask):
    w2r_f1 = r2w_f1 = w2r_em = r2w_em = 0
    for i in range(len(gold)):
        if not disagree_mask[i]:
            continue
        b_f1 = f1_score(base_preds[i], gold[i]) >= 0.5
        n_f1 = f1_score(new_preds[i], gold[i]) >= 0.5
        w2r_f1 += int((not b_f1) and n_f1)
        r2w_f1 += int(b_f1 and (not n_f1))
        b_em = exact_match(base_preds[i], gold[i]) >= 1.0
        n_em = exact_match(new_preds[i], gold[i]) >= 1.0
        w2r_em += int((not b_em) and n_em)
        r2w_em += int(b_em and (not n_em))
    return {
        "wrong_to_right_f1": w2r_f1,
        "right_to_wrong_f1": r2w_f1,
        "wrong_to_right_em": w2r_em,
        "right_to_wrong_em": r2w_em,
    }


def _try_load_router_f1(task_dir, task, view, pool, spec, gold, questions):
    path = os.path.join(task_dir, "router", "out", f"{task}__{pool}__{view}__{spec}.npz")
    table_path = os.path.join(task_dir, "router", f"table_{task}_{pool}_{view}.json")
    if not (os.path.exists(path) and os.path.exists(table_path)):
        return None
    z = np.load(path)
    probs = z["probs"]  # [seeds, N, A] or [N, A]
    if probs.ndim == 2:
        probs = probs[None, ...]
    tbl = read_json(table_path)
    if tbl.get("qids") != [q["qid"] for q in questions]:
        return None
    ans_mat = tbl["answers"][view]
    # Softmax-weighted exact answer vote across seeds (pure numpy, no PyG needed)
    per_seed = []
    for s in range(probs.shape[0]):
        w = probs[s]
        f1s = np.zeros(len(questions), dtype=float)
        ems = np.zeros(len(questions), dtype=float)
        for i in range(len(questions)):
            votes = defaultdict(float)
            raw = {}
            for j, a in enumerate(ans_mat[i]):
                k = canon_for_match(a)
                if k:
                    votes[k] += float(w[i, j])
                    raw.setdefault(k, a)
            pick = raw[max(votes, key=votes.get)] if votes else ""
            f1s[i] = f1_score(pick, gold[i])
            ems[i] = exact_match(pick, gold[i])
        per_seed.append((f1s, ems))
    return mean_arrays([x[0] for x in per_seed]), mean_arrays([x[1] for x in per_seed])


def evaluate_task(task, task_dir, r2_map, id_map, include_pair2=True, seeds=3, n_boot=4000):
    ans_obj = Answers(task_dir, task, TASKS[task])
    view = VIEW[task]
    questions = ans_obj.questions
    gold = ans_obj.gold
    groups = [q["group"] for q in questions]
    folds = resolve_folds(task, questions, id_map)

    n = len(questions)
    branches_out = {}
    branch_f1_vec = {}
    branch_em_vec = {}
    branch_preds = {}
    flips = {}

    def _eval_pair_suite(pair_id, pair, extra_pair, run_branches, suffix=""):
        (l0, s0), (l1, s1) = pair
        ag0, ag1 = agent_id(l0, s0), agent_id(l1, s1)
        r1_0_rec = [ans_obj.record(view, l0, s0, q) for q in questions]
        r1_1_rec = [ans_obj.record(view, l1, s1, q) for q in questions]
        if any(r is None for r in r1_0_rec) or any(r is None for r in r1_1_rec):
            raise ValueError(f"Contract mismatch: missing Round-1 answers for {task} {pair_id} ({pair})")
        c0 = [clean_answer(r["ans"], task, q["question"]) for r, q in zip(r1_0_rec, questions)]
        c1 = [clean_answer(r["ans"], task, q["question"]) for r, q in zip(r1_1_rec, questions)]
        pt0 = np.array([int(r.get("pt", 0)) for r in r1_0_rec], dtype=float)
        pt1 = np.array([int(r.get("pt", 0)) for r in r1_1_rec], dtype=float)
        tot0 = np.array([int(r.get("pt", 0)) + int(r.get("ct", 0)) for r in r1_0_rec], dtype=float)
        tot1 = np.array([int(r.get("pt", 0)) + int(r.get("ct", 0)) for r in r1_1_rec], dtype=float)
        agree_mask = np.array([answers_agree(c0[i], c1[i], task, questions[i]["question"]) for i in range(n)], dtype=bool)

        # Branch A: Round-1 pair + scorer
        a_preds = cross_validated_answers(questions, list(zip(c0, c1)), [ag0, ag1], folds, seeds=seeds)
        # Enforce early lock on agreement
        for s in range(seeds):
            for i in range(n):
                if agree_mask[i]:
                    a_preds[s][i] = c0[i]
        a_f1, a_em = score_predictions(a_preds, gold)
        key_a = f"A{suffix}"
        branch_f1_vec[key_a], branch_em_vec[key_a], branch_preds[key_a] = a_f1, a_em, a_preds
        branches_out[key_a] = {
            "f1": round(100 * float(a_f1.mean()), 2),
            "em": round(100 * float(a_em.mean()), 2),
            "avg_calls": 2.0,
            "avg_total_tokens": round(float((tot0 + tot1).mean()), 1),
            "avg_read_tokens": round(float((pt0 + pt1).mean()), 1),
        }

        # Branch B: primary pair only (two extra LLMs when disagreeing)
        if extra_pair is not None:
            (el0, es0), (el1, es1) = extra_pair
            eag0, eag1 = agent_id(el0, es0), agent_id(el1, es1)
            e0_rec = [ans_obj.record(view, el0, es0, q) for q in questions]
            e1_rec = [ans_obj.record(view, el1, es1, q) for q in questions]
            if any(r is None for r in e0_rec) or any(r is None for r in e1_rec):
                raise ValueError(f"Contract mismatch: missing Branch B Round-1 answers for {task} ({extra_pair})")
            ec0 = [clean_answer(r["ans"], task, q["question"]) for r, q in zip(e0_rec, questions)]
            ec1 = [clean_answer(r["ans"], task, q["question"]) for r, q in zip(e1_rec, questions)]
            ept0 = np.array([int(r.get("pt", 0)) for r in e0_rec], dtype=float)
            ept1 = np.array([int(r.get("pt", 0)) for r in e1_rec], dtype=float)
            etot0 = np.array([int(r.get("pt", 0)) + int(r.get("ct", 0)) for r in e0_rec], dtype=float)
            etot1 = np.array([int(r.get("pt", 0)) + int(r.get("ct", 0)) for r in e1_rec], dtype=float)
            b_preds = cross_validated_answers(
                questions,
                [
                    [c0[i], c1[i]] if agree_mask[i] else [c0[i], c1[i], ec0[i], ec1[i]]
                    for i in range(n)
                ],
                [ag0, ag1, eag0, eag1],
                folds,
                seeds=seeds,
            )
            for s in range(seeds):
                for i in range(n):
                    if agree_mask[i]:
                        b_preds[s][i] = c0[i]
            b_f1, b_em = score_predictions(b_preds, gold)
            b_calls = np.where(agree_mask, 2.0, 4.0)
            b_tot = (tot0 + tot1) + np.where(agree_mask, 0.0, etot0 + etot1)
            b_read = (pt0 + pt1) + np.where(agree_mask, 0.0, ept0 + ept1)
            branch_f1_vec["B"], branch_em_vec["B"], branch_preds["B"] = b_f1, b_em, b_preds
            branches_out["B"] = {
                "f1": round(100 * float(b_f1.mean()), 2),
                "em": round(100 * float(b_em.mean()), 2),
                "avg_calls": round(float(b_calls.mean()), 3),
                "avg_total_tokens": round(float(b_tot.mean()), 1),
                "avg_read_tokens": round(float(b_read.mean()), 1),
            }

        # Branches C, D, E, F
        ev_d_map = {}
        ev_e_map = {}
        for br in run_branches:
            post0 = list(c0)
            post1 = list(c1)
            r2_tot = np.zeros(n, dtype=float)
            r2_read = np.zeros(n, dtype=float)
            for i, q in enumerate(questions):
                if agree_mask[i]:
                    continue
                rec0 = r2_map.get((task, pair_id, br, 0, q["qid"]))
                rec1 = r2_map.get((task, pair_id, br, 1, q["qid"]))
                if rec0 is None or rec1 is None:
                    raise ValueError(f"Missing Round-2 answer: task={task} pair={pair_id} branch={br} qid={q['qid']}")
                if rec0["view"] != view or rec1["view"] != view:
                    raise ValueError(f"View mismatch on {task} {br} {q['qid']}: {rec0['view']} vs {view}")
                post0[i] = clean_answer(rec0["ans"], task, q["question"])
                post1[i] = clean_answer(rec1["ans"], task, q["question"])
                r2_tot[i] = float(rec0.get("pt", 0)) + float(rec0.get("ct", 0)) + float(rec1.get("pt", 0)) + float(rec1.get("ct", 0))
                r2_read[i] = float(rec0.get("read", rec0.get("pt", 0))) + float(rec1.get("read", rec1.get("pt", 0)))
                if br == "D":
                    ev_d_map[i] = (tuple(rec0.get("evidence_self", [])), tuple(rec1.get("evidence_self", [])))
                elif br == "E":
                    ev_e_map[i] = (tuple(rec0.get("evidence_self", [])), tuple(rec1.get("evidence_self", [])))

            br_preds = cross_validated_answers(questions, list(zip(post0, post1)), [ag0, ag1], folds, seeds=seeds)
            for s in range(seeds):
                for i in range(n):
                    if agree_mask[i]:
                        br_preds[s][i] = c0[i]
                    elif answers_agree(post0[i], post1[i], task, questions[i]["question"]):
                        br_preds[s][i] = post0[i]
            br_f1, br_em = score_predictions(br_preds, gold)
            br_calls = np.where(agree_mask, 2.0, 4.0)
            br_tot = tot0 + tot1 + r2_tot
            br_read = pt0 + pt1 + r2_read
            key = f"{br}{suffix}"
            branch_f1_vec[key], branch_em_vec[key], branch_preds[key] = br_f1, br_em, br_preds
            branches_out[key] = {
                "f1": round(100 * float(br_f1.mean()), 2),
                "em": round(100 * float(br_em.mean()), 2),
                "avg_calls": round(float(br_calls.mean()), 3),
                "avg_total_tokens": round(float(br_tot.mean()), 1),
                "avg_read_tokens": round(float(br_read.mean()), 1),
            }
            fl = compute_flips(questions, gold, task, (c0, c1), (post0, post1), br_preds[0], agree_mask)
            fl["system"] = system_flips(a_preds[0], br_preds[0], gold, ~agree_mask)
            flips[key] = fl

        # KG-active subset where E evidence actually differed from D evidence
        kg_active_idx = [i for i in ev_e_map if i in ev_d_map and ev_e_map[i] != ev_d_map[i]]
        return agree_mask, kg_active_idx

    agree_mask, kg_active_idx = _eval_pair_suite("pair1", LOCKED_PAIRS[task], EXTRA_LLMS[task], ("C", "D", "E", "F"), suffix="")
    if include_pair2 and task in PAIR2:
        _eval_pair_suite("pair2", PAIR2[task], None, ("C", "D", "E"), suffix="2")

    # 1-agent baseline (same agent as G for apples-to-apples comparison) and Branch G
    g_llm, g_set = SINGLE_G_AGENT[task]
    g_r1_rec = [ans_obj.record(view, g_llm, g_set, q) for q in questions]
    if any(r is None for r in g_r1_rec):
        raise ValueError(f"Missing Round-1 answers for 1-agent/G ({task} {g_llm}/{g_set})")
    g_r1_ans = [clean_answer(r["ans"], task, q["question"]) for r, q in zip(g_r1_rec, questions)]
    g_r1_pt = np.array([int(r.get("pt", 0)) for r in g_r1_rec], dtype=float)
    g_r1_tot = np.array([int(r.get("pt", 0)) + int(r.get("ct", 0)) for r in g_r1_rec], dtype=float)
    one_f1 = np.array([f1_score(g_r1_ans[i], gold[i]) for i in range(n)], dtype=float)
    one_em = np.array([exact_match(g_r1_ans[i], gold[i]) for i in range(n)], dtype=float)
    branch_f1_vec["1agent"], branch_em_vec["1agent"] = one_f1, one_em
    branches_out["1agent"] = {
        "agent": f"{g_llm}/{g_set}",
        "f1": round(100 * float(one_f1.mean()), 2),
        "em": round(100 * float(one_em.mean()), 2),
        "avg_calls": 1.0,
        "avg_total_tokens": round(float(g_r1_tot.mean()), 1),
        "avg_read_tokens": round(float(g_r1_pt.mean()), 1),
    }

    g_r2_ans = []
    g_r2_tot = np.zeros(n, dtype=float)
    g_r2_read = np.zeros(n, dtype=float)
    for i, q in enumerate(questions):
        rec = r2_map.get((task, "single", "G", 0, q["qid"]))
        if rec is None:
            raise ValueError(f"Missing Branch G answer: task={task} qid={q['qid']}")
        g_r2_ans.append(clean_answer(rec["ans"], task, q["question"]))
        g_r2_tot[i] = float(rec.get("pt", 0)) + float(rec.get("ct", 0))
        g_r2_read[i] = float(rec.get("read", rec.get("pt", 0)))
    g_f1 = np.array([f1_score(g_r2_ans[i], gold[i]) for i in range(n)], dtype=float)
    g_em = np.array([exact_match(g_r2_ans[i], gold[i]) for i in range(n)], dtype=float)
    branch_f1_vec["G"], branch_em_vec["G"] = g_f1, g_em
    branches_out["G"] = {
        "agent": f"{g_llm}/{g_set}",
        "f1": round(100 * float(g_f1.mean()), 2),
        "em": round(100 * float(g_em.mean()), 2),
        "avg_calls": 2.0,
        "avg_total_tokens": round(float((g_r1_tot + g_r2_tot).mean()), 1),
        "avg_read_tokens": round(float((g_r1_pt + g_r2_read).mean()), 1),
    }

    # Optional saved Router 24 / Router 8 predictions
    r24_spec = "original" if TASKS[task]["lang"] == "en" else "original_e5"
    for rkey, pool, spec, calls in (("router24", "team24", r24_spec, 48.0), ("router8", "lean8", r24_spec, 16.0)):
        loaded = _try_load_router_f1(task_dir, task, view, pool, spec, gold, questions)
        if loaded is not None:
            rf1, rem = loaded
            branch_f1_vec[rkey], branch_em_vec[rkey] = rf1, rem
            branches_out[rkey] = {
                "f1": round(100 * float(rf1.mean()), 2),
                "em": round(100 * float(rem.mean()), 2),
                "avg_calls": calls,
            }

    # Paired bootstrap CIs (passage-clustered)
    comp_pairs = [
        ("E-B", "E", "B"),
        ("D-B", "D", "B"),
        ("C-B", "C", "B"),
        ("E-D", "E", "D"),
        ("D-C", "D", "C"),
        ("C-F", "C", "F"),
        ("B-A", "B", "A"),
        ("E-G", "E", "G"),
        ("G-1agent", "G", "1agent"),
        ("E-router24", "E", "router24"),
        ("E-router8", "E", "router8"),
    ]
    if include_pair2 and task in PAIR2:
        comp_pairs += [("E2-B", "E2", "B"), ("C2-B", "C2", "B"), ("E2-D2", "E2", "D2")]

    comparisons = {}
    for label, lhs, rhs in comp_pairs:
        if lhs in branch_f1_vec and rhs in branch_f1_vec:
            comparisons[label] = boot(branch_f1_vec[lhs] - branch_f1_vec[rhs], groups, n=n_boot, seed=0)

    # KG-active subset delta for E - D
    kg_active_delta = None
    if kg_active_idx and "E" in branch_f1_vec and "D" in branch_f1_vec:
        idx = np.array(kg_active_idx, dtype=int)
        kg_active_delta = {
            "n_questions": int(len(idx)),
            "E_f1": round(100 * float(branch_f1_vec["E"][idx].mean()), 2),
            "D_f1": round(100 * float(branch_f1_vec["D"][idx].mean()), 2),
            "E_minus_D": boot(branch_f1_vec["E"][idx] - branch_f1_vec["D"][idx], [groups[i] for i in idx], n=n_boot, seed=0),
        }

    # ViMQA yes/no vs non-yes/no breakdown (+ always-"đúng" baseline)
    vimqa_breakdown = None
    if task == "vimqa":
        yn_idx = [i for i, q in enumerate(questions) if is_vi_yes_no_question(q["question"])]
        non_yn_idx = [i for i in range(n) if i not in set(yn_idx)]
        always_dung = round(100 * float(np.mean([f1_score("đúng", gold[i]) for i in yn_idx])), 2) if yn_idx else 0.0
        vimqa_breakdown = {
            "n_yesno": len(yn_idx),
            "n_non_yesno": len(non_yn_idx),
            "always_dung_f1_on_yesno": always_dung,
            "by_branch": {
                k: {
                    "yesno_f1": round(100 * float(v[yn_idx].mean()), 2) if yn_idx else None,
                    "non_yesno_f1": round(100 * float(v[non_yn_idx].mean()), 2) if non_yn_idx else None,
                }
                for k, v in branch_f1_vec.items()
            },
        }

    return {
        "task": task,
        "view": view,
        "n_questions": n,
        "n_passages": len(set(groups)),
        "agree_rate": round(float(agree_mask.mean()), 4),
        "n_disagree": int((~agree_mask).sum()),
        "branches": branches_out,
        "comparisons_f1_ci": comparisons,
        "kg_active_e_minus_d": kg_active_delta,
        "flips": flips,
        "vimqa_breakdown": vimqa_breakdown,
    }


def stop_condition_verdict(results):
    """Plan §6: Stop & discuss if C, D, and E ALL have 95% CI strictly < 0 vs B on BOTH HotpotQA & ViMQA."""
    if not all(t in results for t in MAIN_TASKS):
        return {"status": "INCOMPLETE", "reason": "Missing hotpotqa or vimqa results"}
    all_neg = True
    details = {}
    for t in MAIN_TASKS:
        t_res = {}
        for br in ("C", "D", "E"):
            ci = results[t]["comparisons_f1_ci"].get(f"{br}-B")
            t_res[f"{br}-B"] = ci
            if ci is None or ci[2] >= 0.0:
                all_neg = False
        details[t] = t_res
    # Ensure D-B is computed via caller or checked accurately; compute verdict clearly
    return {
        "status": "STOP_AND_DISCUSS" if all_neg else "PROCEED_TO_MOI2",
        "details": details,
        "reason": (
            "C, D, E đều thua B (đầu trên CI 95% < 0) trên cả HotpotQA và ViMQA — cần họp nhóm chọn lại hệ thống chính trước Mới 2."
            if all_neg
            else "Ít nhất một nhánh trao đổi không thua rõ B trên HotpotQA hoặc ViMQA — đủ điều kiện tiến tới Mới 2 sau khi rà soát."
        ),
    }


def render_markdown(summary):
    lines = ["# Báo cáo Đánh giá Mới 1 (Hệ thống 2 agent trao đổi)", ""]
    v = summary["stop_verdict"]
    lines.append(f"**Kết luận điều kiện dừng (Plan §6):** `{v['status']}` — {v['reason']}")
    lines.append("")
    for task, res in summary["tasks"].items():
        lines.append(f"## {task} (`n={res['n_questions']}`, đồng thuận vòng 1: `{100*res['agree_rate']:.1f}%`, bất đồng: `{res['n_disagree']}`)")
        lines.append("")
        lines.append("| Nhánh | F1 | EM | Call TB | Tổng token (pt+ct) TB | Read token TB |")
        lines.append("| :-- | --: | --: | --: | --: | --: |")
        for k, b in res["branches"].items():
            lines.append(
                f"| `{k}` | {b['f1']:.2f} | {b['em']:.2f} | {b['avg_calls']} | "
                f"{b.get('avg_total_tokens', '-')} | {b.get('avg_read_tokens', '-')} |"
            )
        lines.append("")
        lines.append("**So sánh cặp (bootstrap 95% theo bài đọc, điểm F1):**")
        for lbl, ci in res["comparisons_f1_ci"].items():
            lines.append(f"- `{lbl}`: {fmt_ci(ci)}")
        if res["kg_active_e_minus_d"]:
            ka = res["kg_active_e_minus_d"]
            lines.append(f"- **Tập con KG hoạt động khác TF-IDF (`n={ka['n_questions']}`):** E={ka['E_f1']:.2f}, D={ka['D_f1']:.2f}, `E-D` = {fmt_ci(ka['E_minus_D'])}")
        if res["vimqa_breakdown"]:
            vb = res["vimqa_breakdown"]
            lines.append("")
            lines.append(f"**Tách nhóm ViMQA:** đúng/không `n={vb['n_yesno']}` (luôn trả lời `đúng` = `{vb['always_dung_f1_on_yesno']:.2f}`), câu khác `n={vb['n_non_yesno']}`")
        lines.append("")
        lines.append("| Nhánh | Agent 0 (sai→đúng / đúng→sai F1) | Agent 1 (sai→đúng / đúng→sai F1) | Hệ thống vs A (sai→đúng / đúng→sai F1) | Đồng thuận sau R2 |")
        lines.append("| :-- | :-- | :-- | :-- | --: |")
        for k, fl in res["flips"].items():
            a0, a1, sy = fl["agents"]["agent_0"], fl["agents"]["agent_1"], fl["system"]
            lines.append(
                f"| `{k}` | +{a0['wrong_to_right_f1']} / -{a0['right_to_wrong_f1']} (theo bạn: {a0['switched_to_peer']}) | "
                f"+{a1['wrong_to_right_f1']} / -{a1['right_to_wrong_f1']} (theo bạn: {a1['switched_to_peer']}) | "
                f"+{sy['wrong_to_right_f1']} / -{sy['right_to_wrong_f1']} | {fl['system_r2_agree_after']}/{fl['n_disagree']} |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="", help="Path to frozen validation dataset (auto-detects /kaggle/input/* if empty)")
    p.add_argument("--work", required=True, help="Path to Mới 1 output folder")
    p.add_argument("--tasks", default=",".join(ORDER))
    p.add_argument("--include_pair2", type=int, default=1, choices=[0, 1])
    p.add_argument("--id_file", default=os.path.join(ROOT, "plan_he_thong_moi", "so_lieu", "id_tap_hien_tai.json"))
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--n_boot", type=int, default=4000)
    a = p.parse_args()

    tasks = [t.strip() for t in a.tasks.split(",") if t.strip()]
    task_dirs = locate_task_dirs(a.data_dir, tasks)
    r2_map = load_round2(a.work)
    id_map = read_json(a.id_file) if a.id_file and os.path.exists(a.id_file) else None

    results = {}
    for task in tasks:
        results[task] = evaluate_task(
            task, task_dirs[task], r2_map, id_map, include_pair2=bool(a.include_pair2), seeds=a.seeds, n_boot=a.n_boot
        )
    # Also check exact D-B is in comp_pairs when writing eval_summary.json
    summary = {
        "tasks": results,
        "stop_verdict": stop_condition_verdict(results),
    }
    write_json(summary, os.path.join(a.work, "eval_summary.json"))
    md = render_markdown(summary)
    with open(os.path.join(a.work, "eval_report.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(f"[eval_moi1] wrote {os.path.join(a.work, 'eval_summary.json')} and eval_report.md | verdict={summary['stop_verdict']['status']}")


if __name__ == "__main__":
    main()
