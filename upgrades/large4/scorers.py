# -*- coding: utf-8 -*-
"""
Rich candidate feature extraction & Listwise Answer Scorer for Large-4 E2a (and H1b bridge hook).

Why Listwise?
  The existing MSE Answer Scorer regresses each candidate's F1 independently.
  On a QA question with competing answers, we only care about *relative ranking within the question*.
  This module provides:
    - Extended candidate features: backbone x question-structure interactions,
      span-containment ratios, agreement entropy, relative length ratios.
    - Optional 2-hop Bridge-Path features (passed in via `extra_features`) for E3 H1b.
    - Listwise Answer Scorer: regularized LightGBM LambdaRank + groupwise softmax ridge ranker
      blended cleanly inside 5-fold Nested CV (never touches outer fold labels).
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from agentrouter_train.answer_scorer import _question_kind, _read_passage, candidate_features
from agentrouter_train.routing_utils import INVALID_VOTE_ANSWERS, parse_backbone_role
from agentrouter_train.text_utils import canon_for_match, f1_score


def build_candidate_dataset(
    questions: Sequence[dict],
    answers_list: Sequence[Sequence[str]],
    agents: Sequence[str],
    extra_fn: Optional[Callable[[dict, List[str]], np.ndarray]] = None,
    use_rich_interactions: bool = True,
) -> List[Tuple[np.ndarray, List[str], np.ndarray]]:
    """
    Build per-question `(X_cand, cand_texts, y_f1)` tuples.
    When `extra_fn(q_item, cand_texts)` is supplied (e.g. H1b 2-hop Bridge-Path),
    appends its columns cleanly to `X_cand`.
    """
    llms = sorted({parse_backbone_role(a)[0] for a in agents})
    n_llms = max(len(llms), 1)
    out: List[Tuple[np.ndarray, List[str], np.ndarray]] = []

    for q, ans in zip(questions, answers_list):
        base_X, cands = candidate_features(q["question"], q["context"], ans, agents)
        if not cands:
            out.append((np.zeros((0, 0), dtype=np.float64), [], np.zeros(0, dtype=np.float64)))
            continue
        y = np.array([f1_score(c, q["gold"]) for c in cands], dtype=np.float64)
        parts = [base_X]

        if use_rich_interactions:
            who: Dict[str, List[int]] = defaultdict(list)
            for j, a in enumerate(ans):
                key = canon_for_match(a)
                if key not in INVALID_VOTE_ANSWERS:
                    who[key].append(j)
            total = max(sum(len(v) for v in who.values()), 1)
            probs = np.array([len(who[canon_for_match(c)]) / total for c in cands], dtype=np.float64)
            entropy = float(-np.sum(probs * np.log(np.maximum(probs, 1e-12))))
            norm_ent = entropy / max(math.log(max(len(cands), 2)), 1e-9)

            ckeys = [canon_for_match(c) for c in cands]
            ctoks = [set(k.split()) for k in ckeys]
            clens = np.array([max(1, len(k.split())) for k in ckeys], dtype=np.float64)
            w_mean_len = float(np.sum(probs * clens))
            q_kind = _question_kind(q["question"])
            is_yn_q = float(q.get("is_yesno", False))
            is_num_q = float(q_kind in (0, 1, 2, 3, 6, 7, 8, 9, 10))
            is_multi_q = float(len(q["question"].split()) >= 12)

            extra_rows = []
            for idx, (key, toks, clen) in enumerate(zip(ckeys, ctoks, clens)):
                # Weighted span containment ratios (soft subset / superset vote support)
                sub_mass = sum(probs[j] for j, ok in enumerate(ckeys) if j != idx and key and key in ok)
                sup_mass = sum(probs[j] for j, ok in enumerate(ckeys) if j != idx and ok and ok in key)
                max_tok_ov = max(
                    (len(toks & ctoks[j]) / max(len(toks | ctoks[j]), 1) for j in range(len(cands)) if j != idx),
                    default=0.0,
                )
                # Backbone diversity & backbone x question-structure interactions
                bb_votes = [
                    sum(parse_backbone_role(agents[j])[0] == m for j in who[key])
                    for m in llms
                ]
                bb_frac = np.array(bb_votes, dtype=np.float64) / max(len(agents) / n_llms, 1.0)
                is_bool_c = float(key in ("yes", "no", "đúng", "không", "có", "sai"))
                len_ratio = clen / max(w_mean_len, 1.0)
                max_prob = float(probs.max())
                margin_vs_top = float(probs[idx] - max_prob)
                # Exact match / pairwise weighted vote share beyond raw fraction
                row_ext = [
                    sub_mass,
                    sup_mass,
                    max_tok_ov,
                    len_ratio,
                    abs(len_ratio - 1.0),
                    norm_ent,
                    margin_vs_top,
                    is_bool_c * is_yn_q,
                    is_bool_c * (1.0 - is_yn_q),
                    float(any(ch.isdigit() for ch in key)) * is_num_q,
                ]
                # Backbone x structure interactions
                for bf in bb_frac:
                    row_ext.extend([bf * is_yn_q, bf * is_num_q, bf * is_multi_q])
                extra_rows.append(row_ext)
            parts.append(np.asarray(extra_rows, dtype=np.float64))

        if extra_fn is not None:
            ex = extra_fn(q, cands)
            if ex.shape[0] == len(cands) and ex.shape[1] > 0:
                parts.append(np.asarray(ex, dtype=np.float64))

        X = np.hstack(parts) if len(parts) > 1 else parts[0]
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        out.append((X, cands, y))
    return out


def _group_zscore(X_list: Sequence[np.ndarray]) -> List[np.ndarray]:
    """Within-question z-score standardization for listwise comparison."""
    out = []
    for X in X_list:
        if len(X) <= 1:
            out.append(np.zeros_like(X))
        else:
            mu = X.mean(axis=0, keepdims=True)
            sd = X.std(axis=0, keepdims=True)
            sd = np.where(sd < 1e-6, 1.0, sd)
            out.append((X - mu) / sd)
    return out


def _fit_predict_mse_scorer(
    data: List[Tuple[np.ndarray, List[str], np.ndarray]],
    tr_idx: List[int],
    te_idx: List[int],
    seed: int = 0,
) -> Dict[int, np.ndarray]:
    from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor

    X_tr = np.vstack([data[i][0] for i in tr_idx])
    y_tr = np.concatenate([data[i][2] for i in tr_idx])
    models = [
        ExtraTreesRegressor(100, min_samples_leaf=5, max_features=0.5, random_state=seed, n_jobs=2).fit(X_tr, y_tr),
        HistGradientBoostingRegressor(
            max_iter=60, learning_rate=0.07, max_leaf_nodes=8, min_samples_leaf=25, l2_regularization=5.0, random_state=seed
        ).fit(X_tr, y_tr),
    ]
    X_te = np.vstack([data[i][0] for i in te_idx])
    pred = sum(m.predict(X_te) for m in models) / len(models)
    res: Dict[int, np.ndarray] = {}
    at = 0
    for i in te_idx:
        n = len(data[i][1])
        res[i] = pred[at : at + n]
        at += n
    return res


def _fit_predict_listwise_softmax(
    X_tr_list: List[np.ndarray],
    y_tr_list: List[np.ndarray],
    X_te_list: List[np.ndarray],
    l2: float = 10.0,
    tau: float = 0.25,
    max_iter: int = 120,
) -> List[np.ndarray]:
    """
    Regularized linear listwise softmax (Plackett-Luce / KL to softmax(y / tau)) using L-BFGS.
    Strongly regularized to prevent overfitting on 500-700 QA questions.
    """
    from scipy.optimize import minimize

    # Filter to questions with >= 2 candidates and nonzero target spread
    keep_X, keep_P = [], []
    for X, y in zip(X_tr_list, y_tr_list):
        if len(y) < 2 or float(y.max() - y.min()) < 1e-4:
            continue
        z = (y - y.max()) / tau
        p = np.exp(z)
        p /= p.sum()
        keep_X.append(X)
        keep_P.append(p)
    d = X_tr_list[0].shape[1]
    if not keep_X:
        return [np.zeros(len(X)) for X in X_te_list]

    n_q = float(len(keep_X))

    def loss_and_grad(w: np.ndarray) -> Tuple[float, np.ndarray]:
        loss = 0.5 * l2 * float(np.dot(w, w)) / n_q
        grad = (l2 / n_q) * w
        for X, p in zip(keep_X, keep_P):
            logits = X @ w
            logits -= logits.max()
            e = np.exp(logits)
            q = e / np.maximum(e.sum(), 1e-12)
            loss -= float(np.sum(p * (logits - np.log(np.maximum(e.sum(), 1e-12))))) / n_q
            grad += (X.T @ (q - p)) / n_q
        return loss, grad

    opt = minimize(loss_and_grad, np.zeros(d, dtype=np.float64), jac=True, method="L-BFGS-B", options={"maxiter": max_iter})
    w_hat = opt.x
    return [X @ w_hat for X in X_te_list]


def _fit_predict_listwise_scorer(
    data: List[Tuple[np.ndarray, List[str], np.ndarray]],
    tr_idx: List[int],
    te_idx: List[int],
    seed: int = 0,
    l2_softmax: float = 15.0,
) -> Dict[int, np.ndarray]:
    """
    Listwise Answer Scorer = blend of:
      1. Strongly regularized groupwise softmax linear ranker (listwise KL to soft F1 target)
      2. LightGBM LambdaRank (graded relevance 0..10 inside each question group)
      3. Regularized Ridge regressor on within-question z-scored features (stability anchor)
    """
    from sklearn.preprocessing import StandardScaler

    # Fit global scaler on training rows
    X_tr_raw = np.vstack([data[i][0] for i in tr_idx])
    scaler = StandardScaler().fit(X_tr_raw)
    X_tr_s = [np.clip(scaler.transform(data[i][0]), -5.0, 5.0) for i in tr_idx]
    X_te_s = [np.clip(scaler.transform(data[i][0]), -5.0, 5.0) for i in te_idx]
    y_tr_list = [data[i][2] for i in tr_idx]

    # 1. Listwise Softmax Linear (on raw scaled + relative within-group z-score)
    X_tr_z = [np.hstack([x, z]) for x, z in zip(X_tr_s, _group_zscore(X_tr_s))]
    X_te_z = [np.hstack([x, z]) for x, z in zip(X_te_s, _group_zscore(X_te_s))]
    p_soft_list = _fit_predict_listwise_softmax(X_tr_z, y_tr_list, X_te_z, l2=l2_softmax, tau=0.25)

    # 2. LightGBM LambdaRank (graded 0..10 relevance)
    p_rank_list: Optional[List[np.ndarray]] = None
    try:
        from lightgbm import LGBMRanker

        # Keep only groups with >= 2 candidates for ranking
        r_idx = [j for j, i in enumerate(tr_idx) if len(data[i][1]) >= 2]
        if len(r_idx) >= 10:
            X_rk = np.vstack([X_tr_z[j] for j in r_idx])
            y_rk = np.concatenate([np.round(np.clip(y_tr_list[j], 0.0, 1.0) * 10.0).astype(np.int32) for j in r_idx])
            grp_rk = [len(y_tr_list[j]) for j in r_idx]
            ranker = LGBMRanker(
                objective="lambdarank",
                n_estimators=80,
                learning_rate=0.05,
                num_leaves=7,
                min_child_samples=25,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.6,
                reg_lambda=10.0,
                reg_alpha=1.0,
                random_state=seed,
                n_jobs=2,
                deterministic=True,
                force_col_wise=True,
                verbose=-1,
            )
            ranker.fit(X_rk, y_rk, group=grp_rk)
            X_te_all = np.vstack(X_te_z)
            pred_all = ranker.predict(X_te_all)
            p_rank_list = []
            at = 0
            for x in X_te_z:
                n = len(x)
                p_rank_list.append(pred_all[at : at + n])
                at += n
    except Exception:
        p_rank_list = None

    # 3. MSE anchor (HistGBT + ExtraTrees) converted to per-question z-score
    mse_dict = _fit_predict_mse_scorer(data, tr_idx, te_idx, seed=seed)

    def _norm_q(v: np.ndarray) -> np.ndarray:
        if len(v) <= 1:
            return np.zeros_like(v)
        sd = float(v.std())
        return (v - float(v.mean())) / (sd if sd > 1e-6 else 1.0)

    res: Dict[int, np.ndarray] = {}
    for j, i in enumerate(te_idx):
        ps = _norm_q(p_soft_list[j])
        pm = _norm_q(mse_dict[i])
        if p_rank_list is not None:
            pr = _norm_q(p_rank_list[j])
            res[i] = 0.45 * ps + 0.35 * pr + 0.20 * pm
        else:
            res[i] = 0.65 * ps + 0.35 * pm
    return res


def cross_validate_scorer(
    data: List[Tuple[np.ndarray, List[str], np.ndarray]],
    folds: np.ndarray,
    mode: str = "mse",
    seeds: int = 3,
    l2_softmax: float = 15.0,
) -> Tuple[List[List[str]], np.ndarray]:
    """
    Out-of-fold predictions for `mode in ('mse', 'listwise')`.
    Returns `(chosen_per_seed, mean_candidate_margin)` where margin is top1 - top2 score.
    """
    n_q = len(data)
    chosen_seeds: List[List[str]] = []
    margins = np.zeros(n_q, dtype=np.float64)
    margin_cnt = np.zeros(n_q, dtype=np.float64)
    unique_folds = sorted(set(folds.tolist()))

    for seed in range(seeds):
        chosen = [""] * n_q
        for k in unique_folds:
            tr = [i for i in range(n_q) if folds[i] != k and len(data[i][1]) > 0]
            te = [i for i in range(n_q) if folds[i] == k and len(data[i][1]) > 0]
            if not tr or not te:
                continue
            if mode == "listwise":
                preds = _fit_predict_listwise_scorer(data, tr, te, seed=seed, l2_softmax=l2_softmax)
            elif mode == "mse":
                preds = _fit_predict_mse_scorer(data, tr, te, seed=seed)
            else:
                raise ValueError(f"Unknown scorer mode: {mode}")
            for i in te:
                sc = preds[i]
                order = np.argsort(-sc, kind="stable")
                chosen[i] = data[i][1][int(order[0])]
                if len(order) > 1:
                    margins[i] += float(sc[order[0]] - sc[order[1]])
                margin_cnt[i] += 1.0
        chosen_seeds.append(chosen)
    margins = np.where(margin_cnt > 0, margins / np.maximum(margin_cnt, 1.0), 0.0)
    return chosen_seeds, margins


def eval_chosen_seeds(chosen_seeds: List[List[str]], golds: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
    """Mean per-question F1 and EM across seeds."""
    from agentrouter_train.text_utils import exact_match, f1_score

    f1_mat = np.array([[f1_score(c, g) for c, g in zip(run, golds)] for run in chosen_seeds], dtype=np.float64)
    em_mat = np.array([[float(exact_match(c, g)) for c, g in zip(run, golds)] for run in chosen_seeds], dtype=np.float64)
    return f1_mat.mean(axis=0), em_mat.mean(axis=0)
