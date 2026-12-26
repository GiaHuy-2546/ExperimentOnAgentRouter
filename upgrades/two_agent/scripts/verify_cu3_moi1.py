# -*- coding: utf-8 -*-
"""
Local CPU verification suite for Cũ 3 (scripts/run_big_llm.py) and Mới 1
(debate_config, debate_evidence, debate_prompts, moi1_worker, run_moi1, eval_moi1, Kaggle notebooks).

Run:
    python upgrades/two_agent/scripts/verify_cu3_moi1.py
"""
import ast
import json
import os
import py_compile
import random
import shutil
import subprocess
import sys
import tempfile
import types
import zipfile
from pathlib import Path

import nbformat
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
ROOT, OWN = REPO / "improved", REPO / "upgrades" / "two_agent"
sys.path[:0] = [str(OWN / "scripts"), str(OWN), str(ROOT), str(ROOT / "scripts")]

import run_big_llm as cu3
import run_moi1
import eval_moi1
from agentrouter_train.batch_prompts import (
    BASE_LLMS, REASON, finish_reply, parse_answer, parse_reasoning,
)
from two_agent_lib.debate_config import (
    EXTRA_LLMS, LOCKED_PAIRS, ORDER, PAIR2, SINGLE_G_AGENT, VIEW, answers_agree,
)
from two_agent_lib.debate_evidence import (
    EntityPairGraph, TfidfSentenceIndex, diagnose_evidence_overlap, select_kg_evidence, split_sentences,
)
from two_agent_lib.debate_prompts import round2_messages


def section(name):
    print(f"\n=== {name} ===")


def test_py_compile():
    section("1. py_compile all created/modified scripts")
    files = [
        ROOT / "agentrouter_train" / "__init__.py",
        OWN / "two_agent_lib" / "debate_config.py",
        OWN / "two_agent_lib" / "debate_evidence.py",
        OWN / "two_agent_lib" / "debate_prompts.py",
        ROOT / "scripts" / "run_big_llm.py",
        OWN / "scripts" / "moi1_worker.py",
        OWN / "scripts" / "run_moi1.py",
        OWN / "scripts" / "eval_moi1.py",
    ]
    for f in files:
        py_compile.compile(str(f), doraise=True)
        print(f"  OK {f.relative_to(REPO)}")


def test_cu3():
    section("2. Cũ 3 (run_big_llm.py) CLI + Work resume + Sample + batches + score")
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_big_llm.py"), "--help"], capture_output=True, text=True)
    assert r.returncode == 0, f"--help failed: {r.stderr}"
    assert "--streams" in r.stdout and "--dtype" in r.stdout
    print("  OK --help exits 0 without transformers")

    # Sample logits processor: deterministic + NaN guard
    logits = torch.tensor([[1.0, 2.0, 3.0], [0.5, 1.5, 2.5]])
    s1 = cu3.Sample(0.3, 42)
    s2 = cu3.Sample(0.3, 42)
    o1 = s1(None, logits.clone())
    o2 = s2(None, logits.clone())
    assert torch.allclose(o1, o2), "Sample must be deterministic with fixed seed"
    try:
        cu3.Sample(0.3, 0)(None, torch.tensor([[float("nan"), float("nan")]]))
        raise AssertionError("Sample should raise FloatingPointError on all-NaN row")
    except FloatingPointError:
        pass
    print("  OK Sample deterministic & NaN guard")

    # _resolve_end_ids skips missing specials and unk_token_id
    fake_tok = types.SimpleNamespace(
        pad_token_id=0, eos_token_id=1, unk_token_id=2,
        get_vocab=lambda: {"<|im_end|>": 10},
        convert_tokens_to_ids=lambda s: 10 if s == "<|im_end|>" else 2,
    )
    pad, ends = cu3._resolve_end_ids(fake_tok)
    assert pad == 0 and ends == [0, 1, 10], f"Unexpected ends: {ends}"
    print("  OK _resolve_end_ids ignores missing special tokens & unk")

    # batches() length sorting & budget respect
    fake_eng = types.SimpleNamespace(max_rows=3, budget=20)
    items = [("a", [1] * 10, 0), ("b", [1] * 9, 0), ("c", [1] * 8, 0), ("d", [1] * 4, 0), ("e", [1] * 3, 0)]
    bs = cu3.Engine.batches(fake_eng, items)
    assert len(bs) == 3, f"Expected 3 batches, got {len(bs)}: {[[x[0] for x in b] for b in bs]}"
    assert all(len(b) <= 3 for b in bs)
    print("  OK batches() sorting & padding budget")

    # Work resume deduplication across two reloads
    with tempfile.TemporaryDirectory() as td:
        w = cu3.Work(td, "qwen3p5_9b", 9e18, include_kaggle_input=False)
        rows = [
            {"task": "hotpotqa", "set": "raw", "qid": "q1", "ans": "Paris", "pt": 10, "ct": 2},
            {"task": "hotpotqa", "set": "raw", "qid": "q2", "ans": "London", "pt": 10, "ct": 2},
        ]
        w.write(rows, "hotpotqa", "raw")
        w.write([rows[0]], "hotpotqa", "raw")  # simulate duplicate line
        w2 = cu3.Work(td, "qwen3p5_9b", 9e18, include_kaggle_input=False)
        w3 = cu3.Work(td, "qwen3p5_9b", 9e18, include_kaggle_input=False)
        fpath = Path(td) / "answers" / "qwen3p5_9b__hotpotqa_raw.jsonl"
        lines = [ln for ln in fpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == 2 and len(w3.got) == 2, f"Expected 2 dedup lines, got {len(lines)}"
        print("  OK Work resume deduplicates cleanly across reloads")

        # score() with ViMQA yes/no normalization
        w_vi = cu3.Work(td, "qwen3p5_9b", 9e18, include_kaggle_input=False)
        w_vi.got[("vimqa", "raw", "v1")] = {"ans": "có"}
        w_vi.got[("vimqa", "reason", "v1")] = {"ans": "sai"}
        sc = cu3.score(w_vi, "vimqa", [{"qid": "v1", "question": "Hà Nội là thủ đô phải không?", "gold": "đúng"}])
        assert abs(sc["raw"]["f1"] - 100.0) < 1e-4 and sc["raw"]["em"] == 100.0 and sc["reason"]["f1"] == 0.0, sc
        print("  OK score() normalizes ViMQA yes/no")

        # .zip resume test (both answers/... and cu_3/answers/... layouts, zero duplicates)
        fake_in = Path(td) / "kaggle_input"
        fake_in.mkdir()
        zp_flat = fake_in / "cu_3_FULL.zip"
        with zipfile.ZipFile(zp_flat, "w") as zf:
            zf.writestr("answers/qwen3p5_9b__hotpotqa_raw.jsonl", "\n".join(json.dumps(r) for r in rows) + "\n")
        zp_nested = fake_in / "cu_3_TEST.zip"
        with zipfile.ZipFile(zp_nested, "w") as zf:
            zf.writestr("cu_3/answers/qwen3p5_9b__hotpotqa_raw.jsonl", json.dumps(rows[0]) + "\n")
        work_dir = Path(td) / "cu_3"
        w_zip = cu3.Work(str(work_dir), "qwen3p5_9b", 9e18, include_kaggle_input=True, kaggle_input_root=str(fake_in))
        assert len(w_zip.got) == 2, f"Expected 2 dedup zip records, got {len(w_zip.got)}"
        print("  OK Work resumes cleanly from flat & nested .zip archives without duplicates")


def test_evidence():
    section("3. Mới 1 evidence selector (REL invariance, fallback, overlap diagnostics)")
    question = "Which country was the director of Sunrise Film born in?"
    view_text = (
        "Title: Sunrise Film\n"
        "Sunrise Film is a 2010 drama directed by Jean Dupont. It premiered in Lyon.\n\n"
        "Title: Jean Dupont\n"
        "Jean Dupont is a filmmaker born in Brussels, Belgium. He studied art in Paris."
    )
    sents = split_sentences(view_text)
    assert len(sents) >= 3
    tf = TfidfSentenceIndex(question, sents)

    ents_base = [
        {"id": "Sunrise Film", "type": "WORK_OF_ART", "mentions": 2},
        {"id": "Jean Dupont", "type": "PERSON", "mentions": 2},
        {"id": "Belgium", "type": "GPE", "mentions": 1},
        {"id": "France", "type": "GPE", "mentions": 1},
        {"id": "verb:direct", "type": "REL", "mentions": 1},
        {"id": "verb:born", "type": "REL", "mentions": 1},
    ]
    inc_base = [
        ("Sunrise Film", "verb:direct", "inc:src"),
        ("verb:direct", "Jean Dupont", "inc:tgt"),
        ("Jean Dupont", "verb:born", "inc:src"),
        ("verb:born", "Belgium", "inc:tgt"),
    ]
    triples_base = [
        ("Sunrise Film", "verb:direct", "Jean Dupont"),
        ("Jean Dupont", "verb:born", "Belgium"),
    ]
    # Perturb every REL node ID and predicate name
    ents_alt = [
        dict(e, id="verb:RANDOM_A" if e["id"] == "verb:direct" else "verb:RANDOM_B" if e["id"] == "verb:born" else e["id"])
        for e in ents_base
    ]
    inc_alt = [
        (u.replace("verb:direct", "verb:RANDOM_A").replace("verb:born", "verb:RANDOM_B"),
         v.replace("verb:direct", "verb:RANDOM_A").replace("verb:born", "verb:RANDOM_B"), t)
        for u, v, t in inc_base
    ]
    triples_alt = [
        ("Sunrise Film", "verb:TOTALLY_DIFFERENT_1", "Jean Dupont"),
        ("Jean Dupont", "verb:TOTALLY_DIFFERENT_2", "Belgium"),
    ]

    r1 = select_kg_evidence(question, "Belgium", sents, (ents_base, inc_base, triples_base), tfidf_index=tf, k=2, task="hotpotqa")
    r2 = select_kg_evidence(question, "Belgium", sents, (ents_alt, inc_alt, triples_alt), tfidf_index=tf, k=2, task="hotpotqa")
    r3 = select_kg_evidence(question, "Belgium", sents, (ents_alt, inc_alt), tfidf_index=tf, k=2, task="hotpotqa")  # 2-tuple fallback
    assert r1["kg_used"] and r1["kg_has_path"] and r1["indices"] == r2["indices"] == r3["indices"], (r1, r2, r3)
    print("  OK EntityPairGraph 100% invariant to REL node / predicate renaming (3-tuple & 2-tuple)")

    # Yes/no and unlinked answers fall back to TF-IDF
    r_yn = select_kg_evidence(question, "yes", sents, (ents_base, inc_base, triples_base), tfidf_index=tf, k=2, task="hotpotqa")
    r_un = select_kg_evidence(question, "ZzzUnknownXyz", sents, (ents_base, inc_base, triples_base), tfidf_index=tf, k=2, task="hotpotqa")
    assert (not r_yn["kg_used"]) and r_yn["fallback_to_tfidf"] and r_yn["fallback_reason"] == "yes_no_answer"
    assert (not r_un["kg_used"]) and r_un["fallback_to_tfidf"] and r_un["fallback_reason"] == "unlinked"
    print("  OK yes/no & unlinked answers fall back cleanly to TF-IDF")

    diag = diagnose_evidence_overlap(
        [{"qid": "q1", "question": question, "views": {"graph": view_text}}],
        ["Belgium"], ["France"], {"q1": (ents_base, inc_base, triples_base)},
        task="hotpotqa", gold_evidence_map={"q1": ["Jean Dupont is a filmmaker born in Brussels, Belgium."]}, k=2,
    )
    assert diag["n_disagree"] == 1 and diag["gold_recall_kg"] == 1.0, diag
    print(f"  OK diagnose_evidence_overlap: {diag}")


def test_prompts():
    section("4. Mới 1 Round-2 prompts (neutrality, omission rules, JSON round-trip)")
    forbidden = ("knowledge graph", "tf-idf", "tfidf", "đồ thị tri thức")
    for lang in ("en", "vi"):
        for kind in ("direct", REASON):
            s_c, u_c = round2_messages(lang, kind, "Q?", "Ctx.", "A1", peer_ans="A2")
            s_d, u_d = round2_messages(lang, kind, "Q?", "Ctx.", "A1", peer_ans="A2", self_evidence=["S1."], peer_evidence=["S2."])
            s_f, u_f = round2_messages(lang, kind, "Q?", "Ctx.", "A1")
            s_g, u_g = round2_messages(lang, kind, "Q?", "Ctx.", "A1", self_evidence=["S1."])

            for txt in (s_c, u_c, s_d, u_d, s_f, u_f, s_g, u_g):
                low = txt.lower()
                for bad in forbidden:
                    assert bad not in low, f"Forbidden keyword '{bad}' leaked into prompt ({lang}/{kind}): {txt}"
            assert "A2" in u_c and "A2" in u_d and "A2" not in u_f and "A2" not in u_g
            assert "S1." not in u_c and "S1." not in u_f and "S1." in u_d and "S1." in u_g
            assert "S2." in u_d and "S2." not in u_g

            # JSON parsing round-trip check
            if kind == "direct":
                rep = finish_reply("direct", "Paris", '"}')
                assert parse_answer(rep, lang) == "Paris"
            else:
                rep = finish_reply("reason", 'Check facts.", "answer": "Paris', '"}')
                assert parse_answer(rep, lang) == "Paris" and "Check facts" in parse_reasoning(rep)
    print("  OK all EN/VI direct/reason prompts neutral, C/D/E/F/G blocks exact, JSON round-trip passes")


def _make_synthetic_validation(root: Path, n_per_task: int = 30):
    """Create a realistic synthetic frozen validation directory covering all 4 tasks."""
    rng = random.Random(123)
    for task in ORDER:
        base_dir = root / "validation" / ("fill_vimqa" if task == "vimqa" else "fill_rest")
        tdir = base_dir / task
        tdir.mkdir(parents=True, exist_ok=True)
        (base_dir / "answers").mkdir(parents=True, exist_ok=True)

        view = VIEW[task]
        questions = []
        extract = {}
        ans_lines = []

        for i in range(n_per_task):
            gid = f"g{i // 2:03d}"
            qid = f"{task}_q{i:03d}"
            if task == "vimqa" and i % 3 == 0:
                q_text = f"Đạo diễn phim {i} sinh ở Bỉ phải không?"
                gold = "đúng" if i % 2 == 0 else "không"
                alt = "không" if gold == "đúng" else "đúng"
                ctx = f"Title: Phim {i}\nPhim {i} do Minh thực hiện. Minh sinh tại Brussels, Bỉ."
                chars = len(ctx)
            elif task == "newsqa":
                q_text = f"Where did event {i} happen?"
                gold = "Paris"
                alt = "Rome"
                # Mix short (<=3500, stored only under view='cut'!) and long (>3500, stored under 'full')
                pad = ("extra context sentence here. " * 140) if i % 2 == 0 else "short note."
                ctx = f"Title: Story {i}\nEvent {i} happened in Paris during spring. {pad} People also mentioned Rome."
                chars = len(ctx)
            else:
                q_text = f"Where was person {i} born?"
                gold = "Belgium"
                alt = "France"
                ctx = f"Title: Work {i}\nWork {i} was led by Person {i}. It opened in Lyon.\n\nTitle: Person {i}\nPerson {i} was born in Brussels, Belgium. He visited France."
                chars = len(ctx)

            q = {
                "qid": qid, "id": i, "split": "train", "question": q_text, "gold": gold,
                "context": ctx, "qtype": "", "chars": chars, "group": gid,
                "views": {view: ctx},
            }
            questions.append(q)
            extract[qid] = (
                [
                    {"id": f"Work {i}", "type": "WORK", "mentions": 1},
                    {"id": f"Person {i}", "type": "PERSON", "mentions": 1},
                    {"id": gold, "type": "GPE", "mentions": 1},
                    {"id": alt, "type": "GPE", "mentions": 1},
                    {"id": "verb:born", "type": "REL", "mentions": 1},
                ],
                [
                    (f"Work {i}", "verb:born", "inc:src"),
                    ("verb:born", f"Person {i}", "inc:tgt"),
                    (f"Person {i}", "verb:born", "inc:src"),
                    ("verb:born", gold, "inc:tgt"),
                ],
                [
                    (f"Work {i}", "verb:born", f"Person {i}"),
                    (f"Person {i}", "verb:born", gold),
                ],
            )
            # Round-1 answers for all 4 BASE_LLMS x {raw, reason}; ensure ~50% disagreement
            for llm in BASE_LLMS:
                for setting in ("raw", REASON):
                    save_view = "cut" if (task == "newsqa" and chars <= 3500) else view
                    ans = gold if (rng.random() < 0.55) else alt
                    ans_lines.append(json.dumps({
                        "task": task, "qid": qid, "llm": llm, "set": setting,
                        "view": save_view, "kind": REASON if setting == REASON else "direct",
                        "pt": 120, "ct": 8, "ans": ans,
                    }, ensure_ascii=False))

        (tdir / "questions.json").write_text(json.dumps(questions, ensure_ascii=False), encoding="utf-8")
        (tdir / "extract.json").write_text(json.dumps(extract, ensure_ascii=False), encoding="utf-8")
        with (base_dir / "answers" / f"{task}.jsonl").open("a", encoding="utf-8") as f:
            f.write("\n".join(ans_lines) + "\n")


def test_moi1_pipeline_and_eval():
    section("5. End-to-end synthetic CPU test: run_moi1 (plan-only) + eval_moi1 (all 4 tasks + Pair #2)")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        data_dir = root / "frozen"
        work_dir = root / "moi_1"
        _make_synthetic_validation(data_dir, n_per_task=30)

        # 1) Plan chunks & Đợt 0 check via build_task_requests + plan_chunks
        task_dirs = run_moi1.locate_task_dirs(str(data_dir), ORDER)
        all_reqs = []
        for task in ORDER:
            reqs, exp, diag = run_moi1.build_task_requests(
                task, task_dirs[task], include_pair2=True, mode="FULL"
            )
            assert len(reqs) == len(exp) and len(reqs) > 0
            all_reqs.extend(reqs)
            print(f"  OK planned {task}: reqs={len(reqs)}, disagree={diag['n_disagree']}, same_top2={diag['same_top_k_rate']:.2f}")

        counts, skipped = run_moi1.plan_chunks(str(work_dir), all_reqs, set())
        assert sum(counts.values()) == len(all_reqs) and skipped == 0
        print(f"  OK plan_chunks wrote {sum(counts.values())} calls across {list(counts.keys())}")

        # Verify NewsQA uncut passages were resolved seamlessly from view='cut'
        newsqa_reqs = [r for r in all_reqs if r["task"] == "newsqa"]
        assert newsqa_reqs and all(r["round1_ans"] for r in newsqa_reqs)
        print("  OK NewsQA uncut passage fallback verified")

        # 2) Synthesize Round-2 outputs (make E slightly better than D/C/B so we test metrics & flips)
        ans_dir = work_dir / "answers"
        ans_dir.mkdir(parents=True, exist_ok=True)
        q_gold = {}
        for task in ORDER:
            for q in json.loads((Path(task_dirs[task]) / task / "questions.json").read_text(encoding="utf-8")):
                q_gold[(task, q["qid"])] = q["gold"]
        r2_rows = []
        for req in all_reqs:
            gold = q_gold[(req["task"], req["qid"])]
            ans = gold if req["branch"] in ("E", "G") else req["round1_ans"]
            r2_rows.append(json.dumps({
                "task": req["task"], "qid": req["qid"], "pair_id": req["pair_id"],
                "branch": req["branch"], "agent_idx": req["agent_idx"], "llm": req["llm"],
                "set": req["set"], "view": req["view"], "kind": req["kind"],
                "round1_ans": req["round1_ans"], "peer_ans": req["peer_ans"],
                "ans": ans, "why": "verified" if req["kind"] == REASON else "",
                "evidence_self": req["evidence_self"], "evidence_peer": req["evidence_peer"],
                "kg_linked_self": req["kg_linked_self"], "kg_used_self": req["kg_used_self"],
                "pt": 180, "read": 110, "ct": 6,
            }, ensure_ascii=False))
        (ans_dir / "synthetic_r2.jsonl").write_text("\n".join(r2_rows) + "\n", encoding="utf-8")

        # 2b) Verify run_moi1.load_resumed supports flat & nested .zip archives cleanly
        fake_in = root / "fake_kaggle_input"
        fake_in.mkdir()
        with zipfile.ZipFile(fake_in / "moi_1_FULL.zip", "w") as zf:
            zf.writestr("answers/r2.jsonl", "\n".join(r2_rows[:2]) + "\n")
        with zipfile.ZipFile(fake_in / "moi_1_TEST.zip", "w") as zf:
            zf.writestr("moi_1/answers/r2.jsonl", r2_rows[0] + "\n")
        resumed_zip, had_zip = run_moi1.load_resumed(str(work_dir), include_kaggle_input=True, kaggle_input_root=str(fake_in))
        assert had_zip and len(resumed_zip) == len(r2_rows), (had_zip, len(resumed_zip), len(r2_rows))
        print("  OK run_moi1.load_resumed reads flat & nested .zip archives without duplicates")

        # 3) Run eval_moi1.py across all 4 tasks (+ HotpotQA Pair #2)
        cmd = [
            sys.executable, str(OWN / "scripts" / "eval_moi1.py"),
            "--data_dir", str(data_dir), "--work", str(work_dir),
            "--include_pair2", "1", "--id_file", "", "--seeds", "3", "--n_boot", "400",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        assert res.returncode == 0, f"eval_moi1 failed:\n{res.stdout}\n{res.stderr}"
        summary = json.loads((work_dir / "eval_summary.json").read_text(encoding="utf-8"))
        assert set(summary["tasks"]) == set(ORDER)
        assert "E2" in summary["tasks"]["hotpotqa"]["branches"]
        assert "D-B" in summary["tasks"]["hotpotqa"]["comparisons_f1_ci"]
        assert "E-D" in summary["tasks"]["vimqa"]["comparisons_f1_ci"]
        assert summary["tasks"]["vimqa"]["vimqa_breakdown"] is not None
        assert summary["stop_verdict"]["status"] == "PROCEED_TO_MOI2"
        # Verify Plan §3 token accounting uses pt + ct (120+8=128 per R1 call, 180+6=186 per R2 call)
        hp_a = summary["tasks"]["hotpotqa"]["branches"]["A"]
        hp_1 = summary["tasks"]["hotpotqa"]["branches"]["1agent"]
        hp_g = summary["tasks"]["hotpotqa"]["branches"]["G"]
        assert hp_1["avg_total_tokens"] == 128.0 and hp_1["avg_read_tokens"] == 120.0, hp_1
        assert hp_a["avg_total_tokens"] == 256.0 and hp_a["avg_read_tokens"] == 240.0, hp_a
        assert hp_g["avg_total_tokens"] == 314.0 and hp_g["avg_read_tokens"] == 230.0, hp_g
        assert (work_dir / "eval_report.md").exists()
        print(f"  OK eval_moi1 passed (pt+ct verified) | HotpotQA E={summary['tasks']['hotpotqa']['branches']['E']['f1']} vs B={summary['tasks']['hotpotqa']['branches']['B']['f1']} | verdict={summary['stop_verdict']['status']}")

        # 4) Verify contract-mismatch rejection when a Round-2 record has a wrong view
        bad_file = ans_dir / "tamper.jsonl"
        sample = json.loads(r2_rows[0])
        sample["view"] = "WRONG_VIEW"
        bad_file.write_text(json.dumps(sample) + "\n", encoding="utf-8")
        res_bad = subprocess.run(cmd, capture_output=True, text=True)
        assert res_bad.returncode != 0, "eval_moi1 must fail loudly on view mismatch"
        assert "View mismatch" in (res_bad.stdout + res_bad.stderr)
        print("  OK eval_moi1 fails loudly on view mismatch contract violation")


def test_notebooks():
    section("6. Validate Kaggle notebooks (nbformat + AST + zip packaging rule)")
    for nb_path in (
        REPO / "notebooks" / "finished" / "cu_3" / "kaggle_cu3.ipynb",
        REPO / "notebooks" / "finished" / "moi_1" / "kaggle_moi1.ipynb",
    ):
        nb = nbformat.read(str(nb_path), as_version=4)
        nbformat.validate(nb)
        joined = ""
        for idx, cell in enumerate(nb.cells):
            if cell.cell_type != "code":
                continue
            src = cell.source
            joined += src + "\n"
            py_lines = [ln for ln in src.splitlines() if not ln.lstrip().startswith("!")]
            ast.parse("\n".join(py_lines), filename=f"{nb_path.name}:cell_{idx}")
        assert "make_archive" in joined and "CLEAN_LOOSE_OUTPUT" in joined and "st_size > 0" in joined
        if nb_path.name == "kaggle_cu3.ipynb":
            for pkg in ("torch_geometric", "openai", "accelerate", "transformers", "datasets"):
                assert pkg in joined, f"Missing required pip dependency '{pkg}' in {nb_path.name}"
        print(f"  OK {nb_path.relative_to(REPO)} (nbformat valid, AST valid, deps & zip packaging rule present)")

    for meta_path in (
        REPO / "notebooks" / "finished" / "cu_3" / "kernel-metadata.json",
        REPO / "notebooks" / "finished" / "moi_1" / "kernel-metadata.json",
    ):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert meta["enable_gpu"] and meta["enable_internet"] and meta["is_private"]
        print(f"  OK {meta_path.relative_to(REPO)}")


def main():
    test_py_compile()
    test_cu3()
    test_evidence()
    test_prompts()
    test_moi1_pipeline_and_eval()
    test_notebooks()
    print("\nALL VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
