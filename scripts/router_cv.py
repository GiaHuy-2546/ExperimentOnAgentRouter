# -*- coding: utf-8 -*-
"""
Cross-validated router training. Each process takes router jobs from `<work>/router/jobs/` until none is left, so
several processes can share the two GPUs. A job is one router design on one answer pool: all folds and seeds train together.

Every question is scored by a router that never saw it (nor any question on the same passage). The saved file holds
these out-of-fold weights for all agents, so any voting rule can be applied afterwards without training again.
"""
import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import torch

from agentrouter_train.fast_router import SPECS, AnswerTable, GraphBank, RouterGroup, make_folds, split_fold


def subset_agents(graph, names):
    """Keep only the agents of one answer pool. Each agent's links were chosen independently, so nothing else changes."""
    have = [str(a) for a in graph.agent_names]
    if have == names:
        return graph
    rows = [have.index(a) for a in names]
    new_row = torch.full((len(have),), -1, dtype=torch.long)
    new_row[torch.tensor(rows)] = torch.arange(len(rows))
    g = graph.clone()
    g["agent"].x = graph["agent"].x[torch.tensor(rows)]
    for et in list(g.edge_types):
        src, _, dst = et
        e = graph[et].edge_index
        if src == "agent" or dst == "agent":
            side = 0 if src == "agent" else 1
            mapped = new_row[e[side]]
            keep = mapped >= 0
            e = e[:, keep].clone()
            e[side] = mapped[keep]
            g[et].edge_index = e
            if "trainable_mask" in g[et]:
                g[et].trainable_mask = graph[et].trainable_mask[keep]
    g.agent_names = list(names)
    return g


def type_index(task):
    with open(os.path.join("prompts", f"{task}.json"), encoding="utf-8") as f:
        return {t.strip().lower(): i for i, t in enumerate(json.load(f))}


class Worker:
    def __init__(self, work, graphs, device):
        self.work, self.graphs, self.device = work, graphs, device
        self.raw, self.banks, self.tables = {}, {}, {}

    def bank(self, task, kind, agents, qids):
        key = (task, kind, tuple(agents))
        if key not in self.banks:
            if (task, kind) not in self.raw:
                self.raw = {(task, kind): torch.load(os.path.join(self.graphs, f"{task}_{kind}.pt"), weights_only=False)}
            by_id = {g.qid: g for g in self.raw[(task, kind)]}
            self.banks = {k: v for k, v in self.banks.items() if k[:2] == (task, kind)}      # one kind of graph at a time on the GPU
            self.banks[key] = GraphBank([subset_agents(by_id[q], agents) for q in qids], self.device, type_index(task))
        return self.banks[key]

    def table(self, path, reading):
        key = (path, reading)
        if key not in self.tables:
            with open(path, encoding="utf-8") as f:
                t = json.load(f)
            self.tables[key] = (t, AnswerTable(t["answers"][reading], t["gold"], self.device))
        return self.tables[key]

    def run(self, job):
        t0 = time.time()
        spec = SPECS[job["spec"]]
        info, table = self.table(os.path.join(self.work, "router", job["table"]), job["reading"])
        agents, qids, groups = info["agents"], info["qids"], info["groups"]
        bank = self.bank(job["task"], str(spec["graph"]), agents, qids)
        folds = make_folds(groups, job["folds"])
        parts = [split_fold(folds, groups, k) for k in range(job["folds"])]
        probs, log, info = np.zeros((job["seeds"], len(qids), len(agents)), np.float32), {}, []
        waiting = [[(s, k) for s in range(job["seeds"]) for k in range(job["folds"])]]
        while waiting:
            part = waiting.pop(0)
            group = None
            try:
                t1 = time.time()
                group = RouterGroup(spec, bank, table, agents, job["task"], [(s * 100 + k, parts[k][0], parts[k][1]) for s, k in part],
                                    epochs=job.get("epochs"))
                gap, t2 = group.check(), time.time()
                fits = group.fit()
                scores = [p.float().cpu().numpy() for p in group.predict([parts[k][2] for _, k in part])]
            except torch.OutOfMemoryError:
                if len(part) == 1:
                    raise
                print(f"[router] {job['name']}: {len(part)} routers do not fit on the GPU, training them in two halves", flush=True)
                waiting = [part[:len(part) // 2], part[len(part) // 2:]] + waiting
                group = None
                torch.cuda.empty_cache()
                continue
            info.append(dict(routers=len(part), prepare=round(t2 - t1, 1), epoch_seconds=group.epoch_seconds, gap_to_released_scores=gap))
            for (s, k), fit, p in zip(part, fits, scores):
                probs[s, parts[k][2]] = p
                log[(s, k)] = dict(fit, seed=s, fold=k)
        out = os.path.join(self.work, "router", "out", job["name"])
        np.savez_compressed(out + ".tmp.npz", probs=probs, folds=folds)
        os.replace(out + ".tmp.npz", out + ".npz")
        sec = time.time() - t0
        with open(out + ".json", "w", encoding="utf-8") as f:
            json.dump(dict(job, seconds=round(sec, 1), groups=info, fits=[log[x] for x in sorted(log)]), f)
        f1 = [round(float(table.vote(torch.from_numpy(p).to(self.device)).mean()) * 100, 1) for p in probs]
        gap = max(x["gap_to_released_scores"] for x in info)
        peak = f", {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB" if self.device.type == "cuda" else ""
        print(f"[router] {job['name']}: weighted vote F1 per seed {f1}, best epochs {[log[x]['best_epoch'] for x in sorted(log)]}, {sec:.0f}s{peak}, "
              f"scores differ from the released class by at most {gap:.1e}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work", required=True)
    p.add_argument("--graphs", default="/tmp/graphs")
    p.add_argument("--deadline", type=float, default=0.0)
    p.add_argument("--threads", type=int, default=1)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs(os.path.join(a.work, "router", "out"), exist_ok=True)
    w = Worker(a.work, a.graphs, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    while not (a.deadline and time.time() > a.deadline):
        for path in sorted(glob.glob(os.path.join(a.work, "router", "jobs", "*.json"))):
            taken = f"{path[:-5]}.run-{os.getpid()}"
            try:
                os.rename(path, taken)
            except OSError:
                continue
            with open(taken, encoding="utf-8") as f:
                job = json.load(f)
            w.run(job)
            os.rename(taken, path[:-5] + ".done")
            break
        else:
            return


if __name__ == "__main__":
    main()
