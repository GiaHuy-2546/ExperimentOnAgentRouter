# -*- coding: utf-8 -*-
"""
The passage KG as a sensor: what does it say about the answers the agents already gave?

Three groups of signals, computed without any LLM call and without looking at a gold label:
  1. Can the KG serve as evidence at all (does it cover the question, are the question entities connected)?
  2. Is the leading answer grounded (linked to a node, how far from the question, across paragraphs)?
  3. What kind of disagreement is it, when two answers differ?

Entity pairs only: relation names change between extraction runs, so they are never read (see `EntityPairGraph`).
"""
from typing import Dict, List, Sequence

from agentrouter_train.answer_scorer import _STOP
from .debate_config import YES_NO_CANON
from .debate_evidence import EntityPairGraph
from agentrouter_train.evidence import split_paragraphs
from agentrouter_train.routing_utils import INVALID_VOTE_ANSWERS
from agentrouter_train.text_utils import canon_for_match

FAR = 6                    # path length given to an answer that no path links to the question

# Geometry of a disagreement. SAME is the only one treated as a difference of form: on the validation set, answers on
# neighbouring nodes are different answers (F1 between them 0.13 to 0.36, against 0.61 to 0.67 on the same node).
NONE = "none"              # a single distinct answer
UNTYPED = "untyped"        # yes/no or empty answer: it cannot be a node, so the KG says nothing about it
SAME = "same_node"
ADJACENT = "adjacent"
ONE_OFF = "one_off_kg"     # one answer is on the KG and the other is not
BOTH_OFF = "both_off_kg"
COMPETING = "competing"    # both on the KG, on two separate branches that reach the question
APART = "apart"            # both on the KG, at least one does not reach the question
GEOMETRIES = (SAME, ADJACENT, ONE_OFF, BOTH_OFF, COMPETING, APART, UNTYPED)

SCALARS = ("question_coverage", "question_connected", "answer_link", "answer_distance", "answer_crosses_paragraphs")
KG_FEATURE_NAMES = SCALARS + tuple(f"disagree_{g}" for g in GEOMETRIES)


class KGSensor:
    """The KG of one question. Build once, then `diagnose` every set of answers."""

    def __init__(self, question: str, context: str, extract_entry):
        self.graph = g = EntityPairGraph(question, extract_entry)
        self.component = self._components(g.adj)
        words = set(canon_for_match(question).split()) - _STOP
        covered = {w for s in g.seeds for w in g.nodes[s].split()}
        self.coverage = len(words & covered) / max(len(words), 1)
        # Largest share of the question entities that one connected part of the KG holds. A lone entity is connected
        # only if it has an edge.
        wired = [self.component[s] for s in g.seeds if g.adj[s]]
        self.connected = max((wired.count(c) for c in set(wired)), default=0) / max(len(g.seeds), 1)
        paras = [f" {canon_for_match(p)} " for p in split_paragraphs(context)[1]]
        self.where = [{i for i, p in enumerate(paras) if f" {n} " in p} for n in g.nodes]
        # Action 4 needs at least one question entity with an edge. Otherwise the KG is torn and only adds noise.
        self.usable = bool(wired)

    @staticmethod
    def _components(adj: Sequence[set]) -> List[int]:
        comp = [-1] * len(adj)
        for start in range(len(adj)):
            if comp[start] >= 0:
                continue
            comp[start], todo = start, [start]
            while todo:
                for w in adj[todo.pop()]:
                    if comp[w] < 0:
                        comp[w] = start
                        todo.append(w)
        return comp

    def geometry(self, a: str, b: str) -> str:
        ka, kb = canon_for_match(a), canon_for_match(b)
        if any(k in INVALID_VOTE_ANSWERS or k in YES_NO_CANON for k in (ka, kb)):
            return UNTYPED
        if ka == kb:
            return NONE
        na, nb = set(self.graph.link(a)[0]), set(self.graph.link(b)[0])
        if not na or not nb:
            return ONE_OFF if na or nb else BOTH_OFF
        if na & nb:
            return SAME
        if any(self.graph.adj[x] & nb for x in na):
            return ADJACENT
        reach = [self.graph.shortest_path_to_seed(sorted(n))[1] for n in (na, nb)]
        return COMPETING if all(reach) else APART

    def diagnose(self, answers: Sequence[str]) -> Dict[str, object]:
        """`answers`: distinct answers, best first. The first is the leading one, the second its strongest rival."""
        lead = answers[0] if answers else ""
        nodes, match = self.graph.link(lead)
        path, reached = self.graph.shortest_path_to_seed(nodes)
        shared = set.intersection(*(self.where[n] for n in path)) if path else set()
        return {
            "question_coverage": self.coverage,
            "question_connected": self.connected,
            "answer_link": {"exact": 1.0, "partial": 0.5}.get(match, 0.0),
            "answer_distance": float(min(len(path) - 1, FAR - 1) if reached else FAR),
            # No paragraph holds the whole path, so the path must pass a bridge entity between paragraphs.
            "answer_crosses_paragraphs": float(reached and not shared and all(self.where[n] for n in path)),
            "geometry": self.geometry(answers[0], answers[1]) if len(answers) > 1 else NONE,
        }

    def features(self, answers: Sequence[str]) -> List[float]:
        d = self.diagnose(answers)
        return [float(d[k]) for k in SCALARS] + [float(d["geometry"] == g) for g in GEOMETRIES]
