"""
kg_abstract: Reusable Capability/Motif Abstraction Layer and Hierarchical Beta KG Memory.

Shared across both:
  - General AgentRouter pipeline (offline warm-start, GNN fusion, Web UI)
  - ContinualLearning (Track #3 online adaptation, cold-start onboarding, non-stationary recovery)
"""

from .motifs import (
    ALL_ABSTRACT_NODES,
    ENTITY_TYPE_NODES,
    STRUCTURAL_MOTIF_NODES,
    attach_abstract_layer,
    extract_motifs_and_types,
)
from .memory import ContinualKGMemory, GLOBAL_NODE

__all__ = [
    "ALL_ABSTRACT_NODES",
    "ENTITY_TYPE_NODES",
    "STRUCTURAL_MOTIF_NODES",
    "GLOBAL_NODE",
    "attach_abstract_layer",
    "extract_motifs_and_types",
    "ContinualKGMemory",
]
