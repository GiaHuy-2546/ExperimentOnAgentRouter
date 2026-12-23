"""
ContinualLearning (Track #3): Inductive & Continual KG Memory for Online Agent Routing.

Built on top of the reusable `kg_abstract` package:
  - onboarding.py      : Inductive Text Prior + Stratified Micro-Probe Calibration
  - reward.py          : Oracle F1/EM + Label-Free KG-Grounding & Top-2 Consistency Reward
  - baselines.py       : Static Router, Online SGD Router, Flat Contextual Bandit (LinUCB)
  - run_experiments.py : Stress Tests (Cold-Start, Non-Stationary Dropout) & Ablation Suite
"""
