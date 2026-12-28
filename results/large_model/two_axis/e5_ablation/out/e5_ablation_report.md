# H3 (E5) Subtractive Ablation — KG Graph-Topology-Only vs Question-Cue-Only (Validation)

Isolates whether the continual routing gain of `KG-Abstract (11)` comes from **entity-graph topology** (`kg_graph_only`), **question regex cues** (`question_cue_only`), or their combination (`kg_abstract_full`), under strictly matched probe/audit budgets.

## C1_VI_DomainFlip_ViMQA_to_ViQuAD

| Regime | ε | Static | Global (0-KG) | Graph-Only | Cue-Only | Full KG-Abs | Graph - Global | Cue - Global | Full - Cue (KG Δ) |
| :-- | --: | --: | --: | --: | --: | --: | :-- | :-- | :-- |
| oracle | 0 | 72.49 | 72.77 | 73.73 | 73.51 | 73.99 | +0.97 [+0.43; +1.52] | +0.74 [+0.18; +1.30] | +0.48 [+0.05; +0.90] |
| label_free | 0.1 | 72.49 | 72.35 | 73.27 | 73.8 | 73.39 | +0.92 [+0.35; +1.48] | +1.45 [+0.85; +2.07] | -0.42 [-0.94; +0.11] |
| label_free | 0.15 | 72.49 | 72.45 | 72.81 | 73.84 | 73.03 | +0.36 [-0.17; +0.91] | +1.39 [+0.81; +1.98] | -0.81 [-1.33; -0.29] |

## C2_ColdStart_Inject_20B_and_9B

| Regime | ε | Static | Global (0-KG) | Graph-Only | Cue-Only | Full KG-Abs | Graph - Global | Cue - Global | Full - Cue (KG Δ) |
| :-- | --: | --: | --: | --: | --: | --: | :-- | :-- | :-- |
| oracle | 0 | 70.65 | 75.98 | 76.21 | 76.59 | 76.27 | +0.23 [-0.39; +0.87] | +0.61 [+0.02; +1.20] | -0.33 [-0.88; +0.25] |
| label_free | 0.1 | 70.65 | 75.06 | 71.84 | 71.68 | 70.27 | -3.22 [-4.05; -2.42] | -3.38 [-4.21; -2.55] | -1.41 [-2.22; -0.62] |
| label_free | 0.15 | 70.65 | 74.29 | 71.64 | 71.81 | 70.24 | -2.65 [-3.41; -1.91] | -2.48 [-3.32; -1.64] | -1.58 [-2.37; -0.81] |

## C3b_SilentDegradation

| Regime | ε | Static | Global (0-KG) | Graph-Only | Cue-Only | Full KG-Abs | Graph - Global | Cue - Global | Full - Cue (KG Δ) |
| :-- | --: | --: | --: | --: | --: | --: | :-- | :-- | :-- |
| oracle | 0 | 41.83 | 72.13 | 73.01 | 73.28 | 73.0 | +0.88 [+0.27; +1.52] | +1.15 [+0.46; +1.87] | -0.28 [-0.90; +0.29] |
| label_free | 0.1 | 41.83 | 71.64 | 72.74 | 72.81 | 72.2 | +1.10 [+0.46; +1.71] | +1.16 [+0.42; +1.90] | -0.60 [-1.26; +0.05] |
| label_free | 0.15 | 41.83 | 72.37 | 72.78 | 72.56 | 72.94 | +0.40 [-0.28; +1.09] | +0.18 [-0.55; +0.94] | +0.38 [-0.27; +1.04] |

## C1_EN_DomainFlip_Hotpot_to_NewsQA

| Regime | ε | Static | Global (0-KG) | Graph-Only | Cue-Only | Full KG-Abs | Graph - Global | Cue - Global | Full - Cue (KG Δ) |
| :-- | --: | --: | --: | --: | --: | --: | :-- | :-- | :-- |
| oracle | 0 | 70.93 | 69.52 | 70.38 | 70.01 | 69.93 | +0.86 [+0.25; +1.46] | +0.49 [-0.13; +1.13] | -0.08 [-0.72; +0.55] |
| label_free | 0.1 | 70.93 | 70.24 | 70.77 | 70.23 | 70.93 | +0.53 [+0.10; +0.96] | -0.01 [-0.60; +0.57] | +0.70 [+0.17; +1.24] |
| label_free | 0.15 | 70.93 | 69.64 | 70.34 | 70.11 | 70.76 | +0.70 [+0.15; +1.27] | +0.47 [-0.10; +1.04] | +0.65 [+0.15; +1.14] |

