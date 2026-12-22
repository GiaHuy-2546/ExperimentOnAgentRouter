# Baseline Summary — newsqa

- Test samples evaluated: **68**

## 1. Main Comparison (Table 2 Style)

| Method | F1 (%) | EM (%) | Notes |
| :--- | :---: | :---: | :--- |
| Average (24 agents) | 57.00 | 40.13 | Mean of all 24 agents |
| Majority Vote | 66.36 | 52.94 | Unweighted vote (invalid filtered) |
| Best LLM (val-selected) | 62.02 | 44.12 | `BACKBONE::qwen2p5_3b::AGENT::raw` |
| Best Agent (val-selected) | 60.60 | 44.12 | `BACKBONE::qwen2p5_3b::AGENT::sc` |
| Best LLM (test-best raw) | 62.60 | 47.06 | `BACKBONE::phi3p5_mini::AGENT::raw` |
| Best Agent (test-best) | 63.45 | 44.12 | `BACKBONE::phi3p5_mini::AGENT::cot` |
| **AgentRouter (K=24)** | **65.28±0.24** | **51.47±0.00** | 3 run(s) |
| **AgentRouter (K=3)** | **63.47±0.78** | **46.57±1.70** | 3 run(s) |
| **AgentRouter (K=5)** | **63.35±0.79** | **46.08±0.85** | 3 run(s) |
| **AgentRouter (K=10)** | **64.02±0.92** | **48.53±1.47** | 3 run(s) |
| **AgentRouter (Best K=18)** | **65.28±0.24** | **51.47±0.00** | Best K in 1..24 |
| Oracle | 74.89 | 60.29 | Per-question upper bound |

## 2. Cache Health Check (Test Split)

| Backbone | Valid / Total | Valid (%) | Missing | Empty / No answer |
| :--- | :---: | :---: | :---: | :---: |
| `gemma2_2b` | 408 / 408 | 100.00% | 0 | 0 |
| `llama3p2_3b` | 408 / 408 | 100.00% | 0 | 0 |
| `phi3p5_mini` | 408 / 408 | 100.00% | 0 | 0 |
| `qwen2p5_3b` | 402 / 408 | 98.53% | 0 | 6 |

## 3. Per-Agent F1 Matrix (%)

| Backbone | raw | cot | sc | react_reflect | mad | summary |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `gemma2_2b` | 55.09 | 54.85 | 53.15 | 54.05 | 53.73 | 53.44 |
| `llama3p2_3b` | 52.28 | 53.62 | 50.62 | 50.40 | 49.42 | 49.00 |
| `phi3p5_mini` | 62.60 | 63.45 | 63.33 | 62.71 | 62.16 | 62.35 |
| `qwen2p5_3b` | 62.02 | 62.50 | 60.60 | 55.94 | 61.58 | 59.05 |

## 4. Per-Agent EM Matrix (%)

| Backbone | raw | cot | sc | react_reflect | mad | summary |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `gemma2_2b` | 39.71 | 38.24 | 33.82 | 35.29 | 33.82 | 35.29 |
| `llama3p2_3b` | 35.29 | 36.76 | 35.29 | 33.82 | 35.29 | 32.35 |
| `phi3p5_mini` | 47.06 | 44.12 | 47.06 | 47.06 | 45.59 | 44.12 |
| `qwen2p5_3b` | 44.12 | 47.06 | 44.12 | 41.18 | 45.59 | 41.18 |
