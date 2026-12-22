# Baseline Summary — hotpotqa

- Test samples evaluated: **100**

## 1. Main Comparison (Table 2 Style)

| Method | F1 (%) | EM (%) | Notes |
| :--- | :---: | :---: | :--- |
| Average (24 agents) | 49.65 | 36.38 | Mean of all 24 agents |
| Majority Vote | 51.70 | 40.00 | Unweighted vote (invalid filtered) |
| Best LLM (val-selected) | 49.96 | 37.00 | `BACKBONE::phi3p5_mini::AGENT::raw` |
| Best Agent (val-selected) | 49.96 | 37.00 | `BACKBONE::phi3p5_mini::AGENT::raw` |
| Best LLM (test-best raw) | 54.19 | 41.00 | `BACKBONE::llama3p2_3b::AGENT::raw` |
| Best Agent (test-best) | 55.47 | 42.00 | `BACKBONE::llama3p2_3b::AGENT::cot` |
| **AgentRouter (K=24)** | **51.58±0.65** | **39.00±0.00** | 3 run(s) |
| **AgentRouter (K=3)** | **50.42±0.50** | **38.00±1.00** | 3 run(s) |
| **AgentRouter (K=5)** | **50.59±0.55** | **37.67±0.58** | 3 run(s) |
| **AgentRouter (K=10)** | **51.73±2.27** | **38.67±2.08** | 3 run(s) |
| **AgentRouter (Best K=15)** | **51.75±1.06** | **39.00±1.00** | Best K in 1..24 |
| Oracle | 73.59 | 59.00 | Per-question upper bound |

## 2. Cache Health Check (Test Split)

| Backbone | Valid / Total | Valid (%) | Missing | Empty / No answer |
| :--- | :---: | :---: | :---: | :---: |
| `gemma2_2b` | 599 / 600 | 99.83% | 0 | 1 |
| `llama3p2_3b` | 600 / 600 | 100.00% | 0 | 0 |
| `phi3p5_mini` | 600 / 600 | 100.00% | 0 | 0 |
| `qwen2p5_3b` | 570 / 600 | 95.00% | 0 | 30 |

## 3. Per-Agent F1 Matrix (%)

| Backbone | raw | cot | sc | react_reflect | mad | summary |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `gemma2_2b` | 48.30 | 47.64 | 47.00 | 49.30 | 46.47 | 47.70 |
| `llama3p2_3b` | 54.19 | 55.47 | 53.01 | 55.08 | 50.03 | 53.93 |
| `phi3p5_mini` | 49.96 | 49.26 | 48.46 | 51.46 | 45.88 | 47.46 |
| `qwen2p5_3b` | 49.77 | 50.07 | 48.20 | 50.43 | 45.62 | 46.89 |

## 4. Per-Agent EM Matrix (%)

| Backbone | raw | cot | sc | react_reflect | mad | summary |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `gemma2_2b` | 35.00 | 35.00 | 34.00 | 36.00 | 32.00 | 34.00 |
| `llama3p2_3b` | 41.00 | 42.00 | 40.00 | 41.00 | 36.00 | 40.00 |
| `phi3p5_mini` | 37.00 | 36.00 | 36.00 | 39.00 | 32.00 | 36.00 |
| `qwen2p5_3b` | 37.00 | 37.00 | 35.00 | 37.00 | 32.00 | 33.00 |
