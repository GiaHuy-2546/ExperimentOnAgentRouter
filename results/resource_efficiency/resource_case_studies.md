# Resource-Efficiency Case Studies (Early-Exit vs Escalation)

## HOTPOTQA (source: `R2a_pool18_no_gemma`)

### Easy Query — Early Exit (`k=2`)
- **Question:** Based on a True Story... is an album by which country music star, with the single My Eyes?
- **Gold:** `Blake Shelton` | **Pred:** `Blake Shelton` (`F1=1.00`)
- **Cost:** `k=2` | `agree_ratio=1.0` | `latency=0.6344s` | `est_tokens=1720`
- **Agents called:** BACKBONE::llama3p2_3b::AGENT::mad, BACKBONE::qwen2p5_3b::AGENT::mad

### Hard Query — Escalated (`k=8`)
- **Question:** When was the former Indian cricketer who made his ODI debuts during the 2000 ICC KnockOut Trophy born?
- **Gold:** `7 October 1978` | **Pred:** `7 October 1978` (`F1=1.00`)
- **Cost:** `k=8` | `agree_ratio=0.7389` | `latency=1.9358s` | `est_tokens=6214`
- **Selected answers:** `BACKBONE::qwen2p5_3b::AGENT::mad` → `22 October 1940`; `BACKBONE::phi3p5_mini::AGENT::mad` → `7 October 1978`; `BACKBONE::qwen2p5_3b::AGENT::sc` → `22 October 1940`; `BACKBONE::phi3p5_mini::AGENT::sc` → `7 October 1978`; `BACKBONE::llama3p2_3b::AGENT::mad` → `7 October 1978`; `BACKBONE::qwen2p5_3b::AGENT::raw` → `22 October 1940`

## NEWSQA (source: `R2a_pool18_no_gemma`)

### Easy Query — Early Exit (`k=2`)
- **Question:** Which country is most active in sponsoring terrorism?
- **Gold:** `Iran` | **Pred:** `Iran` (`F1=1.00`)
- **Cost:** `k=2` | `agree_ratio=1.0` | `latency=0.2928s` | `est_tokens=1360`
- **Agents called:** BACKBONE::qwen2p5_3b::AGENT::raw, BACKBONE::qwen2p5_3b::AGENT::summary

### Hard Query — Escalated (`k=8`)
- **Question:** What is the company working to do?
- **Gold:** `repair the line and restore production,"` | **Pred:** `repair the line and restore production` (`F1=1.00`)
- **Cost:** `k=8` | `agree_ratio=0.7139` | `latency=1.4073s` | `est_tokens=5834`
- **Selected answers:** `BACKBONE::qwen2p5_3b::AGENT::summary` → `repair the line and restore production`; `BACKBONE::llama3p2_3b::AGENT::summary` → `repair`; `BACKBONE::qwen2p5_3b::AGENT::cot` → `repair the line and restore production`; `BACKBONE::llama3p2_3b::AGENT::cot` → `repair`; `BACKBONE::phi3p5_mini::AGENT::summary` → `repair the pipeline and restore production`; `BACKBONE::qwen2p5_3b::AGENT::raw` → `repair the line and restore production`

