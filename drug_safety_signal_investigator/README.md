# Time-Locked Drug Safety Signal Detection with Disproportionality Analysis and Verified LLM Agents

**CS676 · Algorithms for Data Science · Final Project**  
**Author:** Meghana Rampura Puttaswamy (mr52800n@pace.edu)  
**Instructor:** Professor Yiqiao Yin (yyin2@pace.edu)

Given a drug and a side effect, this system checks the evidence the way a drug safety reviewer would:

- Is the side effect already on the drug label?
- Is it reported more often than expected in FDA FAERS?
- Is there published research on it?

It then writes a short report in which every sentence cites its evidence, and gives a verdict: **known**, **new signal** or **insufficient evidence**.

Everything runs locally with one small open model, **Qwen2.5-3B**, in Ollama on a laptop. The model was fine-tuned once with QLoRA on a free Google Colab T4 GPU.

---

## Architecture

![Architecture of the Drug Safety Signal Investigator](docs/architecture.png)

1. **Input and name normalization.** The user (or the Streamlit app) gives a drug, a side effect and an analysis date T. Brand names are mapped to generic names, and events to MedDRA terms.
2. **Orchestrator (LangGraph state graph, deterministic code).** It runs a fixed plan: Label → Data → Literature → Supervisor → Critic, passes the shared state, routes the Critic's verdict, and writes the audit log.
3. **Three specialist agents**, each following the same pattern: get facts through its tools → code decides what the facts allow → the model writes a JSON answer → code checks it → the finding is saved with evidence IDs.
    - **Label agent:** is the event on the label in force at T?
    - **Data agent:** FAERS 2×2 counts, PRR, ROR with confidence interval, chi-square, and a signal flag (all computed by code).
    - **Literature agent:** which PubMed papers before T are relevant?
4. **ToolBox and time-locked MCP servers.** Per-agent permissions, a budget of 8 calls, every call logged and cached, and every result stored as evidence [E#]. The DailyMed, FAERS and PubMed servers only return data dated on or before T.
5. **Shared investigation state (Pydantic):** evidence [E1]…[En], checked findings, statistics, the draft report, Critic verdicts and the tool log.
6. **Supervisor agent** combines the three findings into a 2–5 sentence report in which every sentence cites evidence, and picks a category allowed by the **category rule** (known ⇔ on the label; new signal ⇔ not on the label and (statistical flag or relevant papers)).
7. **Critic agent.** Blocking code checks: the citation exists, numbers match, no causal words, valid category. A model check of support gives a warning only. Failed drafts go back for revision (at most 2); on the 3rd failure, a code-written **fallback** report is used.
8. **Output:** the category, the cited report and an audit JSON, shown in the Streamlit app.

**Language model:** Qwen2.5-3B-Instruct in Ollama, run locally (Q4_K_M), JSON mode, temperature 0, seed 42. The base model or the QLoRA fine-tuned model (`dsi-qwen`) can be used.

---

## Algorithms

### 1. Disproportionality statistics (signal detection)
For each drug–event pair, a 2×2 table is built from FAERS reports up to the cut-off date:

| | Event | Other events |
|---|---|---|
| **Drug** | a | b |
| **Other drugs** | c | d |

- **Proportional Reporting Ratio:** PRR = [a / (a + b)] / [c / (c + d)]
- **Reporting Odds Ratio:** ROR = (a·d) / (b·c)
- **95% confidence interval for ROR:** exp( ln(ROR) ± 1.96 · √(1/a + 1/b + 1/c + 1/d) )
- **Chi-square** test of independence on the 2×2 table.

**Signal rules used as baselines**
- **ROR rule:** a signal if the lower bound of the 95% CI is above 1.
- **Evans criteria:** a signal if PRR ≥ 2, chi-square ≥ 4 and a ≥ 3 reports.

Example (ciprofloxacin + aortic aneurysm, data up to 2017-12-31): a = 42 → ROR 1.83 (95% CI 1.35–2.47), so it is a signal.

Code: `src/dsi/stats/disproportionality.py`, `src/dsi/baselines.py`

### 2. Multi-agent workflow as a state machine (LangGraph)
The pipeline is a directed graph over a shared state (`src/dsi/state.py`). Nodes are the plan step, the three agents, the supervisor, the critic, accept and fallback. The critic's result chooses the next edge: accept, revise (back to the supervisor, at most 3 drafts) or fallback. This bounded loop always terminates.

Code: `src/dsi/graph.py`

### 3. Rule-based verification (Critic)
Deterministic checks on every sentence of the report: does it cite an evidence ID; does every number appear in the cited evidence; does it avoid causal words ("causes"); does the verdict match the rules. Failing checks block the report.

Code: `src/dsi/agents/critic_agent.py`

### 4. Fine-tuning with QLoRA
- The base model is loaded in **4-bit NF4** form and frozen; only small **LoRA adapter** matrices are trained (r = 16, alpha = 32), so it fits on a 16 GB T4 GPU.
- Training data: 319 examples from 54 practice drug–event pairs that share **no drug with the test set** (287 train / 32 held out); only answers that pass the code checks are kept.
- 3 epochs, assistant-only loss, about 22 minutes. Held-out loss **0.597 → 0.040**.

Code: `finetune/dsi_qwen_finetune.ipynb`, `src/dsi/finetune_data.py`

### 5. Evaluation
- **Test set:** Harpaz et al. (2014) time-indexed reference standard; 133 scored pairs (60 true warnings, 73 negative controls).
- **Metrics:** sensitivity (warnings caught), false alarms, accuracy, with **Wilson** confidence intervals.
- **Paired comparison:** **McNemar** test on the same pairs.

Code: `src/dsi/backtest.py`, `scripts/compare_systems.py`

---

## Results (133 pairs, 12-month cut-off)

| System | Caught (of 60) | False alarms (of 73) | Correct (of 133) |
|---|---|---|---|
| Statistics (PRR, Evans) | 24 | 5 | 92 |
| Single agent | 32 | 29 | 76 |
| Multi-agent | 24 | 14 | 83 |
| Multi-agent, fine-tuned (QLoRA) | 20 | 10 | 83 |

- Multi-agent vs single agent: false alarms **29 → 14** (McNemar p = 0.003); caught **32 → 24** (p = 0.04); correct 76 → 83 (p = 0.31).
- All 133 multi-agent reports passed the Critic.
- Fine-tuning kept the same accuracy (83 of 133) with fewer false alarms (14 → 10).

---

## Code map

| Part | Files |
|---|---|
| Data connectors (FAERS, labels, PubMed) | `src/dsi/connectors/` |
| Time-locked MCP servers | `src/dsi/mcp_servers.py`, `src/dsi/agents/mcp_client.py` |
| Statistics (PRR, ROR, chi-square, CIs) | `src/dsi/stats/disproportionality.py`, `src/dsi/baselines.py` |
| Agents | `src/dsi/agents/` |
| Orchestrator (LangGraph) | `src/dsi/graph.py` |
| Single-agent baseline | `src/dsi/single_agent.py` |
| Test set (Harpaz 2014) | `src/dsi/reference.py` |
| Evaluation scripts | `scripts/` |
| Fine-tuning | `finetune/` |
| Streamlit demo | `app/streamlit_app.py` |
| Unit tests (172) | `tests/` |

## Setup and run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
cp .env.example .env          # add OPENFDA_API_KEY and NCBI_API_KEY
ollama pull qwen2.5:3b
pytest -q                     # 172 tests
./run_demo.sh                 # starts Ollama checks and the Streamlit app
```

Reproduce the results:

```bash
python scripts/baselines_harpaz.py
DSI_MODEL=qwen2.5:3b python scripts/backtest_agents.py --system agents --months 12
python scripts/backtest_agents.py --system single_agent --months 12
python scripts/compare_systems.py --model qwen2.5:3b --months 12
```

## Limitations

- One time window (12 months before the label change) and 133 pairs, so confidence intervals are wide.
- FAERS counts are reports, not incidence rates, and do not show that a drug causes an event.
- With the fine-tuned model, 2 of 133 fallback reports have a sentence without a citation.
