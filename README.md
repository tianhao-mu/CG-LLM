# CG-LLM

CG-LLM interprets low-altitude flight requests, checks them against an executable rule catalogue and existing reservations, and searches for feasible changes to the flight time and altitude. The repository contains the research implementation, synthetic applications, traffic generators and recorded evaluation tables.

## Setup

Use Python 3.12 and run commands from the repository root. The same source tree is available in `CG-LLM-reproducibility.zip`.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q tests
```

## Traffic scheduling

The sequential experiment processes applications in order, with a separate reservation history for each scheduling policy. The fixed-snapshot experiment compares policies against the same prior reservations. Both generate synthetic flights locally and run without model credentials.

```sh
# Small sequential run
python -m experiments.transport_supplement.simulation --quick --workers 2 --out runs/quick

# Full study settings
python -m experiments.transport_supplement.simulation --seeds 10 --demands 60 120 240 --out runs/stateful
python -m experiments.transport_supplement.fixed_context --seeds 5 --demand 120 --out runs/fixed
python -m experiments.full_evaluation.traffic_summary runs/stateful runs/fixed
```

Each experiment writes request-level results under `raw/` and per-stream counts in `batch_results.csv`. The last command pools counts and pairs adjustment costs by request and reservation history. The recorded [sequential totals](recorded/transport_support/stateful/totals.csv) cover 16,800 request instances per policy. Joint time–altitude search scheduled 7,434, compared with 5,020 under the original plans. In the [fixed-snapshot comparison](recorded/transport_support/fixed/totals.csv), 1,402 of 2,400 requests were eligible for adjustment, and joint search found feasible changes for 688.

## Authorization benchmark

The [v1.2.1 benchmark](data/benchmark/v1_2_1/) contains 780 synthetic base cases, split into 156 development and 624 test cases, along with paired English and Chinese application text, paraphrases and input perturbations. Reference decisions come from the study rule engine. The corrected units in the text can be rebuilt from the included v1.2 inputs with `python -m experiments.authorization_v3.foot_erratum`.

```sh
# Two deterministic comparisons on the 624 held-out cases
python -m experiments.full_evaluation.primary --mode replay --groups regex_r0 oracle_r0

# Build the bilingual input inventory
python -m experiments.full_evaluation.input_suite.run --action inventory

# Recompute English and Chinese article-retrieval scores from recorded rule IDs
python -m experiments.full_evaluation.article_retrieval
```

The retrieval evaluation compares searching by the application text with searching by the clauses linked to the predicted rule IDs. The compact input files contain the predicted IDs and the reference decision for each application. Rankings and scores are written to `results/full_evaluation/transport_support/retrieval/`.

For a fresh model comparison, copy `.env.example` to `.env` and set `ZHIPU_API_KEY` for an account with access to the configured model. These commands make billable provider calls.

```sh
python -m experiments.full_evaluation.primary --mode run --groups final_r0 fair_r0
python -m experiments.full_evaluation.traffic_final
```

The first command evaluates CG-LLM and a prompt baseline with the same rules on the 624 English test applications. The second runs the final pipeline on four English traffic streams of 60 applications and compares the plans with the stored first-stage fields. Results are written under `results/full_evaluation/`. Live outputs can vary with the provider. For model-based arms, `--mode replay` reuses responses from the caller's local cache and skips cache misses. Published [benchmark summaries](recorded/summary/primary_metrics.csv) and [end-to-end traffic summaries](recorded/transport_support/language/summary.csv) can be read directly.

## Implementation

| Component | Location |
| --- | --- |
| Request extraction and targeted evidence checks | [Policy-sensitive authorization](src/pipelines/policy_sensitive_authorization.py) and [evidence checks](src/pipelines/evidence_authorization.py) |
| Rule evaluation | [Rule catalogue](data/constraints/constraints.yaml) and [engine](src/policy/engine.py) |
| Separation and task-constrained adjustment | [Separation checks](src/airspace/separation.py), [candidate search](experiments/transport_supplement/search.py) and [independent plan check](experiments/transport_supplement/validator.py) |
| Provider and evaluation settings | [Model registry](experiments/configs/models.yaml) and [evaluation protocols](experiments/full_evaluation/primary.py) |
| Current results | [Recorded tables](recorded/) |
| Earlier benchmark and results | [v1 benchmark](data/benchmark/v1/) and [earlier evaluations](results/raw/) |

## Data and authors

All benchmark applications and simulated traffic streams are synthetic. Regulatory text files include prepared English versions. Refer to the issuing authority for the official wording. Third-party materials retain their applicable rights. The authors have not selected an additional reuse license for this release.

Tianhao Mu, Xianke Yin, Yonghai Liu, Feilong Ye, Feng Chen and Tao Ma. Correspondence can be addressed to Tao Ma at matao@seu.edu.cn.
