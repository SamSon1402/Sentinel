# LicenceAnomaly-Sentinel

Anomaly detection + cost-recovery recommender for SaaS **licence and access** data.
Given an inventory of apps and identity grants, Sentinel finds the waste, risk and
ghost accounts hiding in the stack and returns a **ranked action list with euros
attached** — not another dashboard to read.

> This is a reference implementation (~70% of a production system). The detection,
> ensemble, recommender, evaluation and observability layers are real and runnable;
> the live data connectors and persistence/model-registry glue are stubbed and
> marked with `TODO(...)` — see [What's intentionally left out](#whats-intentionally-left-out).

---

## Why it's built this way

Two design decisions drive everything:

**Rules propose, ML re-ranks.** In the real world you get no labels on day one, so a
purely supervised approach is a non-starter. Instead, deterministic rule detectors
(each fully explainable) generate typed findings, and an unsupervised **Isolation
Forest** provides a per-app "how unusual is this profile" prior that the ensemble
uses to boost or temper them. The ML never invents an anomaly on its own — which is
what keeps every recommendation defensible to finance.

**The LLM is optional and guarded.** An LLM writes sharper rationales, but a scan
must never fail because a model was slow, absent, or wrong. So the explanation layer
(1) traces every call for token/cost/latency (Langfuse), (2) falls back to a
deterministic template on any error, and (3) runs a **hallucination guard** that
rejects any explanation stating a euro figure we didn't compute.

## Architecture

```
                 ┌────────────┐
  connectors ──▶ │ Snapshot   │  apps + identity grants (typed, validated)
  (API / agent)  └─────┬──────┘
                       │
        ┌──────────────┼───────────────────────┐
        ▼              ▼                         ▼
  IsolationForest   rule detectors        (features.py)
  (novelty prior)   idle · ghost · shadow
        │           privilege · redundant
        └──────┬───────────┘
               ▼
         EnsembleScorer          fuse votes → Anomaly (score, severity, confidence, €waste)
               ▼
         recommender             attach action, rank by savings × severity × confidence
               ▼
         Explainer (optional)    observed LLM pass + hallucination guard → rationale
               ▼
         ScanResult              → FastAPI /scan
```

## Scoring

- **Rule score** — domain heuristics, e.g. idle-seat score scales with `(1 − utilisation)`.
- **Novelty prior** — Isolation Forest `decision_function`, inverted and logistic-squashed to `[0,1]`.
- **Final score** = `rule_weight · rule + ml_weight · prior` (defaults 0.65 / 0.35).
- **Confidence** rewards agreement between the rule and the ML prior.
- **Severity** is banded off the final score (critical ≥ 0.80, high ≥ 0.60, …).
- **Monthly waste** is computed conservatively per type (see `EnsembleScorer._waste`).

## Run it

```bash
pip install -e .            # core deps only; runs offline
python run_scan.py          # scan the bundled synthetic stack

pip install -e ".[dev]"
pytest                      # rule + recommender tests

pip install -e ".[llm]"     # optional: enable the observed LLM explainer
uvicorn sentinel.api:app --reload
# POST a StackSnapshot to /scan
```

## Evaluating a tuning change

`evaluation.py` scores ranked anomalies against a labelled set of
`(app_id, anomaly_type)` pairs from resolved tickets, reporting **precision@k,
recall, PR-AUC**, and a **savings-weighted precision** (a €5k miss should hurt more
than a €50 one). Wire it into CI to catch regressions when thresholds move.

## Layout

```
src/sentinel/
  schemas.py            typed domain models (the contract between stages)
  config.py             all thresholds + model/LLM settings (env-overridable)
  features.py           interpretable feature matrix for the ML detector
  detectors/
    isolation_forest.py unsupervised novelty prior
    rules.py            5 explainable rule detectors
    ensemble.py         fuse votes, compute severity/confidence/€waste
  recommender.py        action mapping + expected-value ranking
  agent/
    explainer.py        observed, guarded LLM rationale pass
    prompts.py          versioned prompt templates
  evaluation.py         precision@k / recall / PR-AUC / savings-weighted
  pipeline.py           orchestration
  connectors.py         ingestion interface (+ live stubs)
  api.py                FastAPI surface
```

## What's intentionally left out

The missing ~30% is deliberately the infra glue, not the reasoning:

- **Live connectors** (`DirectoryAPIConnector`, `DiscoveryAgentConnector`) — OAuth,
  pagination, and provider-payload → schema mapping.
- **Model lifecycle** — scheduled retrain, versioned artefact, drift monitor
  (`IsolationForestDetector` currently fits on scan, fine at a few hundred apps).
- **Persistence & multi-tenancy** — snapshot store, result history, per-tenant isolation.
- **API hardening** — auth, request-id propagation, async offload for large stacks.
