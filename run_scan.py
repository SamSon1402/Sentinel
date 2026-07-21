"""Minimal end-to-end run against the bundled sample stack.

    python run_scan.py

LLM enrichment is off by default here (no key); rationales come from the templates,
so this runs offline with just the core dependencies installed.
"""

from __future__ import annotations

from sentinel import SentinelPipeline, configure_logging
from sentinel.connectors import JSONFileConnector


def main() -> None:
    configure_logging()
    snapshot = JSONFileConnector("data/sample_stack.json").fetch()
    result = SentinelPipeline().scan(snapshot, explain=False)

    print(f"\nScanned {result.scanned_apps} apps · "
          f"{len(result.anomalies)} anomalies · "
          f"€{result.total_monthly_savings:,.0f}/mo recoverable\n")
    for r in result.recommendations:
        a = r.anomaly
        print(f"[{r.priority:>2}] {a.severity.value.upper():<8} {a.app_name:<12} "
              f"{a.anomaly_type.value:<16} €{r.monthly_savings:>7,.0f}/mo  "
              f"(score {a.score:.2f}, conf {a.confidence:.2f})")
        print(f"     {r.action} — {r.rationale}")


if __name__ == "__main__":
    main()
