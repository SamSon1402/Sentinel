"""Prompt templates for the explanation agent.

Kept in one place so they can be versioned and A/B tested. The system prompt hard-
constrains the model to the facts we pass in — it may only rephrase, never add
figures — which is what makes the downstream hallucination check enforceable.
"""

from __future__ import annotations

SYSTEM = (
    "You are an IT cost-governance analyst. Write a single, plain sentence (max 40 "
    "words) explaining a licence anomaly to an IT lead. Use ONLY the facts in the "
    "payload. Never invent numbers, names, or savings. No preamble, no markdown."
)

USER_TEMPLATE = (
    "Anomaly: {anomaly_type}\n"
    "App: {app_name}\n"
    "Monthly waste (EUR): {monthly_waste}\n"
    "Severity: {severity}\n"
    "Evidence: {evidence}\n\n"
    "Explain why this was flagged and what the fix achieves."
)
