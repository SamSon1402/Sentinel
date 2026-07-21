"""Detector contract.

A detector consumes the snapshot and emits zero or more `AnomalySignal`s. Rule
detectors emit typed signals; the ML detector emits an untyped novelty prior that
the ensemble uses to boost or temper the rule votes.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..schemas import AnomalySignal, StackSnapshot


@runtime_checkable
class Detector(Protocol):
    name: str

    def detect(self, snapshot: StackSnapshot) -> list[AnomalySignal]:
        ...
