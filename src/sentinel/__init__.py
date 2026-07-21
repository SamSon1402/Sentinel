"""LicenceAnomaly-Sentinel — anomaly detection + cost-recovery recommender for SaaS
licence and access data."""

from __future__ import annotations

import logging

import structlog

from .pipeline import SentinelPipeline
from .schemas import ScanResult, StackSnapshot

__all__ = ["SentinelPipeline", "ScanResult", "StackSnapshot", "configure_logging"]
__version__ = "0.3.0"


def configure_logging(level: int = logging.INFO) -> None:
    structlog.configure(
        wrapper_class=structlog.make_filtering_bound_logger(level),
        processors=[
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.JSONRenderer(),
        ],
    )
