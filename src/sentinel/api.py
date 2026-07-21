"""HTTP surface.

A thin FastAPI wrapper over the pipeline. The pipeline is instantiated once and
reused so the ML model isn't rebuilt per request.
"""

from __future__ import annotations

from fastapi import FastAPI

from .pipeline import SentinelPipeline
from .schemas import ScanResult, StackSnapshot

app = FastAPI(title="LicenceAnomaly-Sentinel", version="0.3.0")
_pipeline = SentinelPipeline()


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/scan", response_model=ScanResult)
def scan(snapshot: StackSnapshot, explain: bool = True) -> ScanResult:
    # TODO(api): auth (service token), per-tenant isolation, request-id propagation
    # into the structured logs, and async offload for large stacks.
    return _pipeline.scan(snapshot, explain=explain)
