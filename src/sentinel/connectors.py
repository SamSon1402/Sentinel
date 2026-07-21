"""Ingestion connectors.

The pipeline is source-agnostic: it takes a `StackSnapshot`. Getting that snapshot
out of the real world is the integration surface. `JSONFileConnector` is implemented
for local runs and tests; the live connectors below are the extension points a
production deployment fills in.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

from .schemas import StackSnapshot


class StackConnector(Protocol):
    def fetch(self) -> StackSnapshot:
        ...


class JSONFileConnector:
    """Load a snapshot from disk. Handy for demos, fixtures and replaying captures."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)

    def fetch(self) -> StackSnapshot:
        data = json.loads(self._path.read_text())
        return StackSnapshot.model_validate(data)


class DirectoryAPIConnector:
    """Pull apps + grants from an identity provider API (Google Workspace, Entra ID).

    TODO(connectors): implement OAuth, pagination, and mapping the provider's user /
    licence assignment payloads into `AppRecord` / `IdentityGrant`. Rate-limit aware.
    """

    def __init__(self, provider: str, credentials: dict) -> None:
        self.provider = provider
        self._credentials = credentials

    def fetch(self) -> StackSnapshot:  # pragma: no cover - not implemented
        raise NotImplementedError("DirectoryAPIConnector is an integration stub.")


class DiscoveryAgentConnector:
    """Pull roles/activity scraped from SaaS admin consoles by the browser agent —
    the data that never surfaces through a provider API.

    TODO(connectors): stream normalised records from the agent queue and reconcile
    them against the API view (agent wins on roles/activity, API wins on identity).
    """

    def __init__(self, queue_url: str) -> None:
        self.queue_url = queue_url

    def fetch(self) -> StackSnapshot:  # pragma: no cover - not implemented
        raise NotImplementedError("DiscoveryAgentConnector is an integration stub.")
