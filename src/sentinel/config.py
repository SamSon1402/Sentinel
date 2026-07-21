"""Central configuration. All thresholds live here so detection behaviour is
auditable and tunable without touching logic. Override via env vars or a .env file
(prefix SENTINEL_), e.g. SENTINEL_IDLE_SEAT_THRESHOLD=0.4
"""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SENTINEL_", env_file=".env", extra="ignore")

    # --- Detection thresholds -------------------------------------------------
    idle_seat_threshold: float = 0.35        # utilisation below this flags idle seats
    ghost_grace_days: int = 1                 # active-after-offboarding grace window
    privilege_admin_ratio: float = 0.15       # admins/total above this flags drift
    redundant_util_ceiling: float = 0.30      # low-usage bar for consolidation candidates

    # --- Isolation Forest -----------------------------------------------------
    if_contamination: float = 0.15
    if_n_estimators: int = 200
    if_random_state: int = 42

    # --- Ensemble weighting ---------------------------------------------------
    rule_weight: float = 0.65                 # rule score vs ML novelty prior
    ml_weight: float = 0.35

    # --- LLM explainer (optional) --------------------------------------------
    llm_enabled: bool = True
    llm_model: str = "gpt-4o-mini"
    llm_max_tokens: int = 320
    llm_timeout_s: float = 20.0
    openai_api_key: str | None = None
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None


settings = Settings()
