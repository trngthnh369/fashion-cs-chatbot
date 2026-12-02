"""Typed application settings, read from ``FASHIONCS_*`` environment variables.

A local ``.env`` file (gitignored) is read when present. Every field has a default
that works for keyless local development and CI, so a clean checkout runs without
any ``.env`` at all.
"""

from __future__ import annotations

import re
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Literal, Self
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL

# ``simulator`` is the local demo world (Phase 6); it and ``test`` may inject a clock.
AppMode = Literal["dev", "test", "simulator", "prod"]
CLOCK_OVERRIDE_MODES: frozenset[str] = frozenset({"test", "simulator"})
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]

ANTHROPIC_API_HOST = "api.anthropic.com"
# src layout, editable install: <repo>/src/fashioncs/config.py -> <repo>.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_WORKSPACE_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")


MIN_TRACE_KEY_CHARS = 32
# The page ids the engine writes (budget scopes, alert keys, queue rows).
PAGE_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
APP_ID = re.compile(r"[0-9]{1,32}")  # a Meta app id; ASCII digits only


class Settings(BaseSettings):
    """Process-wide configuration.

    Keys are never logged: secret fields are ``SecretStr`` and render as ``**********``.
    Values are read relative to the working directory (``.env``); every command
    runs from the repo root through ``uv run fashioncs``.
    """

    model_config = SettingsConfigDict(
        env_prefix="FASHIONCS_",
        env_file=".env",
        env_file_encoding="utf-8",
        # A copied .env.example has empty values; treat them as unset.
        env_ignore_empty=True,
        extra="ignore",
        # A validation error never carries the value it refused (a page token,
        # a key): only the field and the error type reach a log or a terminal.
        hide_input_in_errors=True,
    )

    app_mode: AppMode = "dev"
    log_level: LogLevel = "INFO"

    postgres_host: str = "127.0.0.1"
    postgres_port: int = 45432
    postgres_user: str = "fashioncs"
    # None for the local compose stack, which uses trust auth on a loopback-only
    # port; prod refuses to start without one.
    postgres_password: SecretStr | None = None
    postgres_db: str = "fashioncs"

    # SecretStr because a real Redis URL carries its password.
    redis_url: SecretStr = SecretStr("redis://127.0.0.1:46379/0")

    anthropic_api_key: SecretStr | None = None
    # The HMAC key of tool-call trace hashes (at least 32 characters). Unset:
    # a random key per process, so hashes compare within a run and cannot be
    # matched against guesses outside it. Prod requires one.
    trace_hash_key: SecretStr | None = None
    # Explicit so an ambient ANTHROPIC_BASE_URL can never redirect traffic.
    anthropic_base_url: str = "https://api.anthropic.com"
    # Not a secret. A key that is not scoped to one workspace needs it on every
    # request (the API answers 400 without it); when set, the Anthropic client
    # sends it as the `anthropic-workspace-id` default header.
    anthropic_workspace_id: str | None = None
    llm_fast_model: str = "claude-haiku-5-5"
    llm_strong_model: str = "claude-sonnet-5-5"
    # SDK-level retries per call; the fallback client handles cross-call cooldown.
    llm_max_retries: int = Field(default=1, ge=0, le=5)
    llm_fallback_failure_threshold: int = Field(default=3, ge=1)
    llm_fallback_cooldown_s: float = Field(default=60.0, gt=0)

    prices_path: Path | None = None

    # Synthetic world (Phase 1): authored knowledge files and the generator seed.
    # A relative value is resolved against the repo root, not the working directory.
    knowledge_dir: Path = PROJECT_ROOT / "knowledge"
    data_seed: int = 20261120

    # Optional cross-encoder over the fused policy/FAQ top 8 (Phase 3.x). Off by
    # default: no candidate passed the 2026-11-21 bake-off (phase-03-rag.md). A
    # value is a ``retrieval.reranker.RERANKERS`` name, read only by
    # ``retrieval.reranker.configured_reranker``, which loads that model (a first
    # use downloads it under the disk guard). The Tier 1 gate never applies it.
    reranker: str | None = None

    # Tool layer (Phase 2). Timeouts are per attempt; reads retry once.
    tool_read_timeout_s: float = Field(default=0.5, gt=0)
    tool_write_timeout_s: float = Field(default=1.0, gt=0)
    # Stock: 1..stock_low_max units is "low"; an exact quantity is shown only up to
    # stock_display_cap, so large inventories are never revealed.
    stock_low_max: int = Field(default=3, ge=1)
    stock_display_cap: int = Field(default=5, ge=1)
    # phone_last4 checks on orders the caller does not own (exception matrix row 12).
    # Limits apply to the requester only; an order is never locked (owner decision
    # M4, 2026-11-20). Failures in the window: a staff alert at alert_failures, the
    # requester refused at max_failures; order_alert_failures across requesters
    # alerts staff about that order.
    order_lookup_caller_limit: int = Field(default=10, ge=1)
    order_lookup_caller_window_minutes: int = Field(default=60, ge=1)
    order_lookup_max_failures: int = Field(default=5, ge=1)
    order_lookup_alert_failures: int = Field(default=3, ge=1)
    order_lookup_failure_window_hours: int = Field(default=24, ge=1)
    order_lookup_order_alert_failures: int = Field(default=5, ge=1)
    # Failures on one order across requesters before phone verification for that
    # order is suspended for the window and every requester goes to staff.
    order_lookup_order_failure_budget: int = Field(default=5, ge=1)
    # Failures on one page across every requester and order before phone-tail
    # verification on that page is rate limited for the window (owners keep
    # direct access). With one fanpage this is a page-wide lever: owner decision.
    order_lookup_page_failure_budget: int = Field(default=50, ge=1)

    # Staff alerts (Phase 5), budgeted per page and window in three classes:
    # handoffs and verification failures (alert_page_cap; a high-priority ticket
    # is never held back), guard flags (alert_guard_cap) and stale takeovers
    # (alert_stale_cap, and as much again for escalations). Past a budget one open
    # ``alerts_capped`` marker per class
    # counts what was held back; ``handoff_failed`` is never capped. A complaint
    # ticket on a page that had complaint_page_limit of them in its window raises
    # no alert of its own: it collapses into the marker (complaints across
    # identities).
    alert_page_cap: int = Field(default=50, ge=1, le=10000)
    alert_guard_cap: int = Field(default=20, ge=1, le=10000)
    alert_stale_cap: int = Field(default=100, ge=1, le=10000)
    alert_page_window_minutes: int = Field(default=60, ge=1, le=1440)
    complaint_page_limit: int = Field(default=10, ge=1, le=10000)
    complaint_page_window_minutes: int = Field(default=60, ge=1, le=1440)

    # Pre-guards (Phase 5). The messaging window is the platform's: at most 24 h.
    guard_window_hours: int = Field(default=24, ge=1, le=24)
    # Per conversation: more than rate_max_messages customer messages in the window
    # get one notice, then silence until the window frees.
    guard_rate_max_messages: int = Field(default=20, ge=1, le=1000)
    guard_rate_window_minutes: int = Field(default=5, ge=1, le=1440)
    # Abuse strikes are counted in this window: the first warns, the next silences.
    guard_abuse_window_hours: int = Field(default=24, ge=1, le=720)
    # A VIP chat is handed off again only after this long without a VIP ticket.
    guard_vip_cooldown_hours: int = Field(default=24, ge=1, le=720)
    # Injection heuristic: ``log`` records it, ``warn`` also flags the turn (no tool
    # loop), ``block`` answers with a fixed redirect and no model call.
    guard_injection_action: Literal["log", "warn", "block"] = "warn"
    # Longer messages are cut to this at ingress, so the lexicons, the stored turn
    # and the model all read the same text.
    guard_scan_max_chars: int = Field(default=2000, ge=100, le=20000)

    # Stale takeover: a customer message waiting for staff this long re-alerts
    # staff; past the second threshold it escalates. Never an automatic release.
    takeover_stale_minutes: int = Field(default=30, ge=1, le=10080)
    takeover_escalate_minutes: int = Field(default=120, ge=1, le=10080)

    # Cost cap (Phase 5). Every model call reserves its worst case against three
    # scopes, each in a fixed window: the conversation, its page, everything. The
    # page and global scopes also cap the turns that reach the model.
    budget_conversation_usd: Decimal = Field(
        default=Decimal("0.05"), gt=0, le=Decimal("10")
    )
    budget_conversation_window_hours: int = Field(default=24, ge=1, le=720)
    budget_page_usd: Decimal = Field(default=Decimal("5.00"), gt=0, le=Decimal("10000"))
    budget_page_turns: int = Field(default=2000, ge=1, le=1_000_000)
    budget_page_window_minutes: int = Field(default=60, ge=1, le=1440)
    budget_global_usd: Decimal = Field(
        default=Decimal("20.00"), gt=0, le=Decimal("100000")
    )
    budget_global_turns: int = Field(default=5000, ge=1, le=10_000_000)
    budget_global_window_minutes: int = Field(default=60, ge=1, le=1440)
    # Prompt tokens are bounded by the bytes sent plus this many (message framing,
    # tool and schema wrappers the provider adds).
    budget_overhead_tokens: int = Field(default=500, ge=0, le=100_000)
    # Output bounds of the two model calls; they also feed the reservation.
    llm_understand_max_tokens: int = Field(default=1024, ge=64, le=8192)
    llm_fallback_max_tokens: int = Field(default=512, ge=64, le=8192)

    # Retention (Phase 5). Customer and bot text in `turns` is scrubbed after
    # this many days (the row, its seq and ids stay). The cost ledger's
    # windows and consumed turns are deleted after theirs, which must outlive
    # every budget window: deleting a window still running resets its cap.
    # At least a week. A conversation with an open handoff ticket keeps its text
    # while staff need it, up to the absolute maximum, then it is scrubbed anyway.
    retention_transcript_days: int = Field(default=30, ge=7, le=3650)
    retention_transcript_max_days: int = Field(default=30, ge=7, le=3650)
    # A draft order staff never converted loses its contact and note after this.
    retention_draft_days: int = Field(default=30, ge=7, le=3650)
    retention_ledger_days: int = Field(default=7, ge=1, le=3650)

    # Channels (Phase 6). The Messenger app secret signs every webhook POST; the
    # verify token answers the subscription handshake. The page tokens' keys are
    # the page allow-list: a page not listed is never queued, budgeted or sent to.
    messenger_app_secret: SecretStr | None = None
    messenger_verify_token: SecretStr | None = None
    messenger_page_tokens: dict[str, SecretStr] = Field(default_factory=dict)
    webhook_max_body_bytes: int = Field(default=262_144, ge=1024, le=4_194_304)
    # The durable queue: a claimed chat is someone else's until its lease ends;
    # the worker renews it every third of the lease while the turn runs.
    ingress_lease_seconds: int = Field(default=20, ge=5, le=3600)
    ingress_max_attempts: int = Field(default=5, ge=1, le=100)
    # Debounce: a burst waits this long after its last message (longer while it
    # is only a greeting such as "shop ơi"), never past the cap from its first.
    ingress_debounce_ms: int = Field(default=800, ge=0, le=10_000)
    ingress_debounce_greeting_ms: int = Field(default=2000, ge=0, le=10_000)
    ingress_debounce_max_ms: int = Field(default=3000, ge=0, le=30_000)
    # Supersede: a newer message restarts a turn that has had no effect yet, at
    # most this many times and only within the turn deadline.
    turn_deadline_seconds: int = Field(default=12, ge=1, le=120)
    turn_recompute_max: int = Field(default=2, ge=0, le=10)
    # Replays of a message a shared budget refused, one per budget window.
    ingress_replay_max: int = Field(default=6, ge=1, le=100)
    # A held write is retried this often, and handed to staff after the bound.
    held_retry_seconds: int = Field(default=60, ge=5, le=3600)
    held_write_max_minutes: int = Field(default=30, ge=1, le=1440)
    # The outbox: a send that never left is retried; one that may have left is not.
    outbox_max_attempts: int = Field(default=3, ge=1, le=20)
    outbox_retry_seconds: int = Field(default=30, ge=1, le=3600)
    outbox_lease_seconds: int = Field(default=60, ge=5, le=3600)
    # The process loop (``fashioncs run``): an idle job waits this long before
    # it looks again, the sweeps run this often, and a job that failed waits
    # this long before its next try (the others keep running).
    loop_idle_ms: int = Field(default=500, ge=50, le=10_000)
    loop_sweep_seconds: int = Field(default=60, ge=5, le=3600)
    loop_error_backoff_seconds: int = Field(default=5, ge=1, le=300)
    # A job failing this many steps in a row is broken (a schema mismatch, a
    # revoked token): the process stops and exits non-zero instead of looking
    # healthy while no customer gets an answer (12 x 5 s: about a minute).
    loop_failure_limit: int = Field(default=12, ge=1, le=1000)
    # A reply whose result stayed unknown this long with no echo confirming it
    # is reported to staff (one counting alert per page and alert window).
    outbox_unconfirmed_alert_minutes: int = Field(default=10, ge=1, le=1440)
    # The Send API (docs/library-notes.md, "Meta Messenger Platform"). The
    # version is pinned here, the one place it changes; a request is bounded by
    # the timeout (a total, connect to last byte), which must end before the
    # outbox lease does. ``[0-9]``, not ``\d``: the pattern engine's ``\d``
    # matches any Unicode digit.
    graph_api_version: str = Field(default="v27.0", pattern=r"^v[0-9]{1,3}\.[0-9]$")
    graph_timeout_seconds: float = Field(default=10.0, gt=0, le=60)
    # A rate-limited reply waits as long as the platform says, up to this.
    graph_rate_limit_wait_max_seconds: int = Field(default=3600, ge=60, le=86_400)
    # Our Meta app's id: an echo is our own reply only when it names this app
    # (the Page Inbox and other apps send echoes too). Required in prod once a
    # page is connected; unset elsewhere: not checked.
    messenger_app_id: str | None = Field(default=None, pattern=r"^[0-9]{1,32}$")
    # The apps whose page echoes are staff replies, which take the chat. Any
    # other app (an away message, a broadcast or CRM tool) takes nothing. The
    # default is the Page Inbox's id, unverified until the first live smoke.
    messenger_staff_app_ids: tuple[str, ...] = ("263902037430900",)

    @field_validator("knowledge_dir")
    @classmethod
    def _anchor_knowledge_dir(cls, value: Path) -> Path:
        return value if value.is_absolute() else PROJECT_ROOT / value

    @field_validator("reranker")
    @classmethod
    def _known_reranker(cls, value: str | None) -> str | None:
        from fashioncs.retrieval.reranker import RERANKERS

        if value is not None and value not in RERANKERS:
            raise ValueError(f"reranker must be one of {sorted(RERANKERS)}")
        return value

    @field_validator("anthropic_base_url")
    @classmethod
    def _base_url_is_safe(cls, value: str) -> str:
        """The API key is sent to this URL: https only, plain http only on loopback."""
        parts = urlsplit(value)
        if parts.scheme == "https" and parts.hostname:
            return value
        if parts.scheme == "http" and parts.hostname in _LOOPBACK_HOSTS:
            return value
        raise ValueError(
            "anthropic_base_url must be https (plain http only on loopback)"
        )

    @field_validator("anthropic_workspace_id")
    @classmethod
    def _workspace_id_is_header_safe(cls, value: str | None) -> str | None:
        """It becomes an HTTP header value: an id token only, never free text."""
        if value is None:
            return None
        if not _WORKSPACE_ID.fullmatch(value):
            raise ValueError(
                "anthropic_workspace_id must be 1-128 characters"
                " of A-Z, a-z, 0-9, _ or -"
            )
        return value

    @model_validator(mode="after")
    def _alert_before_refusal(self) -> Self:
        # Staff must hear about a requester before that requester is refused.
        if self.order_lookup_alert_failures > self.order_lookup_max_failures:
            raise ValueError(
                "order_lookup_alert_failures must not exceed order_lookup_max_failures"
            )
        if (
            self.order_lookup_order_alert_failures
            > self.order_lookup_order_failure_budget
        ):
            raise ValueError(
                "order_lookup_order_alert_failures must not exceed "
                "order_lookup_order_failure_budget"
            )
        if self.order_lookup_page_failure_budget < self.order_lookup_max_failures:
            # One requester alone must never spend the whole page's budget.
            raise ValueError(
                "order_lookup_page_failure_budget must not be below "
                "order_lookup_max_failures"
            )
        return self

    @model_validator(mode="after")
    def _page_within_global(self) -> Self:
        # One page alone must never be allowed more than everything together.
        if self.budget_page_usd > self.budget_global_usd:
            raise ValueError("budget_page_usd must not exceed budget_global_usd")
        if self.budget_page_turns > self.budget_global_turns:
            raise ValueError("budget_page_turns must not exceed budget_global_turns")
        if self.budget_conversation_usd > self.budget_page_usd:
            raise ValueError("budget_conversation_usd must not exceed budget_page_usd")
        if self.budget_page_window_minutes > self.budget_global_window_minutes:
            # The comparisons above assume the page window fits in the global one.
            raise ValueError(
                "budget_page_window_minutes must not exceed "
                "budget_global_window_minutes"
            )
        return self

    @model_validator(mode="after")
    def _ticket_maximum_after_retention(self) -> Self:
        # The maximum only lengthens the window for open tickets, never shortens it.
        if self.retention_transcript_max_days < self.retention_transcript_days:
            raise ValueError(
                "retention_transcript_max_days must not be under "
                "retention_transcript_days"
            )
        return self

    @model_validator(mode="after")
    def _send_ends_inside_its_lease(self) -> Self:
        if self.graph_timeout_seconds >= self.outbox_lease_seconds:
            raise ValueError("graph_timeout_seconds must be under outbox_lease_seconds")
        return self

    @model_validator(mode="after")
    def _debounce_in_order(self) -> Self:
        if not (
            self.ingress_debounce_ms
            <= self.ingress_debounce_greeting_ms
            <= self.ingress_debounce_max_ms
        ):
            raise ValueError(
                "ingress_debounce_ms <= ingress_debounce_greeting_ms <= "
                "ingress_debounce_max_ms is needed"
            )
        return self

    @model_validator(mode="after")
    def _ledger_outlives_windows(self) -> Self:
        # A budget row does not store its window length: the purge is safe only
        # when every window has ended long before the retention cutoff.
        longest_minutes = max(
            self.budget_conversation_window_hours * 60,
            self.budget_page_window_minutes,
            self.budget_global_window_minutes,
        )
        if self.retention_ledger_days * 24 * 60 <= longest_minutes:
            raise ValueError(
                "retention_ledger_days must outlive the longest budget window"
            )
        return self

    @model_validator(mode="after")
    def _escalate_after_stale(self) -> Self:
        # The escalation is the second signal: it must come after the re-alert.
        if self.takeover_escalate_minutes <= self.takeover_stale_minutes:
            raise ValueError(
                "takeover_escalate_minutes must exceed takeover_stale_minutes"
            )
        if self.complaint_page_limit > self.alert_page_cap:
            # The complaint limit is meant to trip before the page-wide cap.
            raise ValueError("complaint_page_limit must not exceed alert_page_cap")
        return self

    @model_validator(mode="after")
    def _prod_is_hardened(self) -> Self:
        if self.app_mode != "prod":
            return self
        if self.postgres_password is None:
            raise ValueError("prod requires FASHIONCS_POSTGRES_PASSWORD to be set")
        if urlsplit(self.anthropic_base_url).hostname != ANTHROPIC_API_HOST:
            raise ValueError(
                f"prod requires anthropic_base_url on {ANTHROPIC_API_HOST}"
            )
        if self.guard_injection_action == "log":
            # ``log`` is for tuning the lexicon offline; prod at least flags.
            raise ValueError("prod requires guard_injection_action warn or block")
        if self.trace_hash_key is None:
            raise ValueError("prod requires FASHIONCS_TRACE_HASH_KEY to be set")
        if self.messenger_page_tokens and self.messenger_app_id is None:
            # Unset, any app's echo carrying one of our ids would mark it sent.
            raise ValueError("prod requires FASHIONCS_MESSENGER_APP_ID with a page")
        return self

    @field_validator("messenger_page_tokens")
    @classmethod
    def _known_page_ids(cls, value: dict[str, SecretStr]) -> dict[str, SecretStr]:
        for page_id in value:
            if PAGE_ID.fullmatch(page_id) is None:
                raise ValueError("a page id is 1 to 64 letters, digits, - or _")
        return value

    @field_validator("messenger_staff_app_ids")
    @classmethod
    def _staff_app_ids(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for app_id in value:
            if APP_ID.fullmatch(app_id) is None:
                raise ValueError("messenger_staff_app_ids holds app ids of digits")
        return value

    @field_validator("trace_hash_key")
    @classmethod
    def _long_trace_key(cls, value: SecretStr | None) -> SecretStr | None:
        if value is not None and len(value.get_secret_value()) < MIN_TRACE_KEY_CHARS:
            raise ValueError(
                f"trace_hash_key needs at least {MIN_TRACE_KEY_CHARS} characters"
            )
        return value

    def database_url(self) -> URL:
        """Build the async SQLAlchemy URL; the password stays out of ``repr``."""
        return URL.create(
            drivername="postgresql+asyncpg",
            username=self.postgres_user,
            password=(
                self.postgres_password.get_secret_value()
                if self.postgres_password is not None
                else None
            ),
            host=self.postgres_host,
            port=self.postgres_port,
            database=self.postgres_db,
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached process settings."""
    return Settings()
