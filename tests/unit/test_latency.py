"""The frozen latency protocol and the blended quantile (Phase 7.5)."""

from __future__ import annotations

import pytest
from pydantic import SecretStr
from typer.testing import CliRunner

from fashioncs import cli
from fashioncs.config import PROJECT_ROOT, Settings
from fashioncs.eval.families import coverage_set
from fashioncs.eval.latency import (
    LatencyFileError,
    SendProfile,
    Span,
    _parts,
    batches,
    digest,
    gated_p95,
    journey_weights,
    load_protocol,
    quantile,
)
from fashioncs.knowledge.normalize import load_teencode

PROTOCOL = PROJECT_ROOT / "eval" / "latency_protocol.yaml"
# Frozen 2026-11-25. Changing the protocol is an owner decision: change this too.
FROZEN_DIGEST = "0a3b01bcaa468ed6f45ae70342cc272652cf5b3d487e3dce39c6b9e917d04c18"
runner = CliRunner()


def test_the_protocol_is_the_frozen_one() -> None:
    assert digest(PROTOCOL) == FROZEN_DIGEST


def test_the_weights_follow_the_stated_rule_from_the_committed_set() -> None:
    teencode = load_teencode(PROJECT_ROOT / "knowledge" / "teencode.yaml")
    scenarios = coverage_set(PROJECT_ROOT / "eval" / "families", teencode)

    assert load_protocol(PROTOCOL).weights == journey_weights(scenarios)


def test_the_send_profile_hits_its_declared_quantiles() -> None:
    profile = SendProfile(p50_ms=250, p95_ms=900)

    assert profile.sample_s(0.5) == pytest.approx(0.250)
    assert profile.sample_s(0.95) == pytest.approx(0.900)


def _spans(journey: str, *seconds: float) -> list[Span]:
    return [Span(journey, "t", "single", "warm", s, 1) for s in seconds]


def test_the_blended_quantile_weighs_journeys_not_span_counts() -> None:
    # Ten fast smalltalk turns, one slow policy turn: at equal weights the
    # median is the slow one's half of the mass, whatever the counts.
    spans = _spans("smalltalk", *[1.0] * 10) + _spans("policy", 5.0)
    weights = {"smalltalk": 0.5, "policy": 0.5}

    assert quantile(spans, 0.5, weights) == 1.0
    assert quantile(spans, 0.51, weights) == 5.0
    assert quantile(spans, 0.95, {"smalltalk": 0.99, "policy": 0.01}) == 1.0


def test_a_journey_with_no_span_drops_out_and_the_rest_renormalise() -> None:
    spans = _spans("policy", 2.0, 4.0)

    assert quantile(spans, 0.5, {"policy": 0.3, "stock": 0.7}) == 2.0
    with pytest.raises(ValueError, match="no span"):
        quantile([], 0.5, {"policy": 1.0})


def test_a_span_of_a_journey_the_protocol_does_not_weigh_is_refused() -> None:
    spans = _spans("policy", 2.0) + _spans("loyalty", 9.0)

    with pytest.raises(ValueError, match="does not weigh"):
        quantile(spans, 0.5, {"policy": 1.0})


def test_a_burst_opening_is_split_between_words() -> None:
    assert _parts("Cho mình hỏi đơn LS-90003", 2) == ["Cho mình hỏi", "đơn LS-90003"]
    assert _parts("Shop", 3) == ["Shop"]


def test_eval_latency_refuses_without_a_key_or_a_yes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def never(*_a: object) -> None:
        raise AssertionError("a latency run must not start")

    monkeypatch.setattr(cli, "_latency", never)
    no_key = runner.invoke(cli.app, ["eval", "latency", "--yes"])
    keyed = Settings(_env_file=None, anthropic_api_key=SecretStr("sk-test-not-real"))
    monkeypatch.setattr(cli, "get_settings", lambda: keyed)
    no_yes = runner.invoke(cli.app, ["eval", "latency"])
    off_protocol = runner.invoke(cli.app, ["eval", "latency", "--yes", "--burst", "x"])

    assert no_key.exit_code == 2
    assert "no model key" in no_key.output
    assert no_yes.exit_code == 2
    assert "add --yes" in no_yes.output
    assert off_protocol.exit_code == 2


def test_a_batch_never_holds_two_conversations_on_one_psid() -> None:
    teencode = load_teencode(PROJECT_ROOT / "knowledge" / "teencode.yaml")
    scenarios = coverage_set(PROJECT_ROOT / "eval" / "families", teencode)
    owners = {"3685338503422582", "1360813716418048", "5778349017296899"}

    out = batches(scenarios, 4, owners)
    flat = [item for batch in out for item in batch]

    assert sorted(s.id for _, s in flat) == sorted(s.id for s in scenarios)
    assert all(len({p for p, _ in b}) == len(b) <= 4 for b in out)
    # An owner keeps its own PSID (the owner path); a stranger gets a fresh one.
    assert all(p == s.caller_psid for p, s in flat if s.caller_psid in owners)
    strangers = [p for p, s in flat if s.caller_psid not in owners]
    assert len(set(strangers)) == len(strangers)
    assert not set(strangers) & owners


def test_only_a_run_of_the_committed_protocol_gives_the_gated_p95() -> None:
    run = {
        "protocol_digest": FROZEN_DIGEST,
        "burst": "single",
        "concurrency": 1,
        "blended_p95_s": 4.2,
    }

    assert gated_p95(run, PROTOCOL) == 4.2
    # Any other run of the protocol is reported, never gated (s47).
    assert gated_p95(run | {"burst": "two_quick"}, PROTOCOL) is None
    assert gated_p95(run | {"concurrency": 4}, PROTOCOL) is None
    with pytest.raises(LatencyFileError, match="committed protocol"):
        gated_p95(run | {"protocol_digest": "0" * 64}, PROTOCOL)
    with pytest.raises(LatencyFileError, match="no burst"):
        gated_p95({k: v for k, v in run.items() if k != "burst"}, PROTOCOL)
    with pytest.raises(LatencyFileError, match="positive"):
        gated_p95(run | {"blended_p95_s": "4.2"}, PROTOCOL)
