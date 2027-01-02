import hashlib
import json
from dataclasses import replace

import httpx
import pytest

from app import paid_verifier_pilot as pilot
from app.verification import ResolvedCitation
from app.verification_cost import BudgetLedger, RATES
from app.verification_proposal import VerificationInput


def example():
    text = "Example sentence supports the sample claim."
    sha = hashlib.sha256(text.encode()).hexdigest()
    e = ResolvedCitation("evaluation-0", "private-source-not-sent", "passage",
                         sha, sha, "title-not-sent", "https://example.invalid/no-send",
                         None, None, text, "not_applicable")
    return pilot.PublicCase("case-id-not-sent", "supports",
                            VerificationInput("Sample claim", "a" * 64, (e,)))


def ledger():
    return BudgetLedger(RATES[pilot.MODELS[0]].cost(pilot.MAX_INPUT, pilot.MAX_OUTPUT)*2, 2)


def response(req, modify=None):
    result = pilot.simulated_response(req)
    if req.url.path == "/v1/responses" and modify:
        result = result.json()
        modify(result)
        return httpx.Response(200, json=result)
    return result


def call(modify=None, *, supplied=None, budget=None):
    seen = []
    l = budget or ledger()
    def handler(req):
        seen.append(req)
        return response(req, modify)
    result = pilot.mock_case(httpx.MockTransport(handler), supplied or example(), pilot.MODELS[0], l)
    return result, l, seen


def message(r, data):
    r["output"][0]["content"][0]["text"] = json.dumps(data)


def test_request_uses_only_claim_and_excerpt_and_explicit_no_tools():
    r = json.loads(pilot.payload(example(), pilot.MODELS[0]))
    assert not r["store"] and not r["background"] and not r["stream"]
    assert r["tools"] == [] and r["tool_choice"] == "none"
    assert r["prompt_cache_options"] == {"mode":"explicit"}
    assert r["service_tier"] == "default" and r["max_output_tokens"] == 4096
    content = json.loads(r["input"][1]["content"])
    assert set(content) == {"claim", "evidence"}
    assert set(content["evidence"][0]) == {"evidence_id", "excerpt"}
    for secret in ("case-id-not-sent", "private-source-not-sent", "title-not-sent", "no-send", "a"*64):
        assert secret not in json.dumps(r)


def test_mock_preflight_and_settlement_with_exact_grounding():
    result, l, seen = call(lambda r: message(r, {"status":"supports","citations":[
        {"evidence_id":"evaluation-0","relationship":"supports","quote":"supports the sample claim."}]}))
    assert [req.url.path for req in seen] == ["/v1/responses/input_tokens", "/v1/responses"]
    assert "Authorization" not in seen[0].headers
    assert result["checks"][0]["status"] == "supports"
    assert all(c["status"] == "unknown" for c in result["checks"][1:])
    assert result["public_verdict"] == "insufficient_evidence"
    assert l.spent == RATES[pilot.MODELS[0]].cost(1200, 300)
    assert not l.halted and not l.reserved


def test_insufficient_budget_denies_before_any_request():
    result, l, seen = call(budget=BudgetLedger(1, 1))
    assert result["status"] == "not_attempted" and not seen and l.attempts == 0


def test_wrong_quote_rejected_but_known_charge_settled():
    result, l, _ = call(lambda r: message(r, {"status":"supports","citations":[
        {"evidence_id":"evaluation-0","relationship":"supports","quote":"invented quote"}]}))
    assert result["status"] == "rejected" and l.spent > 0 and not l.reserved


@pytest.mark.parametrize("change", [
    lambda r: r.pop("usage"),
    lambda r: r["usage"]["input_tokens_details"].update(cache_write_tokens=1),
    lambda r: r["usage"]["input_tokens_details"].update(cached_tokens=1),
    lambda r: r.update(service_tier="fast"),
    lambda r: r.update(model="unknown-model"),
    lambda r: r["usage"].update(total_tokens=1),
    lambda r: r["usage"]["output_tokens_details"].update(reasoning_tokens=301),
    lambda r: r["usage"].update(input_tokens=True),
    lambda r: r["output"].append({"type":"web_search_call"}),
])
def test_unknown_or_unsupported_billing_retains_reservation(change):
    result, l, seen = call(change)
    assert result["status"] == "billing_unverified" and l.halted and l.reserved and l.spent == 0
    assert len(seen) == 2
    result2, _, seen2 = call(budget=l)
    assert result2["status"] == "not_attempted" and not seen2


def test_actual_token_overrun_accounted_then_halts():
    result, l, seen = call(lambda r: r["usage"].update(output_tokens=4097, total_tokens=5297))
    assert result["status"] == "budget_overrun" and l.halted and not l.reserved
    assert l.spent == RATES[pilot.MODELS[0]].cost(1200,4097)
    assert len(seen) == 2


@pytest.mark.parametrize("change", [
    lambda r: r.update(status="incomplete"),
    lambda r: r["output"][0]["content"][0].update(type="refusal"),
    lambda r: message(r, {"status":"unknown", "citations":[], "extra":True}),
])
def test_known_usage_invalid_output_no_retry(change):
    result, l, seen = call(change)
    assert result["status"] == "rejected" and l.spent > 0 and not l.reserved
    assert len(seen) == 2


def test_count_exceeds_ceiling_no_generation_request():
    seen = []
    def handler(req):
        seen.append(req.url.path)
        return httpx.Response(200, json={"object":"response.input_tokens","input_tokens":4097})
    l = ledger()
    result = pilot.mock_case(httpx.MockTransport(handler), example(), pilot.MODELS[0], l)
    assert result["status"] == "billing_unverified" and l.halted and l.reserved
    assert seen == ["/v1/responses/input_tokens"]


def test_transport_timeout_retains_budget_and_no_retry():
    seen = []
    def handler(req):
        seen.append(req.url.path)
        raise httpx.ReadTimeout("synthetic")
    l = ledger()
    assert pilot.mock_case(httpx.MockTransport(handler),example(),pilot.MODELS[0],l)["status"] == "billing_unverified"
    assert l.halted and l.reserved and seen == ["/v1/responses/input_tokens"]


def test_no_real_transport_accepted():
    with pytest.raises(ValueError, match="MockTransport"):
        pilot.mock_case(httpx.HTTPTransport(), example(), pilot.MODELS[0], ledger())


def test_mutated_evidence_refused_before_budget():
    c = example()
    c = replace(c, request=replace(c.request, evidence=(replace(c.request.evidence[0],excerpt="changed"),)))
    result, l, seen = call(supplied=c)
    assert result["status"] == "not_attempted" and l.attempts == 0 and not seen


def test_oversize_response_retains_budget():
    seen = []
    def handler(req):
        seen.append(req.url.path)
        return httpx.Response(200, content=b"x"*(pilot.MAX_RESPONSE_BYTES+1))
    l = ledger()
    assert pilot.mock_case(httpx.MockTransport(handler), example(),pilot.MODELS[0],l)["status"] == "billing_unverified"
    assert l.halted and l.reserved and len(seen) == 1


def test_frozen_pilot_digest_detects_changed_labels_or_input(monkeypatch):
    c = example()
    monkeypatch.setattr(pilot,"PILOT_SHA256",pilot.pilot_digest([c]))
    assert pilot.verify_pilot([c]) == pilot.PILOT_SHA256
    with pytest.raises(ValueError, match="input drift"):
        pilot.verify_pilot([replace(c,expected="unknown")])
