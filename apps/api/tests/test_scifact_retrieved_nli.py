import json
from dataclasses import replace

import pytest

from app import scifact_retrieved_nli as benchmark
from app.verification import ResolvedCitation
from app.verification_proposal import VerificationInput


def test_sample_fixed_and_bounded():
    rows = [{"id": i, "evidence": {"1": []} if i < 50 else {}} for i in range(80)]
    first = benchmark.select_sample(rows)
    assert first == benchmark.select_sample(list(reversed(rows)))
    assert len(first) == 60
    assert sum(bool(r["evidence"]) for r in first) == 40
    with pytest.raises(ValueError):
        benchmark.select_sample(rows[:10])


def test_top_distinct_sources_preserve_order():
    assert benchmark.choose_records([("s1", "p1"), ("s1", "p2"), ("s2", "p3"),
                                     ("s3", "p4"), ("s4", "p5")]) == [
                                         ("s1", "p1"), ("s2", "p3"), ("s3", "p4")]
    with pytest.raises(ValueError):
        benchmark.choose_records([("s", "p")] * 11)


def request():
    e = ResolvedCitation("p1", "s1", "passage", "a"*64, "b"*64, "title",
                         "https://example.invalid", None, None, "evidence sentence", "not_applicable")
    return VerificationInput("claim", "0"*64, (e,))


class Provider:
    calls = 0
    def propose(self, given):
        self.calls += 1
        assert given.evidence
        return json.dumps({"checks":[
            {"aspect":"claim","status":"supports","citations":[
                {"evidence_id":"p1","quote":"evidence sentence","relationship":"supports"}]},
            *[{"aspect":a,"status":"unknown","citations":[]} for a in ("image","date","location")]
        ]})


def test_paired_assessment_does_not_double_call_or_infer_unannotated_truth():
    same = request()
    cases = [dict(case_id=1, policy="strict", expected="unannotated",
                  gold_source_hit=False, gold_top10_hit=False, request=same),
             dict(case_id=1, policy="zero-hit-or-fallback", expected="unannotated",
                  gold_source_hit=False, gold_top10_hit=False, request=same),
             dict(case_id=2, policy="strict", expected="contradicts",
                  gold_source_hit=False, gold_top10_hit=False, request=replace(same,evidence=())),
             dict(case_id=2, policy="zero-hit-or-fallback", expected="contradicts",
                  gold_source_hit=False, gold_top10_hit=True, request=same)]
    provider = Provider()
    result = benchmark.assess_cases(cases, provider)
    assert provider.calls == 2
    assert result["unique_assessments"] == 3
    groups = {(r["policy"], r["cohort"]):r for r in result["groups"]}
    assert groups[("strict","unannotated")]["pred_supports"] == 1
    assert "matches_annotation" not in groups[("strict","unannotated")]
    assert groups[("strict","annotated_no_gold_source_hit")]["pred_unknown"] == 1
    assert groups[("zero-hit-or-fallback","annotated_no_gold_source_hit")]["differs_from_annotation"] == 1
    assert groups[("zero-hit-or-fallback","annotated_no_gold_source_hit")]["top10_gold_hit"] == 1
    assert benchmark.canonical_digest(cases) != benchmark.canonical_digest(cases[::-1])


def test_fabricated_quote_rejected_by_real_grounding():
    class Invented:
        def propose(self, given):
            return Provider().propose(given).replace("evidence sentence","fake quote")
    assert benchmark.assess_prediction(Invented(), request()) == "rejected"


def test_bm25_policy_preserves_exact_frozen_baseline(monkeypatch):
    same = request()
    strict = dict(case_id=1, policy="strict", expected="unannotated",
                  gold_source_hit=False, gold_top10_hit=False, request=same)
    fallback = dict(strict, policy="zero-hit-or-fallback")
    bm25 = dict(strict, policy="zero-hit-bm25-fallback")
    digest = benchmark.canonical_digest([strict, fallback])
    monkeypatch.setattr(benchmark, "BASELINE_SHA256", digest)
    assert benchmark.verify_baseline([strict, fallback, bm25]) == digest
    with pytest.raises(ValueError, match="baseline input drift"):
        benchmark.verify_baseline([strict, dict(fallback, gold_top10_hit=True), bm25])


def test_same_record_but_different_excerpt_gets_independent_assessment():
    first = request()
    second = replace(first, evidence=(replace(first.evidence[0], excerpt="different sentence"),))
    cases = [dict(case_id=1, policy=policy, expected="unannotated",
                  gold_source_hit=False, gold_top10_hit=False, request=req)
             for policy, req in zip(benchmark.POLICIES, (first, first, second))]
    provider = Provider()
    result = benchmark.assess_cases(cases, provider)
    assert provider.calls == 2
    assert result["unique_assessments"] == 2
    assert result["groups"][-1]["pred_rejected"] == 1


def test_window_policy_keeps_prior_three_rankings_exact(monkeypatch):
    same = request()
    strict = dict(case_id=1, policy="strict", expected="unannotated",
                  gold_source_hit=False, gold_top10_hit=False, request=same)
    baseline = [dict(strict, policy=p) for p in benchmark.POLICIES]
    digest = benchmark.canonical_digest(baseline)
    monkeypatch.setattr(benchmark, "BM25_BASELINE_SHA256", digest)
    window = dict(strict, policy=benchmark.WINDOW_POLICY)
    assert benchmark.verify_bm25_baseline(baseline + [window]) == digest
    with pytest.raises(ValueError, match="BM25 baseline input drift"):
        benchmark.verify_bm25_baseline(baseline[::-1] + [window])
