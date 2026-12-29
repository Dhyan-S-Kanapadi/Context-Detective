from pathlib import Path
from types import SimpleNamespace

import pytest

from app.visual_holdout_benchmark import (
    HOLDOUT_SHA, Observation, calibrate, load_holdout, metrics, observe,
)

BENCHMARKS=Path(__file__).resolve().parents[3]/"evals"/"benchmarks"


def test_holdout_manifest_independent_pinned_mission_groups(tmp_path):
    dev=BENCHMARKS/"nasa_apollo_v1.json"
    test=BENCHMARKS/"nasa_apollo_holdout_v1.json"
    rows,digest=load_holdout(test,dev)
    assert len(rows)==12 and digest==HOLDOUT_SHA
    assert {row["mission"] for row in rows}=={14,16}
    altered=tmp_path/"changed.json"
    altered.write_bytes(test.read_bytes()+b" ")
    with pytest.raises(ValueError,match="pinned digest"):
        load_holdout(altered,dev)


@pytest.mark.parametrize("target,expected",[("a",Observation(True,.9,.8)),
                                             ("b",Observation(False,.9,.9)),
                                             ("c",Observation(False,.9,.9))])
def test_absent_target_is_best_other_source(target,expected):
    hits=[SimpleNamespace(source_id="a",cosine_similarity=.9),
          SimpleNamespace(source_id="b",cosine_similarity=.8)]
    assert observe(target,hits)==expected


def test_invalid_or_duplicate_ranks_rejected():
    hit=SimpleNamespace(source_id="a",cosine_similarity=.9)
    with pytest.raises(ValueError,match="unique"):
        observe("a",[hit,hit])
    with pytest.raises(ValueError,match="scores"):
        observe("a",[hit,SimpleNamespace(source_id="b",cosine_similarity=.95)])


def test_calibration_strict_floor_and_heldout_errors():
    floor,result=calibrate([Observation(True,.95,.8),Observation(False,.85,.85),
                            Observation(True,.85,.70)])
    assert floor==.85 and result["positive_admitted"]==1
    assert result["positive_wrong"]==result["absent_false_matches"]==0
    holdout=metrics([Observation(True,.9,.88),Observation(False,.9,.9)],floor)
    assert holdout["positive_wrong"]==1 and holdout["absent_false_matches"]==2


def test_zero_coverage_is_not_perfect_accuracy():
    floor,result=calibrate([Observation(False,.9,.9)])
    assert floor==.9 and result["conditional_accuracy"] is None


def test_policy_pinned_digest_and_identity(tmp_path):
    import json
    import hashlib
    from app.embeddings import EmbeddingIdentity
    from app.visual_holdout_benchmark import binding, load_policy
    provider=SimpleNamespace(identity=EmbeddingIdentity("model","revision",512,"preprocessing"))
    file=tmp_path/"policy.json"
    policy={**binding(provider),"strict_floor":.85,"development_metrics":{}}
    raw=json.dumps(policy).encode()
    file.write_bytes(raw)
    digest=hashlib.sha256(raw).hexdigest()
    assert load_policy(file,digest,provider)==policy
    with pytest.raises(ValueError,match="digest"):
        load_policy(file,"0"*64,provider)
    other=SimpleNamespace(identity=EmbeddingIdentity("model","OTHER",512,"preprocessing"))
    with pytest.raises(ValueError,match="invalid frozen"):
        load_policy(file,digest,other)
