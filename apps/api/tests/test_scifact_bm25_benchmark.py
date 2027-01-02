from app.scifact_bm25_benchmark import BM25Index, score_ranking, supplied_records, gold_rationales
import pytest

def test_rare_term_boost_and_length_normalization():
    idx = BM25Index([("a","a1","common",2), ("a","a1","rare",1),
                     ("b","b1","common",2), ("b","b1","filler",10),
                     ("c","c1","common",2), ("c","c1","filler",1)])
    assert idx.search(["common","rare"]) == [("a","a1"),("c","c1"),("b","b1")]
    assert idx.search(["rare","rare"]) == []
    assert idx.search(["common","rare","rare"]) == idx.search(["common","rare"])

def test_deterministic_ties_and_empty_passages():
    idx = BM25Index([("s","b","common",1),("s","a","common",1),("e","e1",None,None)])
    assert idx.n == 3
    assert idx.search(["common","unknown"]) == [("s","a"),("s","b")]

def test_bad_index_rejected():
    with pytest.raises(ValueError):
        BM25Index([("s","p","term",0)])
    with pytest.raises(ValueError):
        BM25Index([("s","p","term",1),("s","p","term",1)])
    with pytest.raises(ValueError):
        BM25Index([("s","p",None,None)])

def test_rationale_requires_all_sentences_in_one_gold_excerpt():
    ranked=[("s1","p1"),("s1","p2"),("s2","p3"),("s3","p4"),("s4","p5")]
    rationale={"s1":[("sentence one.","sentence two.")],"s4":[("complete.",)]}
    excerpts={("s1","p1"):"sentence one.",("s1","p2"):"sentence two.",
              ("s2","p3"):"complete.",("s3","p4"):"irrelevant.",("s4","p5"):"complete."}
    result=score_ranking(ranked,rationale,excerpts)
    assert result["top3_supplied_gold"]
    assert not result["top3_supplied_rationale"]
    assert result["top10_rationale"]
    assert supplied_records(ranked)==[("s1","p1"),("s2","p3"),("s3","p4")]
    excerpts[("s1","p1")]="sentence one. sentence two."
    assert score_ranking(ranked,rationale,excerpts)["top3_supplied_rationale"]

def test_rationale_rejects_invalid_index():
    corpus=[{"doc_id":1,"abstract":["Sentence one."]}]
    claims=[{"id":1,"evidence":{"1":[{"sentences":[1],"label":"SUPPORT"}]}}]
    with pytest.raises(ValueError):
        gold_rationales(corpus,claims)
