from pathlib import Path
import hashlib
import io

from PIL import Image
import pytest

from app.visual_retrieval_benchmark import (
    MANIFEST_SHA256, load_manifest, load_original, make_cases, source_id,
    transformed_query, verify_clip_cache, CLIP_SNAPSHOT,
)

MANIFEST=Path(__file__).resolve().parents[3]/"evals"/"benchmarks"/"nasa_apollo_v1.json"


def test_public_archive_manifest_and_case_pairs():
    rows,digest=load_manifest(MANIFEST)
    assert digest==MANIFEST_SHA256 and len(rows)==12
    assert len({source_id(row) for row in rows})==12
    cases=make_cases(rows)
    assert len(cases)==24
    for row,group,query in cases:
        assert row["nasa_id"] not in query
        assert ("Apollo "+str(row["mission"]) in query)==(group=="aligned")


def test_manifest_hash_mismatch_rejected(tmp_path):
    file=tmp_path/"manifest.json"
    file.write_bytes(MANIFEST.read_bytes()+b"\n")
    with pytest.raises(ValueError,match="pinned digest"):
        load_manifest(file)


def test_verified_image_bytes_and_transform(tmp_path):
    stream=io.BytesIO()
    Image.new("RGB",(640,600),"gray").save(stream,format="JPEG")
    data=stream.getvalue()
    path=tmp_path/"test.jpg"
    path.write_bytes(data)
    row={"filename":"test.jpg","bytes":len(data),"sha256":hashlib.sha256(data).hexdigest()}
    with load_original(tmp_path,row) as image:
        with transformed_query(image) as query:
            assert max(query.size)==320 and query.mode=="RGB"
    path.write_bytes(data+b"changed")
    with pytest.raises(ValueError,match="do not match"):
        load_original(tmp_path,row)


def test_clip_cache_refuses_unpinned_bytes(tmp_path):
    root=tmp_path/CLIP_SNAPSHOT/"0_CLIPModel"
    root.mkdir(parents=True)
    (root/"config.json").write_bytes(b"bad")
    with pytest.raises(ValueError,match="invalid CLIP"):
        verify_clip_cache(tmp_path)
