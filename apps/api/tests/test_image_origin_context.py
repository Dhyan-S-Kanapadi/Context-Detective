import uuid
import pytest

from app.retrieval import ImageOriginHit, RetrievalHit, interleave_image_context, retrieve_image_origins
from app.embeddings import EmbeddingIdentity


def test_interleave_preserves_fused_and_image_order_without_duplicate_records():
    s,p,i,j,s2=map(lambda _:uuid.uuid4(),range(5))
    fused=[RetrievalHit(s,p,None,"title","https://example.test","text",None,0.1),
           RetrievalHit(s,None,i,"title","https://example.test",None,"caption",0.1)]
    visual=[ImageOriginHit(s,i,"title","https://example.test","caption",1),
            ImageOriginHit(s2,j,"title","https://example.test","other",.8)]
    result=interleave_image_context(fused,visual)
    assert [(x.passage_id,x.image_id) for x in result]==[(p,None),(None,i),(None,j)]
    assert result[1].score==0.0  # not mixing cosine with reciprocal-rank scores
    assert interleave_image_context(fused,[])==fused


def test_image_origin_rejects_bad_vector_and_limit():
    identity=EmbeddingIdentity("dummy","rev",512,"v1")
    with pytest.raises(ValueError):
        retrieve_image_origins(None,owner_scope=None,identity=identity,query_image_vector=[0.]*512)
    with pytest.raises(ValueError):
        retrieve_image_origins(None,owner_scope=None,identity=identity,query_image_vector=[1.]+[0.]*511,limit=51)


def test_independent_nearest_image_cannot_be_displaced_by_fused_alternative():
    source,a,b=uuid.uuid4(),uuid.uuid4(),uuid.uuid4()
    fused=[RetrievalHit(source,None,a,"title","https://example.test",None,"alternate",.2)]
    independent=[ImageOriginHit(source,b,"title","https://example.test","nearest",.9)]
    assert [hit.image_id for hit in interleave_image_context(fused,independent)]==[b]
