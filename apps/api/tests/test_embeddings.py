import math

import pytest

from app.embeddings import ClipProvider, EmbeddingIdentity, segment_text, validate_vector


def test_vector_validation_normalizes_and_rejects_invalid_values():
    assert validate_vector([3, 4], 2) == [0.6, 0.8]
    for vector in ([1], [0, 0], [float("nan"), 1], [float("inf"), 1]):
        with pytest.raises(ValueError):
            validate_vector(vector, 2)


def test_segments_preserve_all_words_without_truncation():
    text = " ".join(f"word{i}" for i in range(10))
    segments = segment_text(text, 5)
    assert segments == ["word0 word1 word2", "word3 word4 word5", "word6 word7 word8", "word9"]
    assert " ".join(segments) == text


def test_cache_identity_varies_by_compatible_model_space():
    first = EmbeddingIdentity("model-a", "r1", 512, "v1")
    assert first.cache_key("a" * 64, "text") != EmbeddingIdentity("model-a", "r2", 512, "v1").cache_key("a" * 64, "text")
    assert first.cache_key("a" * 64, "text") != first.cache_key("a" * 64, "image")


def test_clip_segments_use_token_offsets_and_preserve_text():
    class CharacterTokenizer:
        is_fast = True
        def num_special_tokens_to_add(self, pair=False): return 2
        def __call__(self, text, add_special_tokens, **kwargs):
            if kwargs.get("return_offsets_mapping"):
                return {"offset_mapping": [(i, i + 1) for i in range(len(text))]}
            return {"input_ids": list(range(len(text) + (2 if add_special_tokens else 0)))}
    provider = ClipProvider.__new__(ClipProvider)
    provider.tokenizer = CharacterTokenizer()
    provider.text_token_limit = 5
    assert provider.segment_text("ab cd!xyz") == ["ab ", "cd!", "xyz"]


def test_clip_dimension_fallback_validates_loaded_projection():
    from types import SimpleNamespace
    from app.embeddings import clip_dimension
    class Model:
        def __init__(self, declared, projection):
            self.declared=declared
            self.projection=projection
        def get_sentence_embedding_dimension(self):
            return self.declared
        def _first_module(self):
            return SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace(projection_dim=self.projection)))
    assert clip_dimension(Model(None,512))==512
    assert clip_dimension(Model(512,512))==512
    for declared,projection in ((None,None),(None,768),(512,768),(768,512)):
        with pytest.raises(ValueError,match="512-dimensional"):
            clip_dimension(Model(declared,projection))


def test_clip_rejects_oversized_direct_embedding_without_truncation():
    class Tokenizer:
        def __call__(self,text,**kwargs):
            assert kwargs["truncation"] is False
            return {"input_ids":list(range(len(text)+2))}
    class Model:
        def encode(self,*args,**kwargs):
            pytest.fail("oversized text reached model")
    provider=ClipProvider.__new__(ClipProvider)
    provider.tokenizer=Tokenizer();provider.text_token_limit=5;provider._model=Model()
    with pytest.raises(ValueError,match="oversized CLIP"):
        provider.embed_texts(["four"])


def test_finite_huge_vector_does_not_normalize_to_zeros():
    result=validate_vector([1e200,1e200],2)
    assert all(math.isclose(v,2**-.5) for v in result)
