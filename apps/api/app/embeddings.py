"""Local CLIP provider and version-aware embedding cache helpers."""
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from PIL.Image import Image as PILImage

from sqlalchemy import select, func
from sqlalchemy.dialects.postgresql import insert

from .models import EmbeddingCache, EvidenceEmbedding, EvidenceImage, EvidencePassage, EvidenceSource, Investigation, Job
from .image_formats import SUPPORTED_IMAGE_FORMATS, SUPPORTED_IMAGE_MEDIA
from .model_privacy import require_model_privacy

from .pinned_models import CLIP_MODEL as MODEL, CLIP_REVISION as REVISION, verified_clip_snapshot
DIMENSION = 512
PREPROCESSING_VERSION = "clip-v1"
SEGMENTATION_VERSION = "clip-77-token-v1"
MAX_SOURCE_TEXT_CHARS = 200_000
MAX_PASSAGE_CHARS = 1000
MAX_PASSAGES = 300
MAX_SOURCE_SEGMENTS = 4096
MAX_SOURCE_IMAGES = 20
MAX_IMAGE_PIXELS = 40_000_000
TEXT_BATCH = 16
IMAGE_BATCH = 4


@dataclass(frozen=True)
class EmbeddingIdentity:
    model: str
    revision: str
    dimension: int
    preprocessing_version: str

    def cache_key(self, content_hash: str, modality: str) -> str:
        return hashlib.sha256(f"{content_hash}\0{modality}\0{self.model}\0{self.revision}\0{self.preprocessing_version}".encode()).hexdigest()


class EmbeddingProvider(Protocol):
    identity: EmbeddingIdentity
    text_token_limit: int
    def segment_text(self, text: str) -> list[str]: ...
    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...
    def embed_images(self, image_paths: list[str | PILImage]) -> list[list[float]]: ...


def validate_vector(vector, dimension: int) -> list[float]:
    values = [float(value) for value in vector]
    norm = math.hypot(*values)
    if len(values) != dimension or not all(math.isfinite(value) for value in values) or not math.isfinite(norm) or norm == 0:
        raise ValueError("embedding must have expected dimension, finite values, and nonzero norm")
    return [value / norm for value in values]


def segment_text(text: str, token_limit: int) -> list[str]:
    budget = token_limit - 2
    if budget < 1:
        raise ValueError("token limit must allow special tokens")
    words, output, current = text.split(), [], []
    for word in words:
        if len(current) == budget:
            output.append(" ".join(current)); current = []
        current.append(word)
    if current:
        output.append(" ".join(current))
    return output or [""]


def clip_dimension(model) -> int:
    # Some supported SentenceTransformers CLIP wrappers do not expose
    # get_sentence_embedding_dimension even though CLIP has a fixed
    # projection. Read the loaded model configuration instead of caching None.
    declared = model.get_sentence_embedding_dimension()
    module = model._first_module()
    projection = getattr(getattr(getattr(module, "model", None), "config", None),
                         "projection_dim", None)
    if declared is None:
        declared = projection
    if declared != DIMENSION or (projection is not None and projection != DIMENSION):
        raise ValueError("CLIP projection must match the pinned 512-dimensional contract")
    return DIMENSION


class ClipProvider:
    """Lazy CPU-first Sentence Transformers adapter; weights load only here."""
    def __init__(self, model: str = MODEL, revision: str = REVISION, cache_folder: str | None = None, batch_size: int = 16, device: str = "cpu", *, verified_local_cache: str | None = None):
        require_model_privacy()
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("Install the embeddings extra to enable local CLIP embeddings.") from exc
        if verified_local_cache is not None:
            if (model, revision, device) != (MODEL, REVISION, "cpu"):
                raise ValueError("verified local CLIP requires the pinned CPU model")
            snapshot = verified_clip_snapshot(verified_local_cache)
            self._model = SentenceTransformer(str(snapshot), device=device, local_files_only=True,
                                              trust_remote_code=False)
        else:
            self._model = SentenceTransformer(model, revision=revision, cache_folder=cache_folder, device=device)
        self._model.eval(); self.batch_size = batch_size
        self.identity = EmbeddingIdentity(model, revision, clip_dimension(self._model), PREPROCESSING_VERSION)
        self.tokenizer = self._model._first_module().processor.tokenizer
        self.text_token_limit = min(int(self.tokenizer.model_max_length), 77)

    def segment_text(self, text: str) -> list[str]:
        budget = self.text_token_limit - self.tokenizer.num_special_tokens_to_add(pair=False)
        if budget < 1 or not getattr(self.tokenizer, "is_fast", False):
            raise ValueError("CLIP segmentation requires a fast tokenizer and a valid token limit")
        encoded = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, truncation=False, verbose=False)
        offsets = encoded["offset_mapping"]
        if not offsets:
            return [text]
        segments = []
        start = 0
        for index in range(budget, len(offsets), budget):
            end = offsets[index][0]
            segments.append(text[start:end])
            start = end
        segments.append(text[start:])
        for segment in segments:
            if len(self.tokenizer(segment, add_special_tokens=True, truncation=False, verbose=False)["input_ids"]) > self.text_token_limit:
                raise ValueError("tokenizer produced an oversized segment")
        return segments

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        for text in texts:
            if len(self.tokenizer(text,add_special_tokens=True,truncation=False,verbose=False)["input_ids"])>self.text_token_limit:
                raise ValueError("oversized CLIP input; segment before embedding")
        return [validate_vector(row, self.identity.dimension) for row in self._model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=False)]

    def embed_images(self, image_paths) -> list[list[float]]:
        from PIL import Image
        images = []
        try:
            for image in image_paths:
                if isinstance(image, Image.Image):
                    if image.width * image.height > MAX_IMAGE_PIXELS:
                        raise ValueError("image exceeds pixel limit")
                    images.append(image.convert("RGB"))
                else:
                    with Image.open(Path(image), formats=SUPPORTED_IMAGE_FORMATS) as opened:
                        if opened.width * opened.height > MAX_IMAGE_PIXELS:
                            raise ValueError("image exceeds pixel limit")
                        images.append(opened.convert("RGB"))
            return [validate_vector(row, self.identity.dimension) for row in self._model.encode(images, batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=False)]
        finally:
            for image in images: image.close()


def cache_or_link(session, provider: EmbeddingProvider, content_hash: str, modality: str, vector, passage_id=None, image_id=None, segment_index=None):
    identity, key = provider.identity, provider.identity.cache_key(content_hash, modality)
    session.execute(insert(EmbeddingCache).values(cache_key=key, content_hash=content_hash, modality=modality, model=identity.model, revision=identity.revision, preprocessing_version=identity.preprocessing_version, dimension=identity.dimension, vector=validate_vector(vector, identity.dimension)).on_conflict_do_nothing(index_elements=["cache_key"]))
    row = session.execute(select(EmbeddingCache).where(EmbeddingCache.cache_key == key)).scalar_one()
    if (row.model, row.revision, row.dimension, row.preprocessing_version, row.modality, row.content_hash) != (identity.model, identity.revision, identity.dimension, identity.preprocessing_version, modality, content_hash):
        raise ValueError("cached embedding identity mismatch")
    if passage_id is not None or image_id is not None:
        session.execute(insert(EvidenceEmbedding).values(cache_id=row.id, passage_id=passage_id, image_id=image_id, segment_index=segment_index, segmentation_version=SEGMENTATION_VERSION if passage_id else None).on_conflict_do_nothing())
    return row


def _cached(session, provider, content_hash, modality):
    return session.execute(select(EmbeddingCache).where(EmbeddingCache.cache_key == provider.identity.cache_key(content_hash, modality))).scalar_one_or_none()


def _check_lease(session, lease, owner_scope=None):
    if lease is None:
        return
    from datetime import datetime, timezone
    if not isinstance(lease[1],str) or not lease[1]:
        raise ValueError("worker lease expired or owner changed")
    row = session.execute(select(Job, Investigation.owner_scope)
                          .join(Investigation, Investigation.id == Job.investigation_id)
                          .where(Job.investigation_id == lease[0]).with_for_update(of=Job)).one_or_none()
    if not row:
        raise ValueError("worker lease expired")
    job, owner = row
    if (job.state != "running" or job.lease_token != lease[1] or not job.lease_expires_at
            or job.lease_expires_at <= datetime.now(timezone.utc)
            or (owner_scope is not None and owner != owner_scope)):
        raise ValueError("worker lease expired or owner changed")


def _text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class _Work:
    digest: str
    modality: str
    record_id: object
    segment_index: int | None
    record_signature: tuple
    text: str | None = None


def _source_signature(source):
    return (source.id,source.source_identity,source.visibility,source.owner_scope,source.content_hash)


def _passage_signature(row):
    return (row.source_id,row.position,row.text,row.content_hash,row.chunking_version)


def _image_signature(row):
    return (row.source_id,row.storage_key,row.content_hash,row.mime_type,row.width,row.height,row.caption)


def _check_source(session, signature, items, lease, *, lock):
    _check_lease(session,lease,signature[3] if signature[2]=="private" else None)
    query=select(EvidenceSource).where(EvidenceSource.id==signature[0])
    row=session.scalar(query.with_for_update() if lock else query)
    if row is None or _source_signature(row)!=signature:
        raise ValueError("source changed during embedding")
    for model,modality,record_signature in ((EvidencePassage,"text",_passage_signature),
                                              (EvidenceImage,"image",_image_signature)):
        expected={item.record_id:item.record_signature for item in items if item.modality==modality}
        if not expected:
            continue
        query=select(model).where(model.id.in_(expected)).order_by(model.id)
        records=session.scalars(query.with_for_update() if lock else query).all()
        if {row.id:record_signature(row) for row in records}!=expected:
            raise ValueError("source record changed during embedding")


def _cache_rows(session, identity, items):
    expected={identity.cache_key(item.digest,item.modality):(item.digest,item.modality) for item in items}
    result={}
    for row in session.scalars(select(EmbeddingCache).where(EmbeddingCache.cache_key.in_(expected))).all():
        digest,modality=expected[row.cache_key]
        if (row.model,row.revision,row.dimension,row.preprocessing_version,row.modality,row.content_hash)!=(
            identity.model,identity.revision,identity.dimension,identity.preprocessing_version,modality,digest
        ):
            raise ValueError("cached embedding identity mismatch")
        validate_vector(row.vector,identity.dimension)
        result[row.cache_key]=row
    return result


def _image_snapshot(store, item):
    import io
    from PIL import Image
    _,key,digest,mime,width,height,_=item.record_signature
    try:
        raw=store.read(key)
        if not raw or hashlib.sha256(raw).hexdigest()!=digest:
            raise ValueError("stored image bytes do not match recorded hash")
        with Image.open(io.BytesIO(raw), formats=SUPPORTED_IMAGE_FORMATS) as opened:
            if (SUPPORTED_IMAGE_MEDIA.get(opened.format)!=mime or opened.size!=(width,height)
                    or width*height>MAX_IMAGE_PIXELS):
                raise ValueError("stored image metadata or pixel limit mismatch")
            opened.verify()
        with Image.open(io.BytesIO(raw), formats=SUPPORTED_IMAGE_FORMATS) as opened:
            opened.load()
            return opened.copy()
    except Exception as exc:
        raise ValueError("stored image failed integrity validation") from exc


def _groups(items, size, *, pixel_budget=None):
    """Group by bounded record batches; repeated hashes share one inference."""
    batch=[]; pixels=0
    for item in items:
        cost=item.record_signature[4]*item.record_signature[5] if pixel_budget else 0
        if batch and (len(batch)==size or (pixel_budget is not None and pixels+cost>pixel_budget)):
            yield batch
            batch=[];pixels=0
        batch.append(item);pixels+=cost
    if batch:
        yield batch


def _write_batch(session,provider,signature,items,vectors,lease):
    _check_source(session,signature,items,lease,lock=True)
    identity=provider.identity
    rows=_cache_rows(session,identity,items)
    by_key={identity.cache_key(item.digest,item.modality):item for item in items}
    values=[]
    for key in sorted(by_key):
        if key in rows:
            continue
        item=by_key[key]
        values.append(dict(cache_key=key,content_hash=item.digest,modality=item.modality,
                           model=identity.model,revision=identity.revision,
                           preprocessing_version=identity.preprocessing_version,
                           dimension=identity.dimension,vector=vectors[key]))
    if values:
        session.execute(insert(EmbeddingCache).values(values).on_conflict_do_nothing(index_elements=["cache_key"]))
    rows=_cache_rows(session,identity,items)
    if set(rows)!=set(by_key):
        raise ValueError("embedding cache write incomplete")
    links=[]
    for item in items:
        key=identity.cache_key(item.digest,item.modality)
        links.append(dict(cache_id=rows[key].id,
                          passage_id=item.record_id if item.modality=="text" else None,
                          image_id=item.record_id if item.modality=="image" else None,
                          segment_index=item.segment_index,
                          segmentation_version=SEGMENTATION_VERSION if item.modality=="text" else None))
    session.execute(insert(EvidenceEmbedding).values(links).on_conflict_do_nothing())
    _check_lease(session,lease,signature[3] if signature[2]=="private" else None)


def embed_source(factory, provider: EmbeddingProvider, store, source_identity: str, visibility: str, owner_scope: str | None, lease=None):
    """Bounded batch inference with verified inputs, resumable batch commits.

    Avoid holding DB locks during model work. Recheck scope, records and lease
    before and after inference. Warm image links still validate actual bytes.
    """
    if visibility not in {"public","private"} or (visibility=="private" and not owner_scope):
        raise ValueError("source is not visible in the requested scope")
    identity=provider.identity
    if identity.dimension!=DIMENSION:
        raise ValueError("unsupported embedding dimension")
    with factory() as session:
        _check_lease(session,lease,owner_scope if visibility=="private" else None)
        source=session.scalar(select(EvidenceSource).where(EvidenceSource.source_identity==source_identity,
                    EvidenceSource.visibility==visibility,EvidenceSource.owner_scope==owner_scope))
        if source is None:
            raise ValueError("source is not visible in the requested scope")
        signature=_source_signature(source)
        count,total,largest=session.execute(select(func.count(),func.coalesce(func.sum(func.length(EvidencePassage.text)),0),
            func.coalesce(func.max(func.length(EvidencePassage.text)),0)).where(EvidencePassage.source_id==source.id)).one()
        if count>MAX_PASSAGES or total>MAX_SOURCE_TEXT_CHARS or largest>MAX_PASSAGE_CHARS:
            raise ValueError("source exceeds embedding text budget")
        passages=list(session.scalars(select(EvidencePassage).where(EvidencePassage.source_id==source.id)
                                      .order_by(EvidencePassage.position).limit(MAX_PASSAGES+1)))
        images=list(session.scalars(select(EvidenceImage).where(EvidenceImage.source_id==source.id)
                                    .order_by(EvidenceImage.id).limit(MAX_SOURCE_IMAGES+1)))
    if (len(passages)>MAX_PASSAGES or len(images)>MAX_SOURCE_IMAGES
            or sum(len(p.text) for p in passages)>MAX_SOURCE_TEXT_CHARS):
        raise ValueError("source exceeds embedding record budget")
    texts=[]; pictures=[]
    for passage in passages:
        if len(passage.text)>MAX_PASSAGE_CHARS or _text_hash(passage.text)!=passage.content_hash:
            raise ValueError("stored passage text does not match recorded hash")
        segments=provider.segment_text(passage.text)
        if not isinstance(segments,list) or not segments or any(not isinstance(text,str) or len(text)>MAX_PASSAGE_CHARS for text in segments):
            raise ValueError("invalid segmented source text")
        if len(texts)+len(segments)>MAX_SOURCE_SEGMENTS:
            raise ValueError("source exceeds embedding segment budget")
        texts.extend(_Work(_text_hash(text),"text",passage.id,index,_passage_signature(passage),text)
                     for index,text in enumerate(segments))
    for image in images:
        if (not 1<=image.width*image.height<=MAX_IMAGE_PIXELS or image.width<=0 or image.height<=0
                or image.mime_type not in {"image/png","image/jpeg","image/webp"}):
            raise ValueError("invalid stored image dimensions or media type")
        pictures.append(_Work(image.content_hash,"image",image.id,None,_image_signature(image)))
    created=reused=0
    for batch in (*_groups(texts,TEXT_BATCH), *_groups(pictures,IMAGE_BATCH,pixel_budget=MAX_IMAGE_PIXELS)):
        if provider.identity!=identity:
            raise ValueError("embedding provider changed identity")
        with factory() as session:
            _check_source(session,signature,batch,lease,lock=False)
            cache=_cache_rows(session,identity,batch)
            vectors={key:validate_vector(row.vector,identity.dimension) for key,row in cache.items()}
        pending={}
        decoded=[]
        try:
            for item in batch:
                key=identity.cache_key(item.digest,item.modality)
                if item.modality=="image":
                    image=_image_snapshot(store,item)
                    decoded.append(image)
                    data=image
                else:
                    data=item.text
                if key not in vectors and key not in pending:
                    pending[key]=data
            if pending:
                with factory() as session:
                    _check_source(session,signature,batch,lease,lock=False)
                inputs=list(pending.values())
                outputs=(provider.embed_texts(inputs) if batch[0].modality=="text"
                         else provider.embed_images(inputs))
                if len(outputs)!=len(inputs):
                    raise ValueError("embedding provider returned an incomplete batch")
                vectors.update({key:validate_vector(vector,identity.dimension)
                                for key,vector in zip(pending,outputs,strict=True)})
            if provider.identity!=identity:
                raise ValueError("embedding provider changed identity")
            with factory.begin() as session:
                _write_batch(session,provider,signature,batch,vectors,lease)
            created+=len(pending)
            reused+=len(batch)-len(pending)
        finally:
            for image in decoded:
                image.close()
    return {"created":created,"reused":reused,"failed":0,"model":identity.__dict__}
