"""versioned CLIP embedding cache and evidence associations"""
from alembic import op
import sqlalchemy as sa

revision = "0005_embeddings"
down_revision = "0004_evidence_records"


def upgrade():
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.create_table("embedding_cache", sa.Column("id", sa.Uuid, primary_key=True), sa.Column("cache_key", sa.String(64), nullable=False), sa.Column("content_hash", sa.String(64), nullable=False), sa.Column("modality", sa.String(16), nullable=False), sa.Column("model", sa.String(255), nullable=False), sa.Column("revision", sa.String(64), nullable=False), sa.Column("preprocessing_version", sa.String(64), nullable=False), sa.Column("dimension", sa.Integer, nullable=False), sa.Column("vector", sa.TEXT, nullable=False), sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False), sa.UniqueConstraint("cache_key", name="uq_embedding_cache_key"))
    op.execute("ALTER TABLE embedding_cache ALTER COLUMN vector TYPE vector(512) USING vector::vector")
    op.create_index("ix_embedding_cache_content_hash", "embedding_cache", ["content_hash"])
    op.create_table("evidence_embeddings", sa.Column("id", sa.Uuid, primary_key=True), sa.Column("cache_id", sa.Uuid, sa.ForeignKey("embedding_cache.id", ondelete="RESTRICT"), nullable=False), sa.Column("passage_id", sa.Uuid, sa.ForeignKey("evidence_passages.id", ondelete="CASCADE")), sa.Column("image_id", sa.Uuid, sa.ForeignKey("evidence_images.id", ondelete="CASCADE")), sa.Column("segment_index", sa.Integer), sa.Column("segmentation_version", sa.String(64)), sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False), sa.UniqueConstraint("passage_id", "segment_index", "cache_id", name="uq_embedding_passage_segment_cache"), sa.UniqueConstraint("image_id", "cache_id", name="uq_embedding_image_cache"))


def downgrade():
    op.drop_table("evidence_embeddings")
    op.drop_index("ix_embedding_cache_content_hash", table_name="embedding_cache")
    op.drop_table("embedding_cache")
