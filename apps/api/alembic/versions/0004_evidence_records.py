"""complete evidence source metadata and child records"""
from alembic import op
import sqlalchemy as sa

revision = "0004_evidence_records"
down_revision = "0003_evidence_foundation"

def upgrade():
    op.drop_constraint("evidence_sources_content_hash_key", "evidence_sources", type_="unique")
    op.add_column("evidence_sources", sa.Column("source_identity", sa.String(64), nullable=True))
    op.add_column("evidence_sources", sa.Column("publication_at", sa.DateTime(timezone=True)))
    op.add_column("evidence_sources", sa.Column("event_at", sa.DateTime(timezone=True)))
    op.add_column("evidence_sources", sa.Column("license_metadata", sa.JSON))
    op.add_column("evidence_sources", sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False))
    op.create_unique_constraint("uq_evidence_source_scope_identity", "evidence_sources", ["owner_scope", "visibility", "source_identity"])
    op.create_table("evidence_passages", sa.Column("id", sa.Uuid, primary_key=True), sa.Column("source_id", sa.Uuid, sa.ForeignKey("evidence_sources.id", ondelete="CASCADE"), nullable=False), sa.Column("position", sa.Integer, nullable=False), sa.Column("text", sa.Text, nullable=False), sa.Column("content_hash", sa.String(64), nullable=False), sa.Column("chunking_version", sa.String(64), nullable=False), sa.UniqueConstraint("source_id", "position", name="uq_passage_source_position"))
    op.create_table("evidence_images", sa.Column("id", sa.Uuid, primary_key=True), sa.Column("source_id", sa.Uuid, sa.ForeignKey("evidence_sources.id", ondelete="CASCADE"), nullable=False), sa.Column("storage_key", sa.String(255), nullable=False), sa.Column("content_hash", sa.String(64), nullable=False), sa.Column("mime_type", sa.String(64), nullable=False), sa.Column("width", sa.Integer, nullable=False), sa.Column("height", sa.Integer, nullable=False), sa.Column("caption", sa.Text), sa.UniqueConstraint("source_id", "storage_key", name="uq_image_source_storage"))

def downgrade():
    op.drop_table("evidence_images"); op.drop_table("evidence_passages"); op.drop_constraint("uq_evidence_source_scope_identity", "evidence_sources", type_="unique")
    for col in ("updated_at", "license_metadata", "event_at", "publication_at", "source_identity"): op.drop_column("evidence_sources", col)
    op.create_unique_constraint("evidence_sources_content_hash_key", "evidence_sources", ["content_hash"])
