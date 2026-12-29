"""Persist explicit public-image discovery authorization per investigation."""
from alembic import op
import sqlalchemy as sa

revision = "0006_image_search_consent"
down_revision = "0005_embeddings"


def upgrade():
    op.create_table(
        "image_search_authorizations",
        sa.Column("investigation_id", sa.Uuid(), sa.ForeignKey("investigations.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("public_image_url", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )


def downgrade():
    op.drop_table("image_search_authorizations")
