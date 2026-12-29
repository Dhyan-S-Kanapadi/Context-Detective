"""Bind text-search disclosure authorization to an exact claim and provider."""
from alembic import op
import sqlalchemy as sa

revision = "0007_text_search_consent"
down_revision = "0006_image_search_consent"


def upgrade():
    op.create_table(
        "text_search_authorizations",
        sa.Column("investigation_id", sa.Uuid(), sa.ForeignKey("investigations.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("provider", sa.String(32), nullable=False),
        sa.Column("claim_sha256", sa.String(64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )


def downgrade():
    op.drop_table("text_search_authorizations")
