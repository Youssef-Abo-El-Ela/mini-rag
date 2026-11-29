"""create vector extension

Revision ID: f046744bcf5c
Revises: 8fd657b58f8f
Create Date: 2026-11-29 15:28:47.898124

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'f046744bcf5c'
down_revision: Union[str, None] = '8fd657b58f8f'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

def downgrade() -> None:
    op.execute("DROP EXTENSION IF EXISTS vector")
