"""port-sammendrag paa feilanalyse-donasjonen

En avvist scan sier i dag bare AT den ble avvist (`status_code`) - ikke hvilken
port som stoppet den, eller hvor lenge den proevde. `blocked` har de ti
del-portene som hver for seg kan stoppe en frame; klientens sammensatte dommer
(`quality`, `capture` og de to visningene fra v0.38) telles ikke, siden de er
avledet av de ti og ville vaert dobbelttelling. Det er nettopp det AAP-K1 mangler for aa kunne kalibrere
tersklene paa ekte materiale: en terskel som avviser riktig i 9 av 10 tilfeller
og en som avviser alt, ser like ut herfra.

`gate_summary` er sammendraget for hele scan-oekten, ikke per frame: antall
frames hver port stoppet, pluss `frames` og `duration_ms` som naevnere. Uten
naevnerne er tallene uleselige - «glare stoppet 40 frames» betyr ulike ting ved
42 og ved 400 frames.

JSONB OG IKKE JSON. De tre eldre JSON-kolonnene paa tabellen
(`detected_scores`, `ocr_scores`, `metadata_json`) er sa.JSON fra
d21e5f8ac782, og de leses alltid i sin helhet. Denne skal spoerres paa per port
(`gate_summary->'blocked'->>'glare'`), og da er JSONB forskjellen paa en indeks
og en full gjennomlesning. Varianten gir JSON paa SQLite, som ikke har JSONB;
konstruksjonen skrives ut noeyaktig slik modellen skriver den, saa
test_migrations.py ikke finner drift (samme grunn som i c4a91e7b2f38).

NULLABLE, OG NULL BETYR «KLIENTEN SENDTE DET IKKE». Ingen backfill: det finnes
ingen riktig verdi aa fylle inn for de radene som alt ligger der, og et tomt
objekt ville sett ut som en maaling der ingen maaling er gjort. Samme valg som
`capture_trigger`.

Revision ID: d7b3e9a15c42
Revises: c4a91e7b2f38
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "d7b3e9a15c42"
down_revision = "c4a91e7b2f38"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "failed_analyses",
        sa.Column("gate_summary",
                  sa.JSON().with_variant(postgresql.JSONB(), "postgresql"),
                  nullable=True))


def downgrade() -> None:
    op.drop_column("failed_analyses", "gate_summary")
