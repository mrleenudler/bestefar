"""dropp metadata_json fra failed_analyses

Kolonnen har ligget paa tabellen siden det initielle skjemaet (d21e5f8ac782) som
`sa.JSON(), nullable=False` med Python-default `{}`. Den har ALDRI hatt en
skriver eller en leser: `grep metadata_json` gir to treff i hele kodebasen, og
begge er definisjonen (modellen og den initielle migrasjonen). Ingen vet hva den
var tiltenkt.

Oppdaget 2026-12-31 fordi den var det aapenbare stedet aa legge `gate_summary`
uten en migrasjon (B-57). Den ble ikke brukt til det: en navnloes JSON-sekk gjoer
maalingen uspoerbar og gir feltet en levetid ingen kan se. Da staar valget mellom
aa gi kolonnen et dokumentert formaal eller aa fjerne den, og eier valgte aa
fjerne den. En tom sekk paa en tabell er en invitasjon til aa legge neste maaling
der i stedet for i en kolonne med navn.

LESER FOER DEN SKRIVER (rot-CLAUDE.md §7.3). Hver rad skal ha noeyaktig `{}`,
siden det er Python-defaulten og ingenting annet har skrevet til kolonnen.
Finnes det noe annet, er det kommet dit utenom appen - og da skal ikke en
opprydding slette det i stillhet. Migrasjonen stopper i stedet, `release_command`
feiler, og den gamle versjonen blir staaende. Sjekken er ventet aa vaere en
no-op; den er der for tilfellet der den ikke er det.

VINDUET UNDER DEPLOY, samme form som a3f7c1e59b24. `release_command` kjoerer
denne FOER den nye versjonen slippes til, saa i noen sekunder kjoerer gammel kode
mot et skjema uten kolonnen. Gammel kode har `metadata_json` i modellen, saa
INSERT-en i `POST /v1/failed-analyses` lister den og feiler med 500 i vinduet.
Klienten behandler 500 som `retryable` og sender donasjonen paa nytt, saa
ingenting gaar tapt. Ingen annen kodesti roerer kolonnen - det er nettopp poenget
med at den er doed.

DOWNGRADE gir deg kolonnen tilbake, men ikke innhold, fordi det ikke fantes noe.
Den maa legges til i tre trinn: NOT NULL uten server-default feiler paa en tabell
som alt har rader.

Haandskrevet, ikke autogenerert: autogenerate mot SQLite melder hele
`research`-skjemaet som en diff, siden skjemaet ikke finnes der.

Revision ID: e8c42d1b05f7
Revises: d7b3e9a15c42
"""
import sqlalchemy as sa
from alembic import op

revision = "e8c42d1b05f7"
down_revision = "d7b3e9a15c42"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # CAST til TEXT virker paa baade json (Postgres) og TEXT-lagret JSON
    # (SQLite), saa sjekken trenger ingen dialekt-gren.
    rader = op.get_bind().execute(sa.text(
        "SELECT DISTINCT CAST(metadata_json AS TEXT) FROM failed_analyses"
    )).scalars().all()
    uventet = [r for r in rader if r is not None and r.strip() not in ("{}", "null")]
    if uventet:
        raise RuntimeError(
            "metadata_json har innhold og droppes IKKE. Funnet: "
            f"{uventet[:5]!r}. Kolonnen skulle vaere tom - noe har skrevet til "
            "den utenom appen. Se migrasjonens docstring foer du gaar videre.")

    op.drop_column("failed_analyses", "metadata_json")


def downgrade() -> None:
    op.add_column("failed_analyses",
                  sa.Column("metadata_json", sa.JSON(), nullable=True))
    op.execute("UPDATE failed_analyses SET metadata_json = '{}'")
    with op.batch_alter_table("failed_analyses") as batch:
        batch.alter_column("metadata_json", existing_type=sa.JSON(),
                           nullable=False)
