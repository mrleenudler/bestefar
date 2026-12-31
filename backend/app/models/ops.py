"""
Drift: feilanalyse-innsending (§6) og melding til utvikler (§10).
"""
from datetime import datetime

from sqlalchemy import JSON, Enum, Float, Integer, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from .base import Base, CaptureTrigger, FailedTag, utcnow


class FailedAnalysis(Base):
    """
    §6: opt-in innsending av bilder der analysen feilet eller OCR var uenig.

    Bildet ligger i Cloudflare R2 og er bare REFERERT herfra (`object_key`);
    §6/§0.1 er tydelige paa at bilder aldri lagres i databasen.

    Kolonnen `image_legacy` holdt bildene mens opplastingen ikke fantes. Den ble
    fjernet 2026-08-15 (migrasjon a3f7c1e59b24) etter at de fem radene som laa
    igjen var flyttet til R2. Er ikke R2 konfigurert, tar endepunktet ikke imot
    donasjoner i det hele tatt - det finnes ikke lenger et annet sted aa gjoere
    av dem.

    RADEN KAN IKKE KOBLES TIL EN PERSON, og det er en invariant (B-52). Begge
    veiene dit er fjernet i b8d24a0f5c17:

      `series_id` var den samme ID-en som serien lagres under i `/v1/stats`, og
      dermed den ene faktiske koblingen. Seks av ni rader hadde den da den ble
      fjernet 2026-08-21.

      `user_id` var en fremmednoekkel til `users` som ALDRI ble satt (null av
      ni). Den var ingen kobling, men en ferdig oppkoblet mulighet for aa lage
      én, paa en tabell hvis hele poeng er det motsatte. Skal donasjoner kunne
      knyttes til en konto igjen, krever det en ny migrasjon - og det er den
      terskelen som er poenget.
    """
    __tablename__ = "failed_analyses"

    id: Mapped[int] = mapped_column(primary_key=True)
    submitted_at: Mapped[datetime] = mapped_column(default=utcnow, index=True)

    tag: Mapped[FailedTag] = mapped_column(Enum(FailedTag, native_enum=False, length=16),
                                           default=FailedTag.rejected, index=True)
    # NULL betyr «klienten sa det ikke», ikke «auto». Forskjellen er ekte: fra
    # v0.29 finnes timeout-capture i klienten, men feltet ble ikke sendt foer
    # det var avtalt (issue #11) - en default paa `auto` ville stemplet de
    # donasjonene som gatede, og det er nettopp maalingen AAP-K1 skal hvile paa.
    capture_trigger: Mapped[CaptureTrigger | None] = mapped_column(
        Enum(CaptureTrigger, native_enum=False, length=16), nullable=True)
    status_code: Mapped[int] = mapped_column(Integer)      # BF_REJECTED_* / lav konfidens
    confidence: Mapped[float] = mapped_column(Float)
    core_version: Mapped[str] = mapped_column(String(32))

    object_key: Mapped[str | None] = mapped_column(String(255), nullable=True)  # R2-noekkel

    detected_scores: Mapped[list] = mapped_column(JSON, default=list)
    ocr_scores: Mapped[list] = mapped_column(JSON, default=list)
    metadata_json: Mapped[dict] = mapped_column(JSON, default=dict)

    # Port-sammendrag fra auto-capture: hvor mange frames hver port stoppet,
    # pluss frames og varighet som naevnere. JSONB og ikke JSON - formen er
    # avtalt og validert ved mottak, saa vi vil kunne spoerre paa enkeltporter
    # (`gate_summary->'blocked'->>'glare'`) uten aa lese hele kolonnen. Paa
    # SQLite finnes ikke JSONB; varianten gir JSON der.
    #
    # NULL betyr «klienten sendte det ikke», akkurat som `capture_trigger`.
    # Det samme gjelder EN ENKELT port som mangler inne i `blocked`: den lagres
    # ikke som 0. Forskjellen er ekte - «porten stoppet null frames» og «denne
    # klienten teller ikke den porten» er to ulike maalinger, og AAP-K1 skal
    # hvile paa dem.
    gate_summary: Mapped[dict | None] = mapped_column(
        JSON().with_variant(JSONB(), "postgresql"), nullable=True)


class Feedback(Base):
    """
    §10: melding fra bruker til utvikler. Lagres ALLTID; e-postvideresending er
    et sidespor som kan feile uten at meldingen gaar tapt.
    """
    __tablename__ = "feedback"

    id: Mapped[int] = mapped_column(primary_key=True)
    received_at: Mapped[datetime] = mapped_column(default=utcnow, index=True)
    subject: Mapped[str] = mapped_column(String(200))
    body: Mapped[str] = mapped_column(Text)
    app_version: Mapped[str] = mapped_column(String(32), default="")
    device_model: Mapped[str] = mapped_column(String(64), default="")
    user_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    forwarded_at: Mapped[datetime | None] = mapped_column(nullable=True)
    forward_error: Mapped[str | None] = mapped_column(String(300), nullable=True)
