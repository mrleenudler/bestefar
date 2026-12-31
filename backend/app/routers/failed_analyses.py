"""
Feilede analyser / OCR-donasjon (backend_spec §6), opt-in.

Klienten koer innsendinger i `filesDir/dev_uploads/{seriesId}_{tag}.jpg|json`
naar brukeren har godtatt bildedeling, og sender dem opportunistisk.

Bildet lagres i Cloudflare R2 og er bare REFERERT herfra (`object_key`); §6/§0.1
er tydelige paa at bilder aldri lagres i databasen. Se services/objstore.py.

UTEN BRUKBAR R2 TAR VI IKKE IMOT NOE - 503, ikke 201. «Brukbar» er mer enn
«satt»: et endepunkt med sti i seg eller en Access Key ID paa ni tegn stopper
her paa samme maate som en tom secret (B-51). Kolonnen som holdt
bildene i basen er fjernet (migrasjon a3f7c1e59b24), saa det finnes ikke lenger
et annet sted aa gjoere av dem, og aa svare 201 paa noe vi kastet ville vaert
stille datatap. Samme form som JWT_SECRET: uten det vi trenger, utsteder vi
ingenting. 503 er `retryable` hos klienten, saa koen i `dev_uploads/` beholdes.

Endepunktet krever ikke innlogging: donasjonen skal fungere ogsaa for brukere
uten konto (§6 er koblet til bildedelings-samtykket, ikke til kontoen). Det er
ogsaa grunnen til at innholdet sjekkes: dette er en aapen skrivevei inn i betalt
objektlagring, saa vi tar imot bilder og ikke hva som helst.

`capture_trigger` staar VED SIDEN AV `tag`, ikke inni den (B-53): `tag` sier hva
donasjonen viser, `capture_trigger` hvordan bildet ble tatt, og en
timeout-capture kan ende som hvilken som helst tag. Feltet er valgfritt, og
NULL betyr "klienten sa det ikke" - ikke "auto".

`gate_summary` er port-sammendraget fra auto-capture: hvor mange frames hver
port stoppet, med `frames` og `duration_ms` som naevnere (B-57). Valgfritt,
maks 2 KB, og ukjente noekler avvises med 422. Det siste har en konsekvens som
maa staa her og ikke bare i kontrakten: 422 er ikke `retryable`, saa EN NY PORT
MAA FINNES PAA SERVEREN FOER KLIENTEN BEGYNNER AA SENDE DEN. Rulles det ut
motsatt vei, kastes nettopp de donasjonene den nye porten handler om.

DONASJONEN ER FRIKOBLET FRA KONTOEN (B-52). `series_id` tas ikke lenger imot og
finnes ikke i skjemaet: den var samme ID som serien lagres under i `/v1/stats`,
altsaa den ene veien fra et bilde til en person. En feilet analyse er per
definisjon ikke et resultat, saa feltet hadde ingen funksjon her - og uten det
er bildene ikke lenger personopplysninger. Sender en eldre klient feltet
likevel, ignoreres det: FastAPI ser bort fra skjemafelt ruten ikke erklaerer, og
et 4xx ville vaert ikke-`retryable` og dermed stille tap av donasjonen.
"""
import json
import logging

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy.orm import Session as OrmSession

from ..config import settings
from ..db import db
from ..models import CaptureTrigger, FailedAnalysis, FailedTag
from ..services import objstore

log = logging.getLogger(__name__)

router = APIRouter(prefix="/v1", tags=["feilanalyse"])


class DonasjonMottatt(BaseModel):
    """
    Svarmodell (se routers/auth.py). MERK at multipart-INNGANGEN ikke kan
    beskrives fullt ut i OpenAPI: feltnavnene her er ikke de samme som noeklene
    i klientens sidecar-JSON (`detected` -> `detected_scores`), og den
    kartleggingen finnes bare i backend/KONTRAKT.md §3.
    """
    id: int


def _scores(raw: str) -> list:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(422, f"Ugyldig JSON i poengfeltet: {exc}") from exc
    if not isinstance(parsed, list):
        raise HTTPException(422, "Poengfeltet må være en JSON-liste")
    return parsed


# 2 KB. Sammendraget er tolv tall; den gyldige formen er under 300 byte, saa
# grensen er romslig med vilje og rammer bare noe som ikke er et sammendrag.
# Den sjekkes paa RAATEKSTEN foer json.loads, ikke paa det tolkede objektet:
# ellers har vi allerede brukt minne paa aa tolke det vi skulle avvise.
GATE_SUMMARY_MAX_BYTES = 2048


class _Blokkeringer(BaseModel):
    """
    Antall frames hver port stoppet. Navnene er portene i klientens
    auto-capture, i samme rekkefoelge som probe-arrayen.

    ALLE ER VALGFRIE, og det er et bevisst valg. En port som mangler lagres
    ikke som 0: «porten stoppet null frames» og «denne klienten teller ikke den
    porten» er to ulike maalinger, og en default paa 0 ville gjort den andre om
    til den foerste uten at noen kunne se det. Samme begrunnelse som NULL paa
    `capture_trigger` (B-53).
    """
    model_config = ConfigDict(extra="forbid")

    sharpness: int | None = Field(None, ge=0)
    clip_lo: int | None = Field(None, ge=0)
    clip_hi: int | None = Field(None, ge=0)
    coverage: int | None = Field(None, ge=0)
    screen_width: int | None = Field(None, ge=0)
    bull_width: int | None = Field(None, ge=0)
    glare: int | None = Field(None, ge=0)
    ring_evidence: int | None = Field(None, ge=0)
    edge_cut: int | None = Field(None, ge=0)
    stable: int | None = Field(None, ge=0)


class _PortSammendrag(BaseModel):
    """
    `frames` og `duration_ms` er PAAKREVD naar feltet foerst sendes: de er
    naevnerne. «Glare stoppet 40 frames» betyr ingenting uten aa vite om det var
    av 42 eller av 400, og et sammendrag uten dem ville ligget i basen og sett
    ut som en maaling.
    """
    model_config = ConfigDict(extra="forbid")

    frames: int = Field(ge=0)
    duration_ms: int = Field(ge=0)
    blocked: _Blokkeringer | None = None


def _feilsti(exc: ValidationError) -> str:
    """
    Kompakt feiltekst: hvilket felt og hva som er galt, aldri verdien.

    Teksten gaar til klienten, og en ukjent noekkel skal kunne leses rett ut av
    svaret - ellers maa utvikleren gjette hvilket av tolv navn som var feilstavet.
    """
    biter = [f"{'.'.join(str(p) for p in e['loc']) or '(rot)'}: {e['msg']}"
             for e in exc.errors()]
    return "; ".join(biter)


def _gate_summary(raw: str) -> dict | None:
    """
    Valgfritt port-sammendrag fra auto-capture. Returnerer None naar feltet
    ikke ble sendt - ikke et tomt objekt. Se kolonnekommentaren i models/ops.py.

    AVVISNINGER ER 422 OG DERMED IKKE `retryable`: en donasjon med et ugyldig
    sammendrag er tapt, ikke utsatt. Det er med vilje - formen er avtalt, og en
    klient som sender noe annet vil sende det igjen - men det betyr at NYE
    PORTNAVN MAA RULLES UT PAA SERVEREN FOERST. Motsatt rekkefoelge kaster
    nettopp de donasjonene den nye porten handler om. Samme felle som
    `capture_trigger`-enumet, og den er beskrevet i KONTRAKT.md §3.
    """
    if not raw:
        return None
    if len(raw.encode("utf-8")) > GATE_SUMMARY_MAX_BYTES:
        raise HTTPException(
            422, f"gate_summary er stoerre enn {GATE_SUMMARY_MAX_BYTES} byte")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(422, f"Ugyldig JSON i gate_summary: {exc}") from exc
    if not isinstance(parsed, dict):
        raise HTTPException(422, "gate_summary må være et JSON-objekt")
    try:
        sammendrag = _PortSammendrag.model_validate(parsed)
    except ValidationError as exc:
        raise HTTPException(422, f"Ugyldig gate_summary: {_feilsti(exc)}") from exc
    # exclude_none: en port klienten ikke nevnte skal ikke ligge i basen som
    # null heller. Det som lagres, er det som faktisk ble sendt.
    return sammendrag.model_dump(exclude_none=True)


@router.post("/failed-analyses", status_code=201,
             response_model=DonasjonMottatt)
async def submit_failed(status_code: int = Form(...),
                        confidence: float = Form(...),
                        core_version: str = Form(...),
                        tag: FailedTag = Form(FailedTag.rejected),
                        capture_trigger: CaptureTrigger | None = Form(None),
                        detected_scores: str = Form(""),
                        ocr_scores: str = Form(""),
                        gate_summary: str = Form(""),
                        image: UploadFile = File(...),
                        s: OrmSession = Depends(db)) -> dict:
    cfg = settings()
    if not objstore.kan_brukes(cfg):
        # Foer noe leses: uten lagring har donasjonen ingen steder aa gaa, og et
        # 201 ville vaert en kvittering paa noe vi kastet. Se modul-docstringen.
        #
        # Logglinjen er det eneste stedet forskjellen paa «av» og «i stykker»
        # naar et menneske. Klienten faar samme 503 uansett - den kan ikke
        # gjoere noe med hvordan serveren er satt opp, og skal ikke faa vite det.
        log.warning("Donasjon avvist - bildelagringen er %s",
                    objstore.tilstand(cfg))
        raise HTTPException(503, "Bildelagringen er ikke konfigurert")
    data = await image.read()
    if len(data) > cfg.max_upload_bytes:
        raise HTTPException(413, f"Bildet er stoerre enn {cfg.max_upload_bytes} byte")
    type_og_endelse = objstore.bildetype(data)
    if type_og_endelse is None:
        raise HTTPException(415, "Filen er ikke et JPEG-, PNG- eller WebP-bilde")
    content_type, endelse = type_og_endelse

    fa = FailedAnalysis(status_code=status_code, confidence=confidence,
                        core_version=core_version, tag=tag,
                        capture_trigger=capture_trigger,
                        detected_scores=_scores(detected_scores),
                        ocr_scores=_scores(ocr_scores),
                        gate_summary=_gate_summary(gate_summary))

    # Raden foerst, for id-en noekkelen navngis med - men bare i basens
    # transaksjon. Feiler opplastingen, rulles den tilbake, og det ligger ingen
    # rad igjen som peker paa et objekt som aldri ble skrevet.
    s.add(fa)
    s.flush()
    noekkel = objstore.objektnoekkel(fa.id, tag.value, endelse)
    try:
        objstore.legg(cfg, noekkel, data, content_type)
    except objstore.LagringFeilet:
        s.rollback()
        # 503 og ikke 4xx: dette kan gaa bra senere, og klienten proever igjen
        # paa alt fra 500 og opp (android/KONTRAKT.md). En 400 her ville gjort
        # en midlertidig R2-feil til stille tap av donasjonen.
        log.exception("Fikk ikke lastet opp feilanalyse-bilde til R2")
        raise HTTPException(503, "Bildelagringen er utilgjengelig - proev igjen senere")
    fa.object_key = noekkel
    s.commit()
    return {"id": fa.id}
