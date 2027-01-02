"""
Felles fundament for datamodellen.

STRUKTURELL ADSKILLELSE (backend_spec §0/§7): forskningstabellene ligger i et
EGET Postgres-skjema (`research`) og har ingen fremmednoekler til
brukertabellene. SQLite (tester/lokalt) har ikke skjemaer; der oversettes
`research` til None via `schema_translate_map` i db.py og migrations/env.py.
"""
import enum
import uuid
from datetime import datetime, timezone

from sqlalchemy import DateTime, TypeDecorator
from sqlalchemy.orm import DeclarativeBase

RESEARCH_SCHEMA = "research"


class UtcDateTime(TypeDecorator):
    """
    Tidsstempel som ALLTID er tidssone-bevisst i Python og alltid UTC i basen.

    Uten dette blir det en stille felle: `utcnow()` gir en aware datetime, men
    en naiv `DateTime`-kolonne leverer en naive datetime tilbake. Alt som
    SAMMENLIGNER en ny verdi med en lagret - karantenevinduer, «er denne
    backupen eldre enn den lagrede?» - kaster da
    «can't subtract offset-naive and offset-aware datetimes», og bare paa de
    kodestiene som faktisk sammenligner. SQLite gjoer det verre ved aa levere
    naive verdier selv naar kolonnen er erklaert med timezone=True.

    Naive verdier inn (typisk ISO-tidsstempler fra klienten uten offset)
    tolkes som UTC.
    """
    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    def process_result_value(self, value: datetime | None, dialect) -> datetime | None:
        if value is None:
            return None
        return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)


class Base(DeclarativeBase):
    # Alle `Mapped[datetime]`-kolonner faar UtcDateTime uten aa maatte oppgi
    # typen eksplisitt.
    type_annotation_map = {datetime: UtcDateTime()}


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def as_utc(value: datetime) -> datetime:
    """Normaliserer en innkommende datetime (f.eks. fra en query-parameter) til
    aware UTC, saa den kan sammenlignes med lagrede verdier."""
    return (value.replace(tzinfo=timezone.utc) if value.tzinfo is None
            else value.astimezone(timezone.utc))


def new_uuid() -> str:
    return str(uuid.uuid4())


class StrEnum(str, enum.Enum):
    """Enum som lagres som tekst.

    Vi bruker gjennomgaaende `native_enum=False` paa kolonnene: Postgres-native
    ENUM-typer maa endres med egne ALTER TYPE-migrasjoner og finnes per skjema.
    Ren VARCHAR er billigere aa utvide, og verdien er lesbar i Supabases
    admin-UI.

    DET BLIR VARCHAR UTEN CHECK. Denne docstringen sa «VARCHAR + CHECK» til
    2027-01-01; `create_constraint` har vaert False som standard siden
    SQLAlchemy 1.4, og vi setter den ingen steder. Basen haandhever altsaa ingen
    verdiliste - Pydantic-valideringen i rutene er den eneste. Praktisk foelge:
    en ny enum-verdi krever ingen migrasjon. Se B-33.
    """


class Provider(StrEnum):
    google = "google"
    apple = "apple"
    email = "email"
    # phone (OTP) er utsatt til v2 - backend_spec §1.


class Platform(StrEnum):
    android = "android"
    ios = "ios"


class NameStatus(StrEnum):
    """Sensur av visningsnavn (§3): navnet eksponeres foerst etter godkjenning."""
    pending = "pending"
    approved = "approved"
    rejected = "rejected"


class ResultType(StrEnum):
    training = "training"
    hunt = "hunt"          # mer sensitivt enn treningsdata (kravspec §6)


class Position(StrEnum):
    """Speiler Position i android/.../Model.kt (BENK er fjernet)."""
    LIGGENDE = "LIGGENDE"
    SITTENDE = "SITTENDE"
    KNESTAENDE = "KNESTAENDE"
    STAAENDE = "STAAENDE"


class PosModifier(StrEnum):
    UTEN = "UTEN"
    ANLEGG = "ANLEGG"
    REIM = "REIM"


class FriendshipStatus(StrEnum):
    pending = "pending"
    accepted = "accepted"
    declined = "declined"
    blocked = "blocked"


class TeamKind(StrEnum):
    jakt = "jakt"
    skytter = "skytter"


class TeamRole(StrEnum):
    member = "member"
    leader = "leader"      # flere ledere er mulig (§4)


class InviteTarget(StrEnum):
    email = "email"
    phone = "phone"


class DeliveryStatus(StrEnum):
    """Leveringskvittering/-feil tilbake til klienten (§4)."""
    pending = "pending"
    sent = "sent"
    failed = "failed"
    accepted = "accepted"


class ElectionOutcome(StrEnum):
    pending = "pending"
    elected = "elected"
    cancelled = "cancelled"
    expired = "expired"


class ChallengeOutcome(StrEnum):
    pending = "pending"
    cancelled_leader_active = "cancelled_leader_active"
    leader_demoted = "leader_demoted"


class FailedTag(StrEnum):
    """
    HVA donasjonen VISER (§6). Staar ved siden av `capture_trigger`, ikke inni
    den - se docstringen der for hvorfor de to er ortogonale.

    NYE VERDIER SETTES INN HER FOERST, og rulles ut FOER klienten begynner aa
    sende dem: en ukjent verdi gir 422 fra valideringen, og 422 er ikke
    `retryable` (`android/KONTRAKT.md` §1). Feil rekkefoelge betyr at nettopp
    de donasjonene den nye verdien handler om, blir kastet.

    `test_sample` er et MIDLERTIDIG unntak fra betydningen over: den
    klassifiserer ingenting, men merker bilder samlet inn av testbryteren i
    testfasen. Den fjernes foer butikklansering (issue #29).
    """
    # Denne docstringen staar i `contracts/openapi.json` og leses av klienten,
    # saa implementasjonsnotatet hoerer hjemme her og ikke der:
    #
    # KOLONNEN ER VARCHAR(16) UTEN CHECK. `sa.Enum(native_enum=False)` har hatt
    # `create_constraint=False` som standard siden SQLAlchemy 1.4, og repoet har
    # aldri hatt en eldre pin enn `sqlalchemy>=2.0` - B-33 het lenge «VARCHAR +
    # CHECK», men CHECK-en har aldri eksistert. Basen haandhever altsaa ingen
    # verdiliste; valideringen her og i `Form(...)` er den eneste som finnes.
    # En ny verdi krever derfor INGEN migrasjon - men den maa inn i
    # `contracts/openapi.json` (invariant 12), for der staar listen klienten
    # leser. Vaktet av test_tag_kolonnen_har_ingen_check_og_trenger_derfor_...
    ocr_match = "ocr_match"
    ocr_mismatch = "ocr_mismatch"
    rejected = "rejected"
    # Brukeren fikk se bildet paa bekreftelsesskjermen og godtok treffene
    # (T1a i v0.38, issue #19). Den ENESTE taggen som sier at et menneske har
    # vurdert tallene; de tre andre beskriver hva maskinen mente.
    user_confirmed = "user_confirmed"
    # MIDLERTIDIG, og et bevisst unntak fra enumets egen betydning (issue #29).
    # Dette er ikke en feilanalyse. Testbryteren «Send alle bilder (test)» i
    # Utvikler-menyen er av som standard og sender HVERT bilde i testfasen, for
    # aa skaffe materialet AAP-K8 mangler. De fire andre verdiene svarer paa hva
    # som gikk galt, eller paa hvem som godtok tallene; denne svarer bare «dette
    # er innsamlet, ikke rapportert».
    #
    # BRYTEREN FJERNES FOER BUTIKKLANSERING. Sluttbetingelsen staar i
    # AAPNE_PUNKTER.md, som et unntak fra AAP-B13/#10 med navngitt slutt - #10
    # sier at vellykkede scans skal sende koordinater og ikke bilde, og denne
    # gjoer det motsatte med vilje. Ryker betingelsen, er det denne verdien som
    # gjoer at tabellen fylles opp med bilder appen ellers ikke skulle sendt.
    test_sample = "test_sample"


class CaptureTrigger(StrEnum):
    """
    HVORDAN bildet ble tatt (§6). Staar ved siden av `tag`, ikke inni den.

    `tag` svarer paa hva donasjonen VISER, og de to er ortogonale: en
    timeout-capture kan ende som hvilken som helst av de tre tag-verdiene. La
    man «timeout» inn i `FailedTag`, ville den overskrevet OCR-utfallet - og
    skulle begge deler bevares, maatte enumet dobles for hver nye
    capture-aarsak. Issue #11, B-53.

    NYE VERDIER SETTES INN HER FOERST, og rulles ut FOER klienten begynner aa
    sende dem: en ukjent verdi gir 422 fra valideringen, og 422 er ikke
    `retryable` (`android/KONTRAKT.md` §1). Feil rekkefoelge betyr at nettopp
    de donasjonene den nye verdien handler om, blir kastet.
    """
    auto = "auto"          # auto-capture-gatingen slapp bildet gjennom
    timeout = "timeout"    # tidsgrensen loep ut, gjeldende ramme ble tatt


class PositionGranularity(StrEnum):
    """Grovhet paa delt jaktposisjon (§7). Skadedata deles aldri som standard."""
    none = "none"
    kommune = "kommune"
    fylke = "fylke"
    exact = "exact"


class QuarantineScope(StrEnum):
    account = "account"
    ip = "ip"
