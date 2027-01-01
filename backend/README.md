# Bestefar backend

FastAPI-backend, se `../backend_spec.md` for kravene og
`../Plan_for_backend_implementering.odt` for faseplanen.

Ansvarsomraadene er ATSKILTE (kravspec §5):

1. **`/v1/stats`** — brukerens egne resultatdata (statistikk-sync).
   Standard: kun treffdata, ingen bilder. Bildelagring er brukerstyrt opsjon.
2. **`/v1/failed-analyses`** — opt-in innsending av feilede/lav-konfidens
   analyser (bilde + metadata) for CV-forbedring.
3. **`/v1/research`** — forskningsdata, STRUKTURELT ADSKILT (egne tabeller,
   pseudonym skytter-ID, eksplisitt samtykke). Kravspec §6.
4. **`/v1/feedback`** — melding fra bruker til utvikler (backend_spec §10).
5. **`/v1/backup`** — klient-kryptert blob med logg og innstillinger (§2).
   Serveren lagrer bytes den ikke kan lese. `PUT` avviser en blob hvis
   `client_ts` er eldre enn den lagrede (409) — se docstringen i
   `app/routers/backup.py` for hvorfor det vernet maa ligge server-side.
6. **`/v1/profile`**, **`/v1/users/search`**, **`/v1/friends`** — profil,
   delingsvalg, brukersoek og vennskap (§3, §3.1).
7. **`/v1/teams`**, **`/v1/messages`**, **`/i/{token}`** — lag, invitasjoner,
   lederskap, avstemning og meldingskoe (§4, §11).

Tre ting styrer venne-delen:

- **Soek gir kun eksakt treff** paa bruker-ID eller telefon, og kun for
  `findable`-brukere. Fritekstsoek paa navn ville gjort brukerbasen listbar.
- **Karantenen ligger i databasen** (`services/quarantine.py`), ikke i minnet
  som `ratelimit.py`: den skal overleve omstart og gjelde paa tvers av Flys
  maskiner. Bare MISLYKKEDE soek telles - treff er normal bruk.
- **Filtreringen er utgaaende og server-side** (`services/sharing.py`). Da er
  «deaktivering nuller delte felt» en garanti, ikke noe en modifisert klient
  kan omgaa.

Lagfristene (7 dager for avstemning og for inaktiv-leder-utfordring) avgjoeres
LAT - foerste gang noen spoer, ikke av en bakgrunnsjobb. Se docstringen i
`app/services/teamgov.py`. Naar push kommer i fase 8 boer et periodisk kall inn
saa varselet gaar paa fristen.

## Tidsstempler

Alle `Mapped[datetime]`-kolonner bruker `UtcDateTime` (se
`app/models/base.py`) via `type_annotation_map` paa `Base` - ikke oppgi
`DateTime` eksplisitt i `mapped_column`. Typen garanterer at verdier er
tidssone-bevisste i Python og UTC i basen, og tolker naive verdier inn (typisk
ISO-tid fra klienten uten offset) som UTC. Uten den kaster enhver
SAMMENLIGNING mot en lagret verdi «can't subtract offset-naive and
offset-aware datetimes». Bruk `models.as_utc()` paa datoer som kommer inn som
query-parametere.

`/health` rapporterer database- og e-poststatus, og svarer 200 saa lenge
prosessen lever (se `app/routers/health.py` for hvorfor).

## Lokal kjoering

Backenden har sitt EGET virtuelt miljoe, `backend/.venv` — ikke prosjektets
`.venv` (den er for CV-pipelinen og har cv2/scipy).

```powershell
cd backend
..\.venv\Scripts\python.exe -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
copy .env.example .env          # fyll inn ved behov
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
.\.venv\Scripts\python.exe -m pytest tests -q
```

SQLite som standard (`bestefar.db`); sett `DATABASE_URL` for Postgres.
Interaktiv API-dok paa `/docs` naar `ENV != prod`.

**Lokalt installeres `.txt`, ikke `.lock`** — og det er med vilje.
`requirements.lock` / `requirements-dev.lock` er kompilert for
`x86_64-manylinux_2_28`, altsaa for CI-runneren og for `python:3.12-slim` i
`Dockerfile`. `psycopg[binary]` og `cryptography` er plattformavhengige hjul, saa
laasen lar seg ikke installere paa Windows.

Foelgen er at din venv kan ha andre versjoner enn CI og produksjon. Det er
akseptert, men det betyr at **CI-kjoeringen er fasiten**, ikke ditt lokale loep —
se rutinen i `CLAUDE.md`.

## Drift (backend_spec §0.1)

| | |
|---|---|
| Vert | Fly.io, app `bestefar-api`, region `ams` (EU/EOES) |
| Database | Supabase Postgres (`Bestefar_base`, EU) |
| Objektlagring | Cloudflare R2 — feilanalyse-bilder (§6), `app/services/objstore.py` |
| CI/CD | GitHub Actions: push til `main` → `flyctl deploy` |

Secrets settes som Fly secrets, aldri i repoet (samme prinsipp som
`gradle.properties` for signeringsnoekkelen):

```powershell
flyctl secrets set DATABASE_URL="postgresql://postgres:<passord>@db.<ref>.supabase.co:5432/postgres" -a bestefar-api
flyctl secrets set FEEDBACK_TO="<utviklerens e-post>" -a bestefar-api
```

Objektlagringen (§6) trenger fire verdier. Mangler én av dem, lagres
feilanalyse-bildene i databasen — som er nettopp det §6 forbyr. Det er lokal- og
testmodus; i produksjon skal de staa:

```powershell
flyctl secrets set R2_ENDPOINT="https://<konto-id>.r2.cloudflarestorage.com" R2_BUCKET="<bucket>" -a bestefar-api
flyctl secrets set R2_ACCESS_KEY_ID="<id>" R2_SECRET_ACCESS_KEY="<hemmelighet>" -a bestefar-api
```

Verifiser etterpaa, begge deler:

```powershell
backend\.venv\Scripts\python.exe backend\tools\r2_check.py   # ekte PUT/GET/DELETE
curl https://bestefar-api.fly.dev/health                     # "bilder": "r2"
```

`r2_check.py` er den eneste maaten aa vite at signeringen faktisk godtas av R2;
`/health` sier bare at verdiene er lest og at de ikke er beviselig feil. Svarer
det `"bilder": "feilkonfigurert (...)"`, staar hva som er galt i parentesen, og
da trenger du ikke kjoere `r2_check.py` for aa finne det ut (B-51). Feilene R2
svarer med, og hva de betyr: `SignatureDoesNotMatch` (feil noekkel, eller
`R2_REGION` som ikke er `auto`), `NoSuchBucket`, `AccessDenied` (tokenet
mangler skrivetilgang - f.eks. uten EU-jurisdiksjon mot en `.eu`-bucket).

E-postvideresending (§10) er leverandoer-agnostisk: sett `RESEND_API_KEY`
ELLER `SMTP_HOST`+`SMTP_USER`+`SMTP_PASSWORD`. Uten noen av delene lagres
meldingen i databasen og logges — den gaar aldri tapt.

Android App Links (§4) serveres paa `/.well-known/assetlinks.json` og bygges av
`ANDROID_CERT_FINGERPRINTS` - kommaseparert, med release-avtrykket som
standardverdi i koden. Legg til flere UTEN utrulling:

```powershell
flyctl secrets set ANDROID_CERT_FINGERPRINTS="<release>,<debug>" -a bestefar-api
```

Verifiser at fila naaes utenfra, ikke bare at ruta finnes:

```powershell
curl https://bestefar-api.fly.dev/.well-known/assetlinks.json
```

To ting som gjoer at lenken stille aapner nettleseren i stedet for appen:
`autoVerify` bruker signeringssertifikatet til DET INSTALLERTE BYGGET (et
debug-bygg verifiserer ikke mot release-avtrykket), og med Play App Signing paa
er avtrykket over bare OPPLASTINGSnoekkelen - da maa Plays eget
signeringsavtrykk med. Status paa enheten: `adb shell pm get-app-links
no.bestefar.app`.

For automatisk deploy fra GitHub trengs repo-secret `FLY_API_TOKEN`:

```powershell
flyctl tokens create deploy -a bestefar-api
```

## Datamodell

`app/models/` er delt etter ansvar:

| Modul | Innhold |
|---|---|
| `user.py` | konto, identitet, delingsvalg, backup, misbruksvern (§1, §2, §3.1) |
| `training.py` | serier og treff (§5) — speiler `SeriesRecord`/`Shot` i `Model.kt` |
| `social.py` | venner og lag, invitasjoner, lederavstemning, meldingskoe (§3, §4, §11) |
| `ops.py` | feilanalyse (§6) og feedback (§10) |
| `research.py` | forskningsdata i EGET skjema — ingen FK til brukertabellene (§7) |

Tre valg som er verdt aa kjenne til:

- **Forsknings-ID avledes, den lagres ikke.** `services/pseudonym.py` regner
  HMAC-SHA256(hemmelighet, user_id). En oppslagstabell ville vaert nettopp den
  reversible koblingen §7 forbyr. Hemmeligheten maa aldri roteres uten en plan
  for eksisterende forskningsdata.
- **Serie-ID er klientens egen UUID.** Opplasting blir da idempotent, slik at
  klienten trygt kan sende en koet serie flere ganger (§5).
- **Enum-kolonner er VARCHAR uten CHECK** (`native_enum=False`), ikke Postgres
  ENUM: billigere aa utvide, og lesbart i Supabases admin-UI. Punktet sa
  «VARCHAR + CHECK» til 2027-01-01 — `create_constraint` er False som standard
  og settes ingen steder, saa basen haandhever ingen verdiliste; valideringen i
  rutene er den eneste. En ny enum-verdi krever derfor ingen migrasjon, men den
  maa regenereres inn i `contracts/openapi.json`. Se B-33 og B-59.

Konkret feltinnhold i forskningsdatasettet er fortsatt IKKE avklart — se
`TODO(eier)` i `app/models/research.py`.

## Migrasjoner

```powershell
cd backend
.\.venv\Scripts\python.exe -m alembic upgrade head
.\.venv\Scripts\python.exe -m alembic revision -m "hva du endret"    # tom, fylles ut for haand
```

**Migrasjonene skrives for haand.** `--autogenerate` er ikke brukbart mot
SQLite: `schema_translate_map` gjoer `research`-skjemaet usynlig for
refleksjon, saa Alembic foreslaar aa slette hele skjemaet. Vil du ha et utkast,
kjoer autogenerate mot en Postgres-base (`TEST_DATABASE_URL`) og les resultatet
som et utkast, ikke som en migrasjon.

I produksjon kjoerer `alembic upgrade head` som `release_command` i `fly.toml`,
altsaa FOER den nye versjonen slippes til. Feiler migrasjonen, stanses
deployen og forrige versjon blir staaende.

`AUTO_CREATE_TABLES` (`create_all`) finnes bare som bekvemmelighet lokalt og er
`false` i produksjon — Alembic eier skjemaet.

`tests/test_migrations.py` sammenligner modellene med basen etter
`upgrade head`, saa en modellendring uten migrasjon feiler i CI i stedet for
ved deploy. Den kjoerer bare mot Postgres: skjemaet `research` finnes ikke paa
SQLite. CI kjoerer derfor suiten to ganger — SQLite og Postgres.

## Ikke aktiver uten videre

`/v1/research` skal ikke tas i bruk mot ekte brukere foer personvernerklaering
foreligger og behovet for DPIA er avklart (backend_spec §7/§9). Klienten har
samme sperre via `Dialogs.RESEARCH_ENABLED`.
