# Funksjonsoversikt

Én linje per funksjon i appen: hva den er, hvor langt den er kommet, hvor den
bor i koden, og hvilket issue eller ÅP-punkt som er åpent på den.

**Dette er et register, ikke en beskrivelse.** Hva funksjonene *gjør* står i
`flytskjema.md`; hvorfor de ble slik står i beslutningsloggene; hva hver runde
endret står i områdets `CHANGELOG.md`. Står det en forklaring her, er den på
avveie (rot-`CLAUDE.md` §4).

**Eier:** leder-økta. De tre områdeøktene oppdaterer **sin egen linje** når en
runde er ferdig — ikke fila ellers. Bygget 2027-01-02 fra kode, `flytskjema.md`,
endringsloggene og åpne issues.

## Status

| Status | Betyr |
|---|---|
| `planlagt` | Retningen er valgt, men ingenting er bestilt. Har et ÅP-punkt, ikke et issue. |
| `bestilt` | Bestilt av eier eller meldt som issue. Ikke bygget, eller bygget bare på den ene siden. |
| `bygget` | Koden finnes og bygget er grønt. **Ikke sett virke på enhet.** |
| `på telefon` | Sett virke på enhet eller på bane, med dato for observasjonen. |

**v0.38 ligger på `main` i to commits:** `49e3941` (2026-12-31, probeloggen og
rygg-hintet) og `2bfa08e` (2027-01-02, capture-teksten, T1a og `gate_summary`).
Da denne fila ble skrevet var bare den første pushet; forbeholdet som sto her om
at alle `· v0.38`-linjer manglet på `main`, gjaldt altså bare den andre halvdelen
og er nå uansett innfridd.

**Eier testet v0.38 på telefon 2027-01-02.** Testen er grunnen til at fem punkter
nå står som `bestilt` igjen under 0.39 — de ble sett på enhet og virket ikke som
tenkt. Det er verdt å merke seg at `bygget`-linjene her *ikke* ble til `på
telefon` av at en test ble kjørt: en test kan like gjerne flytte en linje
nedover. UI løfter sine egne linjer i 0.39-runden.

**`bygget` betyr «ingen skrevet verifisering finnes», ikke «virker ikke».** Flere
funksjoner er eldre enn den skriveregelen og er trolig prøvd for lengst — men en
påstand om at noe virker skal ha verifiseringen ved seg (rot-`CLAUDE.md` §7.4),
og der den mangler, står det `bygget`. Ser du en linje du vet er prøvd, løft den
og skriv datoen.

---

## A. CV-kjernen

| Funksjon | Status | Hvor i koden | Issue / ÅP |
|---|---|---|---|
| Auto-capture: ti delporter avgjør om rammen knipses | på telefon · bane 2026-12-29 | `core/src/autocapture.cpp` | ÅP-K1, ÅP-K6, ÅP-K7 |
| Skjermdeteksjon og perspektivretting | bygget · orakel 10/10 | `core/src/screen.cpp`, `perspective.cpp` | — |
| Ringdeteksjon og skalering | bygget · orakel 10/10 | `core/src/rings.cpp`, `circles.cpp`, `outer_circle.cpp` | ÅP-K5 |
| Treffdeteksjon | bygget · orakel 10/10 | `core/src/hits.cpp`, `overlap.cpp` | ÅP-U14 |
| Poengberegning | bygget · orakel 10/10 | `core/src/scoring.cpp` | — |
| Konfidensmålet (interim-heuristikk, ikke OCR-basert) | bygget | `core/src/analyze.cpp` | ÅP-K3 |
| `bf_version()` og C-FFI-et | på telefon · v0.25-broa | `core/src/ffi.cpp`, `include/bestefar/bestefar_ffi.h` | — |
| Tom skive skal gi 0 treff, ikke avvisning | bestilt · årsak funnet i kjernen, venter på eier | `core/src/analyze.cpp:75-79`, `config.h:138` | #27 |
| → klientens halvdel: OCR kjøres uansett antall treff, «SUM 0» bekrefter tom skive | bygget v0.39 · **uprøvd: intet bilde vi har når grenen** (ÅP-K9) | `OcrVerifier.kt` (`verify`, `readScoreList`, `evaluate`) | #27 |
| Reproduserbarhet på marginale bilder (±1 LSB) | bestilt · **ustabiliteten er påvist, ikke forklart** | `_probe_field_flags.py`, Python-referansen | **ÅP-K8** |
| Stadielokalisering: hvilket stadium slår om først | bestilt · venter på eiers klarsignal for stderr-instrumentering | `core/src/analyze.cpp` og nedover | ÅP-K8 |
| Stabilitetsmål kjernen kan rapportere (forslag S1) | planlagt | — | ÅP-K8 |
| Marginale bilder inn i oraklet (forslag S2) | planlagt · eier | `Testsett/`, `verify_cset_cpp.py` | ÅP-K8 |
| Gjenskinnsporten svinger rundt terskelen | planlagt | `core/src/autocapture.cpp` | ÅP-K7 |
| Deduplisering av over-deteksjon | planlagt | `core/src/hits.cpp` | ÅP-U14 |
| MPI-firkanten (cluster-senter-ikonet) | planlagt · `aux` står klar | `core/src/analyze.cpp` | ÅP-K4 |
| Andre skive- og apparatoppsett enn DFS 100 m | planlagt | — | ÅP-K5 |
| iOS-skjelett mot samme C-header | bygget · stub | `ios/` | — |

## B. Scan-flyten

| Funksjon | Status | Hvor i koden | Issue / ÅP |
|---|---|---|---|
| Scan-skjermen (eneste liggende skjerm) | på telefon · bane 2026-12-29 | `CaptureActivity.kt` | — |
| Ro på scan-teksten (hysterese, 233 → få tekstbytter) | bygget · v0.38 | `CaptureHint.kt` | — |
| Gate-merker live på skjermen | på telefon · bane 2026-12-29 | `GateBadges.kt`, `Gates.kt` | #17 |
| Terskeloverstyring uten nytt bygg | bygget · **uprøvd på enhet** | `Tuning.kt` | ÅP-K1 |
| Probelogg som CSV, v2 med fire ROI-kolonner | bygget · v0.38 | `ProbeLog.kt` | #17 |
| Deling av probeloggen fra telefonen | på telefon · bane 2026-12-29 | `ProbeLog.kt` | — |
| Tidsgrense på auto-capture (8 s) | på telefon · v0.30 | `CaptureActivity.kt` | ÅP-K1 · **eier: 8 s opp?** |
| Skjermbilder lagres i bildearkivet (Aldri/Alle/De beste) | bygget | `CaptureActivity.kt`, `Store.kt` | — |
| JNI-broa, 20 verdier | bygget · v0.38 | `jni_bridge.cpp`, `BestefarCore.kt` | — |
| Resultatkortet | på telefon · v0.30 | `ResultActivity.kt` | — |
| Skivevisningen (retning rettet i v0.30) | på telefon · v0.30 | `ScanFrameView.kt` | #12 lukket |
| OCR leser apparatets poengliste (ML Kit) | bestilt · leste ingenting på enhet 2027-01-02 | `OcrVerifier.kt` | **#25**, ÅP-U1 |
| «Kontroll av treffene nødvendig» (T1a) | på telefon 2027-01-02 · skjermen kom, med avvik | `ResultActivity.kt` | **#21**, **#23**, #28 |
| OCR-presedens + «Lagre leste poeng» på T1a-skjermen | bygget v0.39 · ikke på enhet | `ResultActivity.kt` (`renderConfirm`) | **#30** |
| Samtykke til feilanalysekanalen | avkrysningsboksen er eneste vei · dialog uten sender fjernet v0.39 | `ResultActivity.kt` (`finishWithOptionalSend`) | — |
| Kvittering på sendt donasjon («Sendt» / «Lagt i kø») | bygget · v0.39 | `Sync.kt` (`pendingFate`), `MainActivity.kt` | **#24** |
| Taggen `user_confirmed` på bekreftet donasjon | bygget · begge Fly-maskinene rullet (`[2/2]`, deploy 53273592318, 2027-01-02) | `Sync.kt` (`WIRE_TAGS`) | #19 lukket · **#26** |
| Port-sammendrag (`gate_summary`) følger donasjonen | bygget klient · ute på server | `Sync.kt`, `failed_analyses.py` | **#20** |
| Feilanalyse-køen (donasjon ved avvist analyse) | bygget | `Sync.kt` | ÅP-U15, ÅP-U16 |
| Vellykkede scans skal sende koordinater, ikke bilde | bestilt | `Sync.kt` | **#10**, ÅP-B13 |
| Stillingsvelger (4 stillinger + anlegg/reim) | bygget | `ResultActivity.kt` | — |
| «Er dette innskyting?» | bygget | `Stats.kt` (`looksMiscalibrated`) | — |
| Duplikatvarsel «Lik forrige serie» | bygget | `Store.kt`, `Stats.kt` | — |
| Hard grense på 10 skudd uten OCR-fasit | bygget · v0.38 | `ResultActivity.kt` | — |
| «Mitt jaktmål» ved tredje serie | bygget | `SummaryActivity.kt` | — |

## C. Lagring, visning og statistikk

| Funksjon | Status | Hvor i koden | Issue / ÅP |
|---|---|---|---|
| Alt lagres lokalt, appen virker uten konto | bygget | `Store.kt` (`series.json`, `hunts.json`) | — |
| Soft-delete med gravsteiner | bygget | `Store.kt` | — |
| Serielogg | bygget | `SerieloggActivity.kt` | — |
| Trendgraf (20-skudds snitt, 2 jaktår) | bygget | `TrendView.kt` | ÅP-U24 |
| Innsikt: 7-raders matrise stilling × vilt × vinkel × hold | bygget | `InnsiktFragment.kt` | ÅP-U6 |
| Avstandsvelger på hovedskjermen | bygget | `MainActivity.kt` | ÅP-U2 |
| Ballistikk-/holdkalkulator | bygget | `KalkulatorActivity.kt` | ÅP-U2 |
| Skyteøkt-visning | bygget | `OktFragment.kt` | — |
| Statistikk på serverside | bygget | `backend/app/routers/stats.py` | ÅP-B3, ÅP-B4 |

## D. Jaktloggen

| Funksjon | Status | Hvor i koden | Issue / ÅP |
|---|---|---|---|
| Logg jaktskudd (enkel / detaljert visning) | bygget | `JaktActivity.kt` | ÅP-U3, ÅP-U4, ÅP-U5 |
| Se og redigere registrerte skudd | bygget | `RegistrerteSkuddActivity.kt` | — |
| Kunngjøring av felt dyr, med forhåndsvisning | bygget | `Announce.kt`, `hunts.py` | — |
| Krev opplåsing for jaktloggen (av som standard) | bygget | `Lock.kt` | — |
| «År uten skadeskudd» — hvor hører det hjemme | planlagt | — | ÅP-U7 |

## E. Konto, sikkerhetskopi og profil

| Funksjon | Status | Hvor i koden | Issue / ÅP |
|---|---|---|---|
| Innlogging med Google (Credential Manager) | bygget | `Login.kt`, `LoggInnActivity.kt`, `auth.py` | ÅP-U19, ÅP-U26 |
| Innlogging med kode på e-post | bygget | `Login.kt`, `auth.py` | ÅP-U19 |
| Innlogging med Apple | bygget server · klient mangler | `auth.py` | ÅP-E5 |
| Telefon-OTP | planlagt | — | ÅP-E9 |
| Token, refresh og tyverideteksjon | bygget | `Auth.kt`, `Api.kt`, `auth.py` | — |
| Kontosletting (raden tømmes, slettes ikke) | bygget | `account.py` | ÅP-U18 |
| Sikkerhetskopi: ta og gjenopprette | bygget | `Backup.kt`, `backup.py` | ÅP-U13, ÅP-U20, ÅP-U28 |
| Gjenopprettingskoden (nødutgang) | bygget | `BackupKeys.kt` | — |
| Nøkkeldeponering, «gjenopprett uten kode» | bygget | `BackupKeys.kt`, `backup.py` | — |
| Profil og visningsnavn | bygget | `ProfilActivity.kt`, `profile.py` | ÅP-U25, ÅP-U33, ÅP-B8 |
| Avanserte innstillinger | bygget | `AvansertActivity.kt` | ÅP-U18, ÅP-U21, ÅP-U22 |
| Slett alle data | bygget | `AvansertActivity.kt` | ÅP-U18, ÅP-U23 |

## F. Venner og lag

| Funksjon | Status | Hvor i koden | Issue / ÅP |
|---|---|---|---|
| Venner: søk, forespørsel, svar, fjern | bygget | `VennerActivity.kt`, `friends.py` | ÅP-U31 |
| Lag: opprett, medlemsliste, lagside | bygget | `LagActivity.kt`, `TeamPageActivity.kt`, `teams.py` | ÅP-U29, ÅP-U32 |
| Inviter medlem | bygget · v0.35 | `TeamPageActivity.kt`, `teams.py` | — |
| Fjern medlem | bygget · v0.35 | `TeamPageActivity.kt` | — |
| Invitasjonslenken åpner appen (intent-filter) | bygget · v0.36 · **issue fortsatt åpent** | `InviteActivity.kt` | **#15** |
| Lederskifte, valg og lederutfordring | bygget server · klient delvis | `teams.py` | — |
| Nærliggende lag | bygget | `teams.py` (`/v1/teams/near`) | ÅP-B6 |
| Delingsmodellen: hvem ser hva | planlagt | `profile.py` (`/sharing`) | ÅP-U30 |

## G. Beskjeder og varsler

| Funksjon | Status | Hvor i koden | Issue / ÅP |
|---|---|---|---|
| Meldingskøen: hentes ved oppstart, ack etter visning | bygget | `Messages.kt`, `messages.py` | ÅP-U23 |
| Push via FCM | på telefon · `/health` → `"push":"fcm"` 2026-08-11 | `Push.kt`, `PushService.kt` | — |
| Enhetsregistrering for push | bygget | `devices.py` | — |
| Tilbakemelding fra appen | bygget | `feedback.py` | ÅP-B9 |

## H. Forskningsdata og personvern

| Funksjon | Status | Hvor i koden | Issue / ÅP |
|---|---|---|---|
| Forskningssamtykke | bygget · bak `RESEARCH_ENABLED` | `research.py`, `Dialogs.kt` | ÅP-U9, ÅP-E1 |
| Feltinnholdet i forskningsdatasettet | planlagt | — | **ÅP-K2** |
| Skadedata: navn og feltliste stemmer ikke | planlagt | `research.py` | ÅP-B2 |
| Avledet pseudonym, aldri lagret | bygget | `services/pseudonym.py` | — |
| Tillatelsesliste for delte felter | bygget | `research_filter.py` | — |
| Skivebilder kan inneholde navn og medlemsnummer | planlagt | `Sync.kt` | ÅP-U15 |
| Ingen rutine tømmer `deletion_requests` | planlagt | `research.py` | ÅP-E2 |
| Personvernerklæring + DPIA | planlagt · eier | — | ÅP-E1 |

## I. Drift og utviklerverktøy

| Funksjon | Status | Hvor i koden | Issue / ÅP |
|---|---|---|---|
| `/health` med nøkkel-ID og push-status | bygget | `health.py` | ÅP-E13 |
| Ratebegrensning (i minnet, per maskin) | bygget · kjent unøyaktig | `ratelimit.py` | ÅP-B9 |
| Håndheving av lagringsfrister | planlagt | — | ÅP-B14, ÅP-B7 |
| `contracts/openapi.json` sjekkes av CI | bygget | `tools/gen_openapi.py` | ÅP-B10 |
| `/health` viser maskinens egen revisjon og kodeversjon | planlagt · foreslått av backend | `health.py` | ÅP-E13 |
| Låsen er i takt med kravfila (CI-steg) | bygget | `.github/workflows/ci.yml` | ÅP-B15 |
| Utviklermeny | bygget | `DevTools.kt` | — |
| Testmodus (gate-merker + CSV) | på telefon · bane 2026-12-29 | `DevTools.kt`, `ProbeLog.kt` | #17 |

---

## Det som er bestilt akkurat nå

Åpne issues er det samme som det som er bestilt (eiers regel, 2027-01-02).

| Issue | Hva | Hos |
|---|---|---|
| #19 | `user_confirmed` i `FailedTag` — committet `9472aa1`, **ikke utrullet** | backend → ui |
| #20 | `gate_summary` tas imot — ute i produksjon, klienten sender | ui |
| #15 | Invitasjonslenken — bygget i v0.36, **issuet er ikke lukket** | ui |
| #10 | Vellykkede scans sender koordinater, ikke bilde | ui |
