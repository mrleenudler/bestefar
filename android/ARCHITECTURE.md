# Arkitektur — Android-klienten (`android/`)

**Underlag:** `bestefar_UI_spec.md` (UI/UX) og `backend_spec.md` (kontrakt).
Skjermflyten står i `docs/flytskjema.md`; kontrakten mot serveren i
`android/KONTRAKT.md`; CV-kjernen i `core/ARCHITECTURE.md`.

Dette er **beslutningsloggen for klienten** — hvorfor lagene ser ut som de gjør,
og hva som ble vraket underveis. Flyttet ordrett ut av `docs/ARCHITECTURE.md`
2026-08-07 da dokumentet ble splittet etter arbeidsområde; se
`docs/ARCHITECTURE.md` for kartet over splitten.

## Klientens nettverkslag (v0.14–v0.15)

Appen er **offline-først**: alt virker uten nett, og et mislykket kall er
normaltilstanden, ikke en feil.

- `Api.kt` — `HttpURLConnection`, ingen nytt bibliotek. Én enkelt-tråds kø, så
  opplastinger går i rekkefølge og ikke parallelt mot en gratis-tier.
  Basis-URL fra `BuildConfig.API_BASE_URL`, overstyrbar i DevTools.
  `Authorization: Bearer` settes fra `Auth.accessToken(ctx)` når den er satt
  (fram til v0.16 fra `Store.authToken`, som nå bare finnes som
  `legacyAuthToken` for engangsmigreringen).
  **Feilklassifiseringen (`retryable`) eies av `KONTRAKT.md` §1** — den er en
  avtale med serveren, ikke en intern detalj.
- `Sync.kt` — filbasert kø i `filesDir/dev_uploads` mot `/v1/failed-analyses`.
  Filbasert med vilje: overlever appdrap, omstart og flymodus uten database.
  Formatet på køfilene står i `KONTRAKT.md` §2.
- `Backup.kt` — klient-kryptert sikkerhetskopi (backend_spec §2). Serveren
  lagrer bytes den ikke kan lese, så serialisering, kryptering og
  gjenoppretting er **helt** klientside og testbart uten server. Blobens ytre
  format — det serveren ser — står i `KONTRAKT.md` §3. Klartekst er JSON:
  `{v, app, ts, prefs, series[], hunts[]}`.

  **Nøkkelavledningen er valget som betyr noe her**, og den er ikke en del av
  kontrakten: PBKDF2-HMAC-SHA256, 210 000 runder, over en generert
  gjenopprettingskode på 20 tegn (Crockford-base32 minus I/L/O/U ⇒ 100 bit).
  Bevisst **ikke** et brukervalgt passord: angriperen har hele bloben og kan
  gjette offline, så ingen server kan bremse ham — og et passord folk velger
  selv, har langt under 100 bit. Prisen er at koden må oppbevares, og
  konsekvensen står i UI-et: mister brukeren koden, er kopien tapt.

  Selve problemet er nøkkelen, ikke kryptoen. En nøkkel som bare finnes på
  telefonen er verdiløs i akkurat det scenarioet kopien finnes for — telefonen
  er borte. Derfor de tre lagene i `BackupKeys.kt` under.

## Økt og hemmeligheter (v0.16)

- `Secrets.kt` — AES-256-GCM-nøkkel i **Android Keystore**, chiffertekst i en
  **egen** prefs-fil (`bestefar_secrets`). Egen fil er ikke kosmetikk:
  `Store.exportPrefs()` er generisk over hele `bestefar_ui`, så alt som legges
  der havner i sikkerhetskopien. Tokener og gjenopprettingskoden hører ikke
  hjemme i en kopi som skal flyttes til en annen telefon.
  `androidx.security:security-crypto` ble vraket — den er avviklet av Google, og
  Keystore er grunnmuren den sto på uansett.
- `Auth.kt` — access-token (statsløs JWT, 60 min, kan ikke tilbakekalles) +
  refresh-token (roteres ved hver bruk). `refresh()` er `@Synchronized` fordi to
  parallelle fornyelser ville sett ut som en tokenlekkasje for serveren og
  tilbakekalt alle brukerens økter. `logout()` avregistrerer enheten for push
  **først** (mens tokenet virker), tilbakekaller så refresh-tokenet, og sletter
  begge lokalt uansett utfall. `Api` prøver på nytt etter 401 nøyaktig én gang.
- `BackupKeys.kt` — nøkkelen til kopien i tre lag: lokalt → **Block Store**
  (kun når `isEndToEndEncryptionAvailable()`) → frivillig deponering hos
  serveren (`/v1/backup/key-escrow`, av som standard). Koden er nødutgangen.
  Det som deponeres er **gjenopprettingskoden som ASCII, base64-kodet** — men
  serveren skal ikke vite det, og gjør det ikke: for den er `key_material`
  ugjennomsiktige byte (`KONTRAKT.md` §4). Sender vi en avledet nøkkel i stedet
  senere, er det en klientendring alene.
- `Lock.kt` — `BiometricPrompt` foran jaktloggen, av som standard, fem minutters
  frist. En dør, ikke kryptering; loggen ligger like lesbar på disk.
- `Login.kt` (v0.17) — veien *inn* i en økt. **Credential Manager**
  (`GetSignInWithGoogleOption`), ikke den utfasede `GoogleSignInClient`. Den
  eksplisitte knappeflyten er valgt framfor den filtrerte bunnarken, fordi
  bunnarken feiler for en bruker som aldri har logget inn før — nettopp den
  brukeren en «logg inn»-knapp finnes for. Callback-API-et brukes så
  innloggingen ikke drar inn coroutines i en kodebase uten dem.
  `BuildConfig.GOOGLE_WEB_CLIENT_ID` leses ved bygg ut av
  `google-services.json` (`client_type: 3`) — to kopier av samme ID kommer i
  utakt, og symptomet er et gyldig token backenden avviser.
- `Messages.kt` (v0.19) — meldingskøen, den *andre* halvdelen av §11.
  Arbeidsdelingen er backendens: køen er garantien, pushen er rask levering. Til
  v0.18 leste klienten bare pushen, så garantien fantes ikke — en bruker uten
  varseltillatelse fikk ingenting. Køen hentes ved appstart og vises **etter**
  oppstartsvinduene, ikke oppå dem; derfor `onStartupOverlaysDone` i
  `MainActivity`, som hver utgang av oppstartskjeden må kalle.
  **Kvitteringen sendes etter visning**, ikke ved henting — serveren markerer i
  stedet for å slette for å tåle en klient som krasjer imellom, og kvitterer vi
  for tidlig, kaster vi bort nettopp den toleransen. Prisen er at en melding kan
  vises to ganger. `kind` lagres som `String`, ikke som enum: backenden skal
  kunne legge til en meldingstype uten en klientutgivelse.
- **`Api.send` med `GET` var i praksis `POST` til og med v0.18.** `request()`
  åpnet alltid utstrømmen, og `HttpURLConnection` gjør en GET om til POST i det
  øyeblikket den åpnes — arvet JDK-oppførsel, ikke en Android-detalj. `GET
  /v1/backup/meta` og `GET /v1/backup/key-escrow` fikk derfor 405. Fikset ved å
  bare åpne utstrømmen når det finnes en kropp å skrive; `Api.download` var
  alltid riktig.

  **Det interessante er hvorfor det overlevde tre versjoner.** Ingen av de to
  kallene kunne rope: `Backup.meta()` hadde **ingen kaller i det hele tatt**, og
  `BackupKeys.escrowGet()` ble svelget av `resolve()`, som returnerer tom streng
  både når deponeringen er tom og når kallet ikke nådde fram. Utad så det ut som
  «ingen nøkkel deponert», og brukeren ble bedt om gjenopprettingskoden — det
  funksjonen fantes for å slippe. Begge er rettet i v0.19: `meta()` gater
  gjenopprettingen, og `resolve()` logger alt som ikke er 404.

  `escrowPut` og `escrowDelete` var **ikke** rammet; PUT og DELETE coerces ikke.
  405-grenen i `AvansertActivity.confirmEscrow` gjelder `escrowPut` og har aldri
  vært utløst av dette — den er defensiv gjetning uten kjent opphav, som er en
  beslektet, men annen svakhet.
- `Push.kt` / `PushService.kt` (v0.18) — FCM. `register()` kalles ved hver
  oppstart (idempotent `PUT /v1/devices`) og er en no-op uten konto.
  **Merk asymmetrien:** backenden sender en `notification`-blokk, så Android
  tegner varselet selv når appen er i bakgrunnen — `onMessageReceived` kjøres
  kun i forgrunnen. Bakgrunnstilfellet styres derfor av
  `default_notification_*`-meta-data i manifestet, forgrunnstilfellet av kode.
  Begge må stemme, ellers forsvinner enten halvparten av varslene eller
  utseendet deres. Kanalen opprettes i `BestefarApp` fordi den må finnes før
  det første varselet, også når appen ikke har kjørt kode.

**Soft-delete** (v0.15): `SeriesRecord.deletedAt` / `HuntRecord.deletedAt`.
Sletting setter tidsstempel i stedet for å fjerne raden — uten gravsteinen har
klienten ingenting å fortelle backenden, og en gjenoppretting ville lagt inn
igjen det brukeren slettet. `allSeries()`/`allHunts()` filtrerer dem bort, så
visningskoden er uendret; `allSeriesRaw()`/`allHuntsRaw()` gir hele sannheten
til synk og sikkerhetskopi. Hva som må sendes over ledningen: `KONTRAKT.md` §5.

## Androids automatiske sikkerhetskopi er slått av (v0.26)

`android:allowBackup="false"` i manifestet. **Ikke sett den tilbake til `true`
fordi appen ser ut til å mangle sikkerhetskopi.** Appen har en, og den er
klient-kryptert; Androids er en annen ting med andre egenskaper.

**Hva den omfattet.** Fram til v0.26 sto `allowBackup="true"` uten
`dataExtractionRules` eller `fullBackupContent`, altså med standardomfang: hele
`filesDir`, `shared_prefs` og `databases`. Konkret betyr det `series.json`,
**`hunts.json`** — art, sted, koordinater og utfall — køede skivebilder i
`filesDir/dev_uploads`, og hele `bestefar_ui`. Alt hos Google, i klartekst.

**Grunn 1: det motsier hele backup-designet.** Vi krypterer bloben på telefonen
nettopp for at serveren ikke skal kunne lese jaktloggen, og deponerer nøkkelen
bare når brukeren sier ja. Samtidig lå den samme loggen ukryptert hos en
tredjepart, uten at noen hadde spurt. Den ene halvparten av designet gjorde den
andre meningsløs.

`bestefar_secrets` var mindre alvorlig: innholdet er chiffertekst fra en
Keystore-nøkkel som er enhetsbundet og slettes ved avinstallering, så den
kopien er ubrukelig uansett hvor den havner.

**Grunn 2: den gjorde gjenopprettingstestene verdiløse.** Data som kom tilbake
etter avinstallering og reinstallering av v0.25 kan like gjerne ha vært Androids
verk som appens. Uten å skru den av kan vi ikke skille «vår gjenoppretting
virket» fra «Android la det tilbake» — og det er den ene funksjonen vi ikke har
råd til å tro på uten bevis.

**De to ble skilt i felt 2026-08-15.** Kopi tatt med v0.25 på en
Google-innlogget konto; v0.25 avinstallert; v0.27 installert. **Appen var da tom
— verifisert før noe ble hentet**, og det er selve beviset: med
`allowBackup="true"` ville dataene vært der allerede. Deretter innlogging med
Google, gjenoppretting valgt, kopiens dato kontrollert i dialogen, og dataene
kom tilbake. Fire ting følger av den ene runden:

- **Androids kopi er faktisk av.** Tomt utgangspunkt etter reinstallasjon.
- **Vår gjenoppretting virker**, og den virker **på tvers av versjoner** — en
  blob skrevet av v0.25 ble lest av v0.27.
- **Ekte Google-innlogging virker ende-til-ende**, altså er `GOOGLE_CLIENT_IDS`
  den riktige web-klient-ID-en og ikke Android-klient-ID-en (`backend_spec.md`
  §15 — den forvekslingen gir *også* 401 og kunne ikke oppdages på annen måte).
- **«Avbryt» sletter ingenting.** I samme runde ble en gjenoppretting avbrutt
  mot en konto med data, og de lokale dataene sto igjen urørt — v0.25-fiksen
  bekreftet på enhet, ikke bare i kode.

To ting runden **ikke** avgjorde, og som derfor ikke skal leses inn i den: om
nøkkelen kom fra deponeringen eller fra Block Store (`BackupKeys.resolve` prøver
begge, og ingen gjenopprettingskode ble tastet), og om kopien ble tatt manuelt
eller av førstegangstilbudet.

**Rettelse til v0.22-begrunnelsen.** Der står det at `BackupKeys.resolve` hoppet
over deponeringen fordi «`st.backupEscrow` ligger i prefs, og prefs er borte
etter en reinstallasjon». Den siste delen holder ikke når Androids kopi er på —
da legges prefs tilbake. **Rettelsen i v0.22 er likevel riktig**, men av en
sterkere grunn enn den som ble skrevet: serverens `escrowed` er autoritativ
uansett hva som skjer med lokale preferanser, mens den lokale bryteren avhenger
av en mekanisme vi verken styrer eller kan forutsi.

**Prisen.** Bytter brukeren telefon uten å ha tatt en sikkerhetskopi i appen, er
dataene borte. Det er en reell kostnad, og den er akseptert fordi alternativet
er å dele jaktloggen med en tredjepart uten samtykke. Motvekten er at
sikkerhetskopi nå tilbys ved første innlogging, og at nøkkeldeponering er på som
standard (v0.26) — appens egen kopi skal være den som virker.

## Broen til CV-kjernen

`app/src/main/cpp/jni_bridge.cpp` ligger i dette området, men er **forbruker** av
kjernens C-API (`core/include/bestefar/bestefar_ffi.h`). Endres headeren, eier
kjernen endringen og klienten følger etter — meld issue med label `kjerne`, ikke
rediger `core/` (rot-`CLAUDE.md` §2.1).

Kotlin-datastrukturene i `BestefarCore.kt` speiler C-structene. Kontrakten selv —
statuskoder, `BfResult`-feltene, `BF_MAX_HITS` — er dokumentert i
`core/ARCHITECTURE.md`, «CV-kontrakt».

### Flat-array-protokollen utvides bakfra (v0.37, v0.38)

Begge veier over broen er flate `double[]`. **Nye felter legges bakerst**, aldri
inn i midten: probe-arrayen gikk fra 15 til 18 verdier da kjerne 1.1.0 la til
`ring_evidence`, `content_ok` og `edge_cut` (issue #16), og fra 18 til 20 da
ROI-boksens bredde og høyde ble lagt til i v0.38 (issue #17). Indeksene 0–14 er
uendret siden kjerne 1.0, 0–17 siden 1.1.0. Det gjør at de to halvdelene kan
være usynkroniserte i én retning uten å lyve — en gammel leser ser bare ikke de
nye feltene — mens en innskyving på midten ville gitt stille feil-tolkede tall.

Prisen betales i lesbarhet, og ROI-boksen er stedet den synes: indeks 8 og 9
*er* `quad[0]` og `quad[1]`, altså boksens øverste venstre hjørne, og har ligget
der siden kjerne 1.0 under navnet `quad_x0`/`quad_y0` — mens bredde og høyde
ligger på 18 og 19. Boksen er delt over tre indekser fordi alternativet var å
flytte elleve felter. Den er aksejustert (kjernen bygger `quad` av `roi_box`),
så de fire tallene er hele informasjonen; `quad[2..3]` og `quad[6..7]` er
avledede hjørner og krysser ikke broen.

### Tersklene eies av kjernen, også når klienten overstyrer dem (v0.37)

`bf_autocapture_create` tar imot `BfAutoCaptureParams`; fram til v0.36 sendte
klienten `nullptr` og fikk kjernens defaults. Fra v0.37 kan de tretten tersklene
justeres i appen (`Tuning`, issue #17) — men **defaultverdiene leses fra kjernen**
via `bf_autocapture_default_params`, ikke fra en kopi i Kotlin.

Det er med vilje: tersklene er ukalibrerte startverdier som kjernen
rekalibrerer (`min_screen_width_frac` gikk 0,90 → 0,55 i 1.1.0), og en Kotlin-kopi
ville drevet fra dem stille. Derfor lagrer `Tuning` også **bare avvik** — et felt
ingen har rørt følger kjernen ved neste versjon.

Den nye `BfAutoCaptureParams` fylles fra `bf_autocapture_default_params` *før*
klientens verdier legges over, så en parameter kjernen legger til og klienten
ennå ikke kjenner, arver sin default i stedet for å stå uinitialisert.

### Portene regnes ett sted (v0.38)

`Gates.kt` eier de ti del-portene. Fra v0.38 leses de samme dommene to steder —
av merkene på skjermen (`GateBadges`) og av `GateSummary`, som teller dem til
donasjonen — og to implementasjoner ville drevet fra hverandre uten at noe sa
fra. Da ville et merke og et tall i feilanalysen fortalt ulike historier om
samme frame, og begge sett ut som fasit.

Kjernen leverer ferdige dommer for noen av portene (`glare_ok`, `content_ok`,
`stable`) og rå måleverdier for resten. De som regnes i klienten, regnes mot
**de samme tersklene kjernen fikk** (`Tuning.effective`). `size_ok` er delt i to,
fordi skjermbredde og bullbredde er to ulike porter i tellingen.

Tellekonvensjonen — hva `frames` og `blocked` betyr, og hvorfor en avslått port
utelates — står i `android/KONTRAKT.md` §2, fordi det er backend som leser
tallene.

### Teksten på scan-skjermen er en tilstandsmaskin (v0.38)

`CaptureHint.kt`. Fram til v0.37 ble statusteksten regnet ut på nytt for hver
frame i en `when`-kjede med fire utfall, og den kunne derfor bytte tretti ganger
i sekundet. Feltmaterialet fra 2026-12-29 viser at den gjorde det: de 32 loggene
gir **233 tekstbytter** med v0.37-regelen, mot **12** med den nye. Mekanismen er
ÅP-K7 — gjenskinnsmålet svinger over og under terskelen flere ganger per scan —
og en instruks brukeren ikke rekker å lese er ikke en instruks.

Tre regler, og alle tre handler om ro: ingen tekst de første 2 sekundene (kameraet
stiller fokus og eksponering, og måleverdiene derfra beskriver kameraet, ikke
skiva), bare to mulige tekster, og minst 1 sekund før en tekst kan byttes ut.

**Bare to tekster.** Den faste instruksen dekker også avkuttet skive og for liten
skive — «la skjermen fylle rammen» er svaret på begge. Gjenskinn er det ene
unntaket, fordi rådet der er det motsatte: brukeren skal bytte vinkel, ikke flytte
seg nærmere. Gjenskinnsteksten krever et **flertall** av framene i siste sekund,
ikke et øyeblikk, nettopp fordi målet oscillerer.

Det som forsvant med dette var `status_quality` («hold kamera nærmere / bedre
lys») og `status_cut` («rygg litt»), sistnevnte bygget tidligere i samme versjon.
Begge sa noe sant om en enkelt frame; ingen av dem var rolige nok til å stå på en
skjerm brukeren sikter over.

### Tidsgrense-resultatet vises som usikkert (T1a, v0.38)

Tidsgrensen fra v0.29 ble bygget som en **måleordning** — ta bildet likevel, så
vi får vite om tersklene er for strenge — og den har siden skrevet summer i
stillhet. Felttesten 2026-12-29 målte hva det koster: av ni tidsgrense-capturer
på banen ga fire **feil sum vist som gyldig**, verst 6 treff og 52 poeng på en
skive apparatet selv viste som tom.

`ResultActivity.renderConfirm` («Kontroll av treffene nødvendig») er svaret:
måleverdien beholdes, men tallet ser ikke lenger ut som en vanlig sum. Skjermen
vises for **tidsgrense-capturer og OCR-avvik**, uavhengig av hverandre — at OCR
tilfeldigvis er enig endrer ikke hvordan bildet ble til.

To valg der det før var fire: **[Forkast]** og **[Bruk treffene]**, med fotoet og
treffene tegnet oppå. Fotoet er poenget — en ring på et hull som ikke finnes er
åpenbar på bildet og usynlig i en poengliste. OCR-presedensen ved *uenighet*
(«Lagre leste poeng», v0.27) er dermed borte: skjermens poeng vises fortsatt ved
siden av appens, men det er brukeren som avgjør, ikke en heuristikk som selv er
ukalibrert. Ved *enighet* (≤ 0,2) oppdaterer OCR fortsatt sømløst som før.

### OCR leser der poenglista står (v0.38, ÅP-U1)

Heuristikken plukket alle desimaltall i [0, 10.9] fra hele bildet. ÅP-U1 har
siden 2026-08 sagt hva svaret er når varselet blir falskt: modellér hvor på
skjermen lista står — ikke hev terskelen. Terskelen 0,2 er derfor **uendret**.

Modellen er **relativ, ikke koordinater**: apparatet tegner poenglista som en
tabell med et løpenummer til venstre for hvert poeng, og numrene går 1, 2, 3 …
uten hull. Det er den strukturen `OcrVerifier` leter etter. Faste koordinater
ville brutt sammen på første zoomvisning eller skråstilte foto; strukturen
overlever begge, og finnes den ikke, svarer avlesningen `Inconclusive` i stedet
for å gjette.

Snittraden rett under lista (`8.8 ↑` på Kongsberg MPX) faller fordi den ikke har
et løpenummer — den var den konkrete falske kilden i feltmaterialet. `S-S = 69.8`,
`Xm -14.4` og `Ym 70.7` faller på at de ligger utenfor [0, 10.9].

**To kontroller ved siden av lista:** `SUM`-feltet og antall skudd leses hver for
seg. Summen av heltallsdelene må stemme med `SUM`; gjør den ikke det, har vi lest
feil tabell eller feil rader, og da er riktig svar å ikke ha noen mening. Antallet
kommer nå fra løpenumrene og ikke fra «hvor mange tall ble funnet», som er det
som gjorde et streiftall til et «skjulte treff»-varsel.
