# Til utvikler — v0.27

---

# backend — `/health` skiller «av» fra «i stykker» (ÅP-B12 lukket, B-51)

Bakgrunnen er byttet til den EU-bundne bucketen dagen før. Det tok fire forsøk
å få secretene riktige, og `GET /health` svarte `"bilder": "r2"` gjennom alle
sammen — mens produksjonen ikke kunne skrive et eneste bilde og hver donasjon
fikk 503. Feltet sa altså «lagringen er koblet på» når det eneste den visste
var at fire strenger ikke var tomme.

## Hva som ble valgt

Punktet stilte to muligheter: la feilkonfigurasjon telle som «ikke
konfigurert», eller lage et eget felt. **Ingen av dem ble valgt.**

Det første er å behandle en feil som et fravær — nøyaktig det
`BackupKeys.resolve` gjorde hos klienten, der en 405 så ut som «ingen nøkkel
deponert» i tre versjoner. `objstore` har forbudt den formen for
opplastingsveien siden R2 ble koblet inn; å innføre den i diagnostikken ville
vært å bygge inn feilen vi allerede har betalt for. Det andre lar `bilder`
fortsette å si `"r2"` mens lagringen ikke virker, og det er selve påstanden som
var usann.

I stedet fikk feltet en **tredje verdi** — samme tredeling som `database`
allerede hadde:

| `bilder` | Betyr |
|---|---|
| `r2` | Ingenting vi kan se uten å spørre Cloudflare er galt |
| `ikke konfigurert (§6)` | **Ingen** av de fire verdiene er satt — funksjonen er av |
| `feilkonfigurert (…)` | Verdier er satt, og noe er beviselig galt |

Halvveis satte secrets er «feilkonfigurert», ikke «av», og navnene på de
manglende står i teksten. Bare et helt tomt oppsett er «av», fordi det er en
normal tilstand i utvikling.

## Hva som sjekkes

Bare det som er **alltid** feil, og alt sammen uten et nettverkskall:

- mellomrom eller linjeskift rundt en verdi — usynlig i Fly-panelet, gir
  `SignatureDoesNotMatch`, og ser ut som feil nøkkel
- `R2_ENDPOINT` som ikke er en URL, eller som har sti i seg (koden legger selv
  på `/{bucket}/{nøkkel}`, så signaturen dekker da en annen sti enn
  forespørselen)
- `R2_BUCKET` med skråstrek
- `R2_ACCESS_KEY_ID` som ikke er 32 tegn — R2 sier det selv: «Credential access
  key has length 9, should be 32»

To av de tre produksjonsfeilene fra 2026-08-18 fanges av dette. **Den tredje —
token uten EU-jurisdiksjon — gjør det ikke**, og kan ikke gjøre det: den viser
seg først når Cloudflare svarer. Det er fortsatt `tools/r2_check.py` sitt
ærend, og scriptet kjører nå de lokale sjekkene først, så det ikke bruker en
rundtur på å oppdage noe som var åpenbart.

Ingen sjekk med mulige falske positiver er tatt med. En slik sjekk ville stengt
en fungerende bucket, og det er verre enn tilstanden dette retter.

## Hva mer som endret seg

- `POST /v1/failed-analyses` avviser det feilkonfigurerte tilfellet på samme
  måte som det ukonfigurerte: **503 før kroppen leses**, og en logglinje som
  sier hvilken av dem det var. Klienten får samme svar og samme oppførsel som
  før — den kan ikke gjøre noe med hvordan serveren er satt opp, og skal ikke
  få vite det.
- `kan_brukes()` er definert som «`tilstand()` sier `r2`». To uavhengige
  sjekker på samme spørsmål var måten uenigheten mellom `/health` og mottaket
  oppsto på i utgangspunktet.
- `bucketflytt.kopier()` nekter å starte på et oppsett som umulig kan virke.
  Uten det går jobben i gang og feiler på hvert eneste objekt med et 403 som
  ikke sier hvorfor.
- `objstore.backend_name()` er **slettet**. Den hadde ingen kallere og svarte
  `"database"` — et sted bildene ikke har ligget siden kolonnen ble fjernet.

Verdiene skrives aldri ut, bare navnene: teksten går både i `/health`, som er
åpen, og i loggen, og to av de fire er hemmeligheter.

## Verifisert

- `backend\.venv\Scripts\python.exe -m pytest backend\tests -q` →
  **245 passed, 1 skipped** (den skippede er `test_migrations.py`, som bare
  kjører mot Postgres). 11 av dem er nye.
- De nye testene dekker: at et riktig oppsett gir `None`, at hver av de fem
  feilformene fanges og navngir *hvilken* variabel som er gal uten å røpe
  verdien, at feilkonfigurert R2 gir 503 og ingen rad i basen, at `/health`
  skiller feilkonfigurert fra av, og at halvveis satt ikke leses som av.
- `tools/gen_openapi.py` → `contracts/openapi.json` uendret. `/health` er
  utypet (`-> dict`), så svarets *form* står ikke i kontrakten uansett (ÅP-B10).
- Kjørt for hånd mot de fire faktiske feilformene fra 2026-08-18; utskriften er
  den som står i tabellen over.

## Ikke verifisert

- ~~Ikke deployet~~ **Deployet og lest 2026-08-19.** `Deploy backend` 32216294319
  → `success`, og `curl https://bestefar-api.fly.dev/health` svarer 200 med
  `"bilder":"r2"`. Sjekkene stenger altså ikke den bucketen vi faktisk bruker.
  **Det observasjonen ikke sier:** at det er den nye koden som svarer. Med et
  friskt oppsett svarer gammel og ny kode likt på dette feltet — forskjellen er
  bare synlig når oppsettet *er* galt. Den påstanden hviler på at deployen gikk
  gjennom, ikke på `/health`.
- Ingenting er kjørt mot ekte R2 i denne runden. Sjekkene er lokale med vilje,
  og den delen som krever et ekte kall er uendret.

## Hva som gjenstår rundt R2

ÅP-E11 steg 4 — den gamle bucketen `bestefar-scan-failures` er **ikke tømt**.
`personvernerklaring.txt` kan ikke si at bildene ligger i EU før den er det.
Det er en egen runde og en egen beslutning, og den er din.


---

# UI — v0.29: tidsgrense på auto-capture, og kalibreringsvisningen ut

## 1. Tidsgrensen

Utløser ikke gatingen innen **7 sekunder** fra første gatede frame, tas
gjeldende ramme og analysen kjøres på den. Ingen nedtelling, ingen visuell
forskjell — samme grønne «Klar!»-ramme og samme blits som en vanlig capture.

Armes ved første frame som faktisk gates, ikke i `onCreate`: da spiser verken
kameraets oppstartstid eller en tillatelsesdialog av vinduet. Portrett-frames er
allerede droppet på det punktet, så en timeout-capture er liggende som en vanlig
capture. Vinner gatingen kappløpet, avlyses nedtellingen; feiler selve capturen,
armes den på nytt så brukeren ikke mister tidsgrensen for resten av økten.

## 2. Nei, dette krevde ingen kjerneendring — og omgår ikke tilstandsmaskinen

Du ba meg avgjøre dette selv og stoppe hvis svaret var nei. Svaret er ja, det er
UI alene, og grunnen er verdt en linje:

`bf_analyze` er en **egen FFI-inngang** som tar piksler og et tidsstempel
(`core/include/bestefar/bestefar_ffi.h:62`). Den har aldri gått gjennom
`BfAutoCapture` — `takeStillAndAnalyze` kalte den direkte også før. Gatingen
avgjorde bare *når* den ble kalt. Tidsgrensen er derfor en andre utløser til
nøyaktig samme kall, ikke en vei rundt tilstandsmaskinen: `autocapture.cpp` er
urørt, ingen probe blir løyet om, og ingen terskel er rørt.

## 3. Tag-verdien: backend eier den, og jeg har ikke gjettet

`backend/KONTRAKT.md` §3 er tydelig: «`tag`-enumet er vårt (`models/base.py`,
`FailedTag`). En ukjent verdi gir 422 fra FastAPI-valideringen.» Meldt som
**issue #11**, label `backend`. Ingenting nytt sendes før de har svart.

**Merk at begge de nærliggende snarveiene svikter stille**, som er grunnen til
at jeg ikke tok noen av dem:

- En gjettet `tag`-verdi gir 422. 422 er ikke `retryable`, så køelementet
  droppes — og det ville rammet nøyaktig de donasjonene dette handler om.
- Et ekstra multipart-felt er verre: ukjente skjemafelt ignoreres, serveren
  svarer 201, og feltet forsvinner uten at noen part ser en feil.

I mellomtiden skriver klienten `capture_trigger` ∈ {`auto`, `timeout`} i
sidecar-fila på disk (klientens eget filformat), slik at køen bærer
opplysningen den dagen feltet er avtalt. At det **ikke** krysser grensa står
eksplisitt i `android/KONTRAKT.md` §2 og i en kommentar på selve sendestedet.

**Én ting jeg vil ha ditt syn på, og som ligger i issuet:** du skrev «ny
tag-verdi». Jeg har foreslått et eget felt i stedet, fordi `tag` svarer på *hva
donasjonen viser* (`ocr_match`/`ocr_mismatch`/`rejected`) mens timeout svarer på
*hvordan bildet ble tatt*. De er ortogonale — en timeout-capture kan ende som
hvilken som helst av de tre. En enkelt `timeout`-verdi ville overskrevet
OCR-utfallet, og skal begge bevares blir det `timeout_ocr_match`,
`timeout_ocr_mismatch`, `timeout_rejected`. Backend står fritt til å velge; jeg
bygger mot det som lander.

## 4. Kalibreringsvisningen er fjernet

`debugText` er ute av `activity_capture.xml`. Verdiene logges fortsatt per frame
til logcat (tag `BestefarCapture`, linjene som starter med `probe roi=`), så
ingenting er tapt for feilsøking — det var visningen over kamerabildet som ikke
hørte hjemme i en app folk bruker.

## Verifisert

- `.\gradlew assembleDebug` → **BUILD SUCCESSFUL**, kjørt i denne økten.
- Timeout-stien er **ikke kjørt på enhet**. Se under.

## Ikke verifisert — dette må du teste

- **Selve timeout-capturen er ikke sett virke.** Den enkleste prøven: åpne Scan
  og pek telefonen på noe som *ikke* utløser gatingen (en vegg, et papirark) og
  la den ligge. Etter 7 sekunder skal det komme grønn ramme, blits og en
  resultatskjerm — mest sannsynlig en avvisning, og det er riktig utfall.
- **Den interessante prøven er skjermbildet av en skive**, det som aldri utløste
  capture. Går den nå gjennom analysen og gir poeng, er det svaret ÅP-K1 har
  ventet på — si fra, for da er tersklene beviselig for strenge.
- **7 sekunder er valgt, ikke målt.** Kjennes det langt eller kort på banen, er
  tallet ett tegn å endre (`CaptureActivity.CAPTURE_TIMEOUT_MS`). Det hører
  hjemme i samme kalibrering som tersklene.

## Det tidsgrensen ikke fikser

Den fjerner falske negative fra å være usynlige. Den gjør **ingenting** med
falske positive — vitrineskapet utløser fortsatt gatingen innen 7 sekunder, og
ser i basen ut som en helt vanlig capture. Det er fortsatt ÅP-K1, og det er
fortsatt kjernens.



---

# UI — to rettelser før overlevering (v0.30)

## 1. Tidsgrensen: 7 → 8 sekunder

`CaptureActivity.CAPTURE_TIMEOUT_MS`. Begrunnelsen i KDoc-en er oppdatert til å
si at 7 s ble verifisert for kort på enhet 2026-08-21, ikke bare at tallet er
valgt. Tallet er fulgt opp i dokumentene som beskriver **nåtilstanden**:
`docs/flytskjema.md` og ÅP-K1.

**`android/CHANGELOG.md` er derimot rullet tilbake til å si 7 for v0.29**, og de
to rettelsene er ført som en egen v0.30-seksjon. v0.29 *ble* sendt ut med 7
sekunder og med speilvendingen inne — den APK-en ligger i `dist\`. En
endringslogg som skriver om hva en utsendt versjon inneholdt, er ikke lenger en
endringslogg. Samme grunn til at seksjonen over i denne fila fortsatt sier 7:
`til_utvikler` er historikk, ikke nåtilstand.

## 2. Speilvendt skivevisning — feilen lå i rendereren, ikke i dataene

Du ba meg avgjøre *først* om det var opptegningen eller koordinatene. Det var
opptegningen, og her er prøven.

**Konvensjonen er ikke dokumentert noe sted.** `bestefar_ffi.h:39` sier i sin
helhet `double theta; /* radianer */`. Det kunne altså ikke leses — bare måles.

Jeg kjørte `bestefar_cli Testsett/C1.jpg`, som gir `x, y` (originalbildets
koordinater), `r_rel` og `theta` per treff, og løste med minste kvadrat for
senter og skala med begge fortegn:

| Antatt konvensjon | RMS | k (px per ringsteg) |
|---|---|---|
| y **nedover** (bildekoordinater) | **1,2 px** | **91,9** |
| y oppover (matematisk) | 70,5 px | 58,4 |

Kalibrert `delta_px` for bildet var 94,0. Bare den første stemmer, og den
stemmer godt.

Så `theta = atan2(y_px − cy, x_px − cx)` — samme koordinatsystem som `x_px,
y_px`, som headeren allerede kaller «i inputbildets koordinater». Det er også
nøyaktig hva `scoring.cpp:13` gjør. **Dataene er riktige og internt
konsistente.**

Feilen sto i `Views.kt`, og den hadde til og med skrevet seg selv ned:
KDoc-en sa «theta-konvensjon **antatt** matematisk (x=r·cosθ, y opp)», og
opptegningen speilvendte y for å passe til antakelsen. Siden skjermens y også
peker nedover, er riktig avbildning ren identitet — begge aksene skal ha pluss.
Én linje: `cy - …` → `cy + …`.

**Ingen kjerneendring, og ingenting kompensert i UI.** Hadde jeg snudd fortegnet
her *og* kjernen hadde vært gal, ville bildet blitt riktig og dataene forblitt
feil — og de dataene går til backend som forskningsmateriale.

### Jeg sjekket om samme antakelse fantes andre steder

`Stats.kt` bruker også `cos(theta)`/`sin(theta)`, men er **upåvirket**:
`biasAndSpread` bruker bare vektorens *lengde*, og `biasVector` konsumeres kun
av `similarBias`, som regner differanse og lengder. Speiles begge vektorene
likt, endres ingen av delene. `ResultActivity`s duplikatsjekk regner avstand
mellom to treff og er også fortegns-invariant.

Speilingen var altså isolert til `TargetView` alene.

### Meldt videre: issue #12 (`kjerne`)

Kjernen gjør det riktige, men kontrakten sier ikke hva den gjør, og det er
årsaken til at feilen kunne oppstå. Bedt om én linje i `bestefar_ffi.h` med
konvensjonen skrevet ut. Verdt det fordi feilen er av den snille sorten å se
på: en klient som gjetter matematisk konvensjon får riktig radius, riktig
spredning og riktig gruppestørrelse — bare speilvendt. Det er ingen feilmelding
å lete etter, og den sto i tre versjoner. `theta` går nå også til backend som
forskningsdata, så det er én konsument til som skal tolke den.

## Verifisert

- `.\gradlew assembleDebug` → **BUILD SUCCESSFUL**, kjørt i denne økten.
- Fortegnskonvensjonen: målt mot `Testsett/C1.jpg` som over, ikke antatt.

## Ikke verifisert

- **Skivevisningen er ikke sett på enhet etter rettingen.** Prøven er et treff
  du vet ligger høyt: det skal nå tegnes høyt. Det er verdt ett blikk før
  overlevering, siden det er den ene endringen som er rent visuell.
- 8 sekunder er fortsatt valgt, ikke målt — men nå justert på en observasjon.


---

# backend — issue #11 og #14 besvart, og en sovende feil i utsendingen

## 1. `capture_trigger` som eget felt (issue #11, B-53)

UI-vurderingen holder, og den er nå bygget slik: `capture_trigger` ∈
{`auto`, `timeout`}, valgfritt multipart-felt ved siden av `tag`.

Begrunnelsen er ført i `BESLUTNINGER.md` B-53 så den ikke må gjenoppdages:
`tag` svarer på hva donasjonen *viser*, `capture_trigger` på hvordan bildet ble
*tatt*. En timeout-capture kan ende som hvilken som helst av de tre taggene, så
en `timeout`-verdi i `tag` ville overskrevet OCR-utfallet — og skulle begge
bevares, måtte enumet dobles for hver nye capture-årsak.

**Ett sted valgte jeg annerledes enn forslaget:** feltet har ingen default.
Utelates det, lagres `NULL`, og **`NULL` betyr «klienten sa det ikke» — ikke
`auto`**. Grunnen er v0.29-vinduet: der finnes timeout-capture i klienten, men
feltet ble bevisst ikke sendt. En default på `auto` ville stemplet nettopp de
donasjonene som gatede, og det er disse radene ÅP-K1 skal måles på. Ingen
backfill, av samme grunn — det finnes ikke en riktig verdi å fylle inn.

**Enumet er vårt, med den konsekvensen dere allerede kjenner fra `tag`:** en
ukjent verdi gir 422, og 422 er ikke `retryable`. Nye verdier rulles derfor ut
på serveren *før* klienten sender dem. Det står i `models/base.py` ved siden av
enumet, der noen kommer til å legge til den neste.

Klar til å kobles på. Feltnavnet er `capture_trigger` i multiparten, samme navn
som i sidecar-fila deres.

## 2. «Hvem er jeg i dette laget» (issue #14, B-54)

**To felt, fordi det er to spørsmål** — ett av dem alene løser ikke begge:

| Felt | Hvor | Svarer på |
|---|---|---|
| `my_role` | **alle** lagsvar, også `GET /v1/teams` og `/near` | `"leader"` \| `"member"` \| `null` |
| `members[].public_id` | `GET /v1/teams/{id}` | hvilket element som er meg |

`my_role` ligger med vilje også på **listesvaret**, der `members[]` ikke er med
— dere nevnte at listeskjermen ellers må hente detaljer for å vite hva den skal
tilby. `null` er et normalt svar i `/near`, der lag man står utenfor vises.

**`public_id` og ikke et ekko av `user_id`**, som var deres foretrukne form:
`public_id` er den dere allerede har fra innloggingssvaret, og det er formen
venne-modellen skal bruke (ÅP-U31, «unik per `public_id`»). Bygger dere
gjenkjenningen på den nå, står den seg gjennom steg 4.

**`members[].user_id` står fortsatt, og skal fortsatt brukes til kallene.**
`DELETE …/members/{id}`, `POST …/leaders/{id}` og `candidate_id` i avstemningen
tar imot den interne ID-en. Å bytte `members[]` alene ville gjort lista
ubrukelig som kilde til nettopp de kallene. Hele flaten skal over på
`public_id`, men det er én endring i samme runde som venne-modellen — ikke seks
små — og den varsles.

**Kort sagt:** gjenkjenning på `public_id`, gating på `my_role`, kall med
`user_id`. `has_leader` skal ikke lenger brukes til gating; den sier bare at
laget *har* en leder.

## 3. En sovende feil i `mailer.py`, rettet

`msg["To"]` i SMTP-grenen var hardkodet til utviklerinnboksen, uansett
mottaker. `send_message` tar konvolutt-adressen fra To-hodet, så
innloggingskoder og lag-invitasjoner ville gått til utvikleren i stedet for
brukeren. Resend-grenen ble rettet da `to` ble innført; denne ble stående.

Produksjonen bruker Resend, så feilen har aldri truffet noen — den ville våknet
den dagen SMTP ble tatt i bruk, og da på innloggingskoder.

Ny `tests/test_mailer.py` kjører **begge** leverandørgrenene mot det samme
kravet. Testen er verifisert som en ekte port, ikke bare grønn: jeg satte den
gamle linjen tilbake og så den feile.

## Verifisert

- `backend\.venv\Scripts\python.exe -m pytest backend\tests -q` → se
  commit-meldingen for tallet. 11 nye tester.
- `upgrade head → downgrade base → upgrade head` mot fersk SQLite, siden CI
  ellers prøver downgrade-veien først (mot Postgres).
- `contracts/openapi.json` regenerert i samme commit — `capture_trigger` er i
  multipart-skjemaet.

## Ikke verifisert

- **Ingen ekte donasjon med `capture_trigger` er sett**, og ingen klient sender
  feltet ennå. At det tas imot er testet; at det kommer inn, er det ikke.
- **`my_role` er ikke sett fra klienten.** Testene dekker leder, medlem og
  ikke-medlem, men ingen har tegnet en lagside på svaret.

---

# backend — invitasjonslenken: hvor «item not found» faktisk kom fra (B-55)

## Diagnosen

Feilen var ikke i noen av de tre delene vi mistenkte. Kjeden, sporet med et
**oppdiktet** token:

```
$ curl -sI https://bestefar-api.fly.dev/i/etTokenSomIkkeFinnes
HTTP/1.1 302 Found
location: https://play.google.com/store/apps/details?id=no.bestefar.app&invite=...

$ curl -sI "https://play.google.com/store/apps/details?id=no.bestefar.app"
404
```

«item not found» kommer fra **Google Play**, fordi appen ikke er publisert
(ÅP-E8). At et token som umulig kan finnes ga nøyaktig samme 302, er beviset
for at feilen ikke er tilstandsavhengig: `/i/{token}` leser aldri tokenet og
rører aldri databasen. Det er tilsiktet — §4 sier at svaret skal være likt for
gyldig og ugyldig token — og det er også derfor den var lik før og etter
innlogging.

**Invitasjonen ble lagret.** `routers/teams.py:225–248` legger raden inn *før*
utsendingen og committer etterpå i begge grener, så en e-post som kom fram
betyr en rad med `delivery_status = sent`. Merk at dette er utledet fra koden,
ikke observert i basen — en `select` mot produksjon står igjen som det som
faktisk ville sett raden.

## Den feilen som ville overlevd publisering

Selv med appen installert åpnes lenken i nettleseren og går videre til
butikken. Tre ting manglet, og de har hver sin eier:

| | Eier | Status |
|---|---|---|
| `/.well-known/assetlinks.json` (var 404) | backend | **gjort, B-55** |
| `VIEW`/`BROWSABLE` intent-filter for domenet | UI | issue #15 |
| En kaller for `POST /v1/teams/join` | UI | issue #15 |

Den siste er verdt å merke seg: endepunktet finnes, virker og er dokumentert —
og har aldri hatt en kaller. Klienten kan *sende* invitasjoner, men har ingen
vei fra et token til medlemskap.

## Om fila

Bygges av konfigurasjonen i stedet for å ligge statisk i repoet, fordi flere
avtrykk er normalen: release, debug, og **Play sitt eget signeringsavtrykk hvis
Play App Signing er på**. I det siste tilfellet er avtrykket vi har nå bare
opplastingsnøkkelen, og lenkene ville sluttet å virke i det øyeblikket appen
kom i butikken — en feil som først viser seg hos brukerne.
`ANDROID_CERT_FINGERPRINTS` retter det med én `flyctl secrets set`, uten
utrulling.

Avtrykket står som **standardverdi i koden**, ikke som en påkrevd secret: et
sertifikatavtrykk er offentlig av natur (hele poenget med fila er at Google
skal kunne lese den), mens en tom standardverdi ville gitt en fil som
verifiserer for ingen — uten at noe feiler hos oss.

## Debug-bygg trenger noe eget

`autoVerify` bruker signeringssertifikatet til **det installerte bygget**, så et
debug-bygg verifiserer ikke mot release-avtrykket. Det feiler stille: lenken
åpner nettleseren, uten feilmelding. Enten testes det på release-APK, eller så
legges debug-avtrykket inn ved siden av. Status på enheten:
`adb shell pm get-app-links no.bestefar.app`.

## Verifisert

- `pytest backend\tests -q` → **261 passed, 1 skipped**. 3 nye tester, som
  dekker Googles formkrav: toppnivå som liste, riktig `relation`,
  `Content-Type: application/json`, ingen innlogging, og at flere avtrykk kan
  settes.
- `contracts/openapi.json` uendret — ruta er `include_in_schema=False`, som
  `/i/{token}`.

## Ikke verifisert

- **Ingen App Links-verifisering er kjørt.** Fila har riktig form, men at
  Google faktisk godtar den for dette domenet, viser seg først når klienten har
  et `autoVerify`-filter og en APK er installert. Til da er dette en fil som
  ser riktig ut.
- **Ikke lest utenfra i produksjon** før denne runden er utrullet.

---

# kjerne — 1.1.0: støy-vern i treffdeteksjonen, innholdsport i auto-capture, robusthetsmatrise

Runden hadde to mål: identifisere skudd riktig (med
robusthet mot vinkel/gjenskinn), og få auto-capture til å utløse oftere på
ekte skjermer og sjeldnere på tilfeldig bakgrunn. Ingen nye bilder fantes, så
alt er målt mot `Testsett/` + syntetiske perturbasjoner og negativer.

## 1. Kjernen kunne rapportere 140 treff med status OK

`Testsett/T9.jpg` (bevegelsesuskarpt) ga **140 treff, sum 900, OK** fra
C++-kjernen; Python avviste samme bilde — på flaks i subsample-lotteriet,
ikke på vern. Målingen som avgjorde: per-topp-styrke i stemmekartet skiller
IKKE støy fra ekte markører (0,63–1,40 mot 0,72–2,44 × marker_r), men
*antallet* kandidater gjør (3–10 på gyldige bilder, 200 på T9). Ny gate i
begge implementasjoner: > 40 kandidater eller > 24 treff →
`REJECTED_INVALID_TARGET`. En serie er maks 20 skudd; flere «treff» er per
definisjon støy. Eneste endrede verdikt i Testsett: T9. Dette lukker den
groveste delen av ÅP-U14 (fantomklassen); dedup av dobbeltmerker står igjen
og venter på donasjonsmateriale.

## 2. Robusthet: målt, forbedret der målingen holdt, og ærlig om resten

Nytt verktøy `_probe_robustness_cpp.py` kjører C-settet gjennom 15
perturbasjoner (vipp, rotasjon, skala, gjenskinn, lysgradient, gamma,
defokus) mot fasiten: **113/150**, der rotasjon og gamma 1,6 er 10/10 og
nesten alle avvik er trygge avvisninger, ikke gale summer. Én målbar
fantomkilde ble funnet og fjernet: overlapp-passets NCC-template er ikke
diskriminerende under marker_r ≈ 24 px (falske 0,28–0,50 mot ekte 0,47 ved
39 px) og bidro kun med +1-fantomtreff på små skiver — passet hoppes nå
over der (`hit_overlap_min_marker_px`), og halv-skala-kolonnen gikk fra
4/10 til 7/10. Tre forsøk på å
heve tallet (beste-iterat-fallback, adaptivt sporingsbånd, delta-kontinuitet)
ble **forkastet etter måling** — de konverterte trygge avvisninger til
feilsummer (verst: 23 treff sum 118 mot fasit 3/25). Detaljer og tall i
`core/ARCHITECTURE.md`, «Robusthetsrunden 2026-11-11». Begge oraklene står
på 10/10.

## 3. Auto-capture: begge feilretningene fra ÅP-K1 har nå en målt forklaring

- **Skjermfoto som aldri utløste:** `min_screen_width_frac = 0,90` avviste
  7 av 10 C-bilder som analysen scorer perfekt. Nå 0,55; bull-kravet 0,10 →
  0,07. Alle 44 ekte apparatskjermer i Testsett passerer nå gatene, unntatt
  tre mørke/små randtilfeller som faller til 8-sekunders-grensen.
- **Vitrineskapet:** kvalitetsgatene passerte alt (kval=1 på samtlige 56
  Testsett-bilder OG alle negativer) — ingenting så på innhold. Ny
  innholdsport `ring_evidence`/`content_ok`: konsentriske ringavvik rundt
  bull-kandidaten, krav ≥ 2 (UKALIBRERT). Av 9 konstruerte negativer er det
  bare den syntetiske vitrineskap-mocken som fortsatt passerer alt — porten
  krymper klassen, den lukker den ikke. Feltkalibreringen i ÅP-K1 står.

## 4. Kontrakt og versjon

`BfFrameProbe` += `ring_evidence`, `content_ok`; `BfAutoCaptureParams` +=
`min_ring_evidence` — begge bakerst, broen kompilerer uendret og
`should_capture` tar hensyn til porten uten klientendring. `bf_version()` →
**1.1.0**. `BF_MAX_HITS`-trunkeringen kan ikke lenger inntreffe (24 < 32).
Issue med label `ui` opprettes for å eksponere de nye feltene i
debug-overlayet.

## Verifisert

- `verify_cset_cpp.py` → 10/10, `verify_cset.py` → 10/10 (kjørt 2026-11-11
  etter siste endring).
- `bestefar_cli Testsett/T9.jpg` → `REJECTED_INVALID_TARGET`.
- Full Testsett-sweep: ingen andre verdikt endret seg.
- Probe-sweep over Testsett + 9 negativer: tall i `core/ARCHITECTURE.md`.

## Ikke verifisert

- NDK-bygget (`gradlew assembleDebug`) — UI-instansens kjøring avgjør; ingen
  nye filer eller CMake-endringer, kun eksisterende kilder.
- Innholdsporten mot ekte vitrineskap/bane — mocken er min egen.

## Etterslep 2026-11-12: kutt-porten (T-settets feilmodus)

Eier meldte at T-settet scoret galt, trolig pga. manglende bezel på en
kant. Panel-fasiten ble lest fra fotoene og bekrefter det (avlesningene
ligger i `hits_truth_tset.txt` — **vennligst verifiser dem**, de er lest av
kjerne-instansen og ikke av eier): alle gale/avviste T-resultater (T2
avvist; T4 7 treff/sum 63 mot fasit 9/82; T6 sum 55 mot 54) er foto der
skjermen kuttes av framekanten, mens begge helt innrammede (T7 10/86, T8
7/66) scorer riktig.

Nytt probefelt `edge_cut` (skjermblobben berører framekanten = bezel
mangler) inngår nå i `quality_ok`, med param `block_edge_cut` (default på).
`coverage` kunne ikke se dette — en klippet blob gir en klippet boks, og
T2 målte dek=0,98. Prisen: også stramt-men-komplett innrammede foto
blokkeres (20 av 56 Testsett-bilder trigger nå, mot 52 uten porten) — i
live bruk betyr det «rygg litt til hele skjermen er inne», som er riktig
UX når alternativet er en capture som kan gi gal sum. Issue #16 (ui) er
oppdatert: `edge_cut` og `block_edge_cut` bør også inn i debug-overlayet.

Verifisert: begge orakler fortsatt 10/10 (analysen er urørt — dette er
ren probe-endring); full probe-sweep over Testsett før/etter.

## Etterslep 2026-11-13: kutt-porten v2 (eiers ratio-forslag), og attribusjonen korrigert

Takk for verifiseringen av panel-fasiten og det skjulte T4-treffet. Det
endret bildet: med detekterbart mål 8/73 mangler kjernen ETT treff i
10,x-klyngen på T4 — det er C3-klassens overlappproblem, ikke kuttet. T6
(+1 poeng) er presisjon. Det kausalt sikre kutt-tilfellet er T2, der selve
ringområdet går ut av bildet (derav NO_RINGS). v1-portens «alle gale var
kuttede foto» var korrelasjon; det står nå rettet i `core/ARCHITECTURE.md`
og `hits_truth_tset.txt`.

Ratio-forslaget ditt er implementert som kutt-port v2: bullkanten er
7-ringen, 1-ringen ligger på 10δ = 3,51·bull-radius (fast geometri), og
`edge_cut` settes når den sirkelen går utenfor framen. Skarpere begrunnelse
enn v1: en markør nær 1-ringen kan da ligge HELT utenfor fotoet — et
manglende treff uten feilmelding. Målt: **alle 10 C-bildene trigger igjen**
(tape/gjenskinn/stram innramming blokkerer ikke lenger), T2 forblir
blokkert (klarering 2,60·r_bull mot C2s 3,62), og reinsdyr-/mørkflatene
blokkeres som sidegevinst. 26 av 56 Testsett-bilder trigger, deriblant
samtlige fasit-verifisert korrekte. Skjermratio-ideen (bezel-rektangelets
kjente sideforhold) er IKKE implementert — den er svak som live-gate
(perspektiv forkorter ratioen), men god som crop-sanity i analysen; notert
som mulig neste steg i robusthetsarbeidet.

Testmodus-spørsmålet er svart i chat (kort: ja, og alt kjernen må bidra
med finnes allerede — hvert gate-felt krysser FFI per frame; resten er
UI + logging).

## Etterslep 2026-11-14: belysningsflaggene målt (alle negative), T-settet er andre oracle

Tre normaliseringsforsøk mot gradlight-/gamma-kolonnene i matrisen, bak
flagg (default av), målt hver for seg: radiell detrend, persentil-referanse
for toppterskelen, og ditt forslag om histogramstrekk begrenset til målet.
**Ingen av dem leverte**: målkolonnene sto stille eller falt, alle tre
produserte nye feilsummer andre steder, og to av dem felte T5 (kravbilde,
44/45). Tallene står i `core/ARCHITECTURE.md` («Belysningsflaggene
2026-11-14»). Flaggene er beholdt, default av, slik at de kan re-evalueres
billig mot EKTE feltfoto fra testmodusen (issue #17) — matrisen er
syntetisk, og det er mulig ekte banebelysning oppfører seg annerledes.

To varige biefunn fra runden:

1. **`verify_tset_cpp.py`** — T-settet er nå andre oracle (din verifiserte
   panel-fasit): 5 kravbilder (T1/T3/T5/T7/T8) som må bestå, 3 strekkmål
   (T2 kuttet, T4 skjult treff → detekterbart mål 8/73, T6 +1 presisjon).
   Kjør den sammen med verify_cset_cpp.py.
2. **C++-porten har alltid treffdetektert på et σ=1,5-blurret bilde** —
   pre-bluren i kalibreringen delte buffer med kallerens gråbilde
   (sideeffekt; Python gjør det ikke). Oppdaget da en «opprydding» felte
   C9. Frosset som bevisst avvik med kommentar i koden og oppføring under
   «Numerikk-avvik» i `core/ARCHITECTURE.md`.

---

# UI — v0.37: gatene er avlesbare på banen (issue #16 + #17)

Begge issuene er med. #17 viste seg ikke å være omfattende når #16 først var
gjort: de deler samme JNI-endring, så å dele dem i to versjoner ville betydd å
røre broen to ganger uten å vinne noe.

## 1. De tre nye probefeltene (#16)

`ring_evidence`, `content_ok` og `edge_cut` ligger bakerst i probe-arrayen, som
går fra 15 til 18 verdier. **Indeksene 0–14 er urørt** — nye felter legges
bakerst, aldri inn på midten, for da ville en usynkronisert halvdel lest
feil-tolkede tall i stedet for bare å mangle de nye.

De er også med i logcat-linja per frame nå, uavhengig av testmodus.

## 2. Testmodus (#17)

Slås på i Utvikler-menyen, av som standard, leses én gang når Scan åpnes.

**Tretten merker**, ett per gate, hver med måltall, terskel og verdikt
(«skarphet 120 >= 40»). Det er avstanden til terskelen som skiller «så vidt
utenfor» fra «aldri i nærheten», og uten tallet svarer merket bare «nei».

Tre ting merkene gjør for å ikke lyve om hva som ble målt:

- **Uten skjermblob er ingenting målt.** `bf_autocapture_feed` returnerer tidlig
  og lar resten stå på null. Merkene er da grå med «-». Et rødt «skarphet 0»
  ville pekt på fokus når årsaken er at skjermen ikke ble funnet.
- **`edge_cut` har motsatt fortegn** av de andre: `true` er det dårlige
  utfallet. Merket går grønt når porten slipper gjennom.
- **En avslått port merkes «av».** `min_ring_evidence = 0` gjør innholdsporten
  til en gate som alltid passerer, og «ring 0 >= 0 OK» ville sett ut som en
  kontroll som faktisk ble utført.

`quality_ok` vises som eget merke i tillegg til de seks del-gatene under den.
Kjernen leverer ikke egne verdikter for skarphet, de to eksponeringsgrensene og
dekning, så de regnes i klienten — mot *de samme tersklene kjernen fikk*. Da er
kjernens samledom det som gjør et eventuelt avvik synlig i stedet for skjult.

**CSV-en er den delen som kutter feltkostnaden.** Én rad per frame med samtlige
måleverdier, og tersklene som gjaldt i filhodet. Én økt gir dermed materiale til
å evaluere enhver terskelkombinasjon offline. Verdiktkolonnene er kjernens
dommer med de tersklene; en replay regner sine egne fra måleverdiene.

Loggen er måletall — ingen piksler, ingen posisjon, ingenting om brukeren.

## 3. Tersklene kan endres uten nytt bygg

Alle tretten i `BfAutoCaptureParams`. Du har ikke PC på banen, og uten dette
ville hver kombinasjon krevd et nytt bygg.

**Tomt felt = kjernens verdi, ikke 0.** Defaultverdien står som *hint*, ikke som
tekst: et forhåndsutfylt felt ville blitt lagret som en overstyring lik
defaulten, og da hadde feltet sluttet å følge kjernen uten at noen endret noe.
Bare avvik lagres, av samme grunn — `min_screen_width_frac` gikk 0,90 → 0,55 i
1.1.0, og den slags skal slå gjennom på felter ingen har rørt.

Et ugyldig eller halvskrevet tall faller tilbake på kjernens verdi; å lese det
som 0 ville slått av en port i stillhet.

Defaultene leses fra kjernen (`bf_autocapture_default_params`), ikke fra en kopi
i Kotlin. En kopi ville drevet fra kjernens egne verdier, og da ville badgen
«120 >= 40» vist en terskel som ikke er den som gjelder.

## 4. Deling fra telefonen

`FileProvider` med én sti: `probelog/`. Katalogen over inneholder også
`captures/` med sidecarene, og en bredere sti ville gjort dem delbare med.

Deler **alle** loggene, ikke den nyeste: én fil per scan-skjerm, og du skal
ikke stå på banen og gjette hvilken som var runden som betydde noe. Det ligger
også et «Slett probe-logger» der, siden en time med logging er ~8 MB.

## 5. Hvorfor DevTools og ikke `BuildConfig.DEBUG`

Appen finnes bare som ett signert release-bygg. En debug-gate ville gjort hele
funksjonen utilgjengelig på den ene telefonen den trengs på.

Dette er samme verktøy som `debugText`, som ble fjernet i v0.29 fordi det sto på
i produksjon. **Feilen var mangelen på bryter, ikke verktøyet.**

Tersklene og testmodus er unntatt sikkerhetskopien: en kalibrering hører til
telefonen den ble målt på, og kom tersklene med en gjenoppretting ville en annen
telefon fått endret capture-oppførsel uten at noe sa fra — symptomet ville vært
«scan virker ikke», ikke «en innstilling ble byttet».

## Verifisert

- `assembleDebug` og `assembleRelease` grønne (inkl. `lintVitalRelease`).
- `libbestefar_jni.so` i APK-en inneholder `Java_…_nativeAutoCaptureDefaults` og
  `Java_…_nativeAutoCaptureCreate` (llvm-nm mot den pakkede .so-en). JNI
  resolver på navn ved første kall, så et manglende symbol ville vært en
  `UnsatisfiedLinkError` i felt og ikke en byggfeil.
- `FileProvider` står i den pakkede manifesten med autoritet
  `no.bestefar.app.files` — samme streng som `ProbeLog.share` bygger.
- APK-en er signert med samme sertifikat som v0.36
  (SHA-256 `1e8a8c26…5615`), og `versionCode` 37 > 36. Den oppdaterer rent.

## Ikke verifisert — dette må du teste

**Ingenting er kjørt på telefon.** Ingen enhet var tilkoblet. Fire ting kan
feile stille og bør sjekkes med vilje før du reiser på banen:

1. At merkene faktisk tegnes og skifter farge (pek på en skive, så på veggen).
2. At CSV-en får rader — «logg: N rader» nederst i merkekolonnen teller opp.
   Står den på 0 mens merkene oppdateres, er det fila som ikke lot seg åpne.
3. At delingen finner en mottaker som godtar `text/csv`. Gjør den ikke det,
   ligger filene fortsatt i `Android/data/no.bestefar.app/files/probelog/`.
4. At en endret terskel faktisk endrer oppførselen — sett `min_sharpness` til
   9999 og se at KNIPS aldri går grønn. Det er den ene testen som beviser at
   verdiene når kjernen og ikke bare vises i merkene.

Issue #16 og #17 er **ikke lukket** — de lukkes med commiten etter at du har
bekreftet på telefonen.

---

# BACKEND — CI grønn igjen på `main` (issue #18)

Lukket i `20f6620`. Kjøring `52982917655`: alle tre jobbene ✓. Fullt svar ligger
som kommentar på issuet; dette er kortversjonen.

## Hva det var

Din diagnose stemte, og den er nå bekreftet og ikke bare antatt: `backend\.venv`
hadde fastapi 0.141.1, og drift-sjekken svarte «i takt med koden» **før**
oppgraderingen. Etter at venv-en ble løftet til versjonene CI faktisk
installerte (fastapi 0.170.8, pydantic 2.14.4, starlette 1.11.2) feilet samme
sjekk lokalt, med nøyaktig ett avvik: `"format": "binary"` lagt til på
`image`-feltet i multipart-skjemaet til `POST /v1/failed-analyses`.

Feltet var allerede `type: string` med `contentMediaType:
application/octet-stream`. OpenAPI 3.1 regner `format` som en merknad uten
betydning for validering, og **opplastingen er uendret** — samme feltnavn, samme
innhold på tråden. Klienten trenger ikke gjøre noe.

## Det du ikke hadde bedt om, men som hørte med

Drift-sjekken står **før** `pytest` i jobben. Da den feilet, rakk testene aldri
å kjøre under de nye versjonene — og oppgraderingen tar også sqlalchemy
2.0 → 2.1, pytest 8 → 9 og alembic 1.13 → 1.20. En ren regenerering kunne altså
gjort kontrakt-steget grønt og etterlatt CI rød på neste steg, og da hadde du
fått samme blokkering tilbake med en ny forklaring. Derfor kjørte jeg hele
suiten lokalt før commit: 261 passed, 1 skipped på SQLite. Postgres-løpet er
grønt i kjøringen.

## Punkt 2 i issuet — øvre grenser

Svaret er at noe må gjøres, og at retningen er **lockfil** framfor øvre grenser.
Det er meldt som **ÅP-B15** og ikke satt i verk, med vilje: å endre
avhengighetsstrategien i samme runde som en CI-fiks er å risikere den fiksen.

Du fant én side av det. Den andre er verre: `Dockerfile` installerer samme vei,
så produksjonsimaget får det som var nyest da imaget ble bygget, og vi kan i dag
ikke si hvilke versjoner som kjører i Fly. Drift-sjekken er en
arbeidsflytkostnad; den her kan gjøre skade.

To ting må avgjøres med vilje først, og begge er dine: en lockfil må lages i
Linux-miljøet (`psycopg[binary]` og `cryptography` er plattformavhengige hjul,
så min Windows-venv kan ikke lage den), og det må finnes en navngitt rutine som
løfter låsen — ellers byttes en synlig irritasjon mot et usynlig etterslep.

Mellomløsning hvis det drøyer: la CI kjøre drift-sjekken ukentlig på `main`
(`schedule:`), så en oppstrøms-endring viser seg som sin egen røde kjøring i
stedet for å feste seg til neste commit.

## Punkt 3 — diffen i loggen finnes allerede

`gen_openapi.py` skriver 120 linjer unified diff og sender den som
`::error`-annotasjon. Linja du så (`--- contracts/openapi.json (innsjekket)`)
**er** diffens første linje. Utdraget var der; det er bare jobbloggen som svarer
403 anonymt mens annotasjonen er åpen. `gh run view <id>` viser dem direkte.

## To ting du bør vite

1. **En dokumentasjonsendring utløste en produksjonsutrulling.** Commiten rørte
   `backend/CHANGELOG.md`, og `deploy-backend.yml` trigger på `backend/**`.
   Utrullingen (`52982917722`) er grønn og ufarlig — `app/` er bit for bit
   uendret, og jobben er gated bak `needs: test` — men stifilteret burde trolig
   snevres inn til kode. Jeg har ikke rørt det i denne runden; si fra om du vil
   ha det som eget issue.
2. **To varsler notert, ingen av dem handling nå:** starlette sier at `httpx`
   med `TestClient` er avviklet til fordel for `httpx2`, og anyios pytest-plugin
   bruker et navn som ryker i pytest 10.

## Denne seksjonen er med vilje ikke committet

`til_utvikler_v027.md` hadde UI-instansens v0.37-notat liggende ucommittet da
jeg skrev dette. `git commit <sti>` committer arbeidstreets innhold, så å ta med
fila ville dratt hele deres runde inn i min backend-commit — nøyaktig fella i
rot-`CLAUDE.md` §7.1. UI-instansen committer fila med sin runde, og får denne
seksjonen med på kjøpet. Backend-innholdet mitt ligger uansett pushet i
`backend/CHANGELOG.md`, `AAPNE_PUNKTER.md` og issue-kommentaren.

---

# UI — tillegg: v0.38 etter banerunden (issue #17 + #16)

v0.37 er committet slik den sto på telefonen din, og `android/CHANGELOG.md` er
rettet: seksjonen som sa «ingenting er kjørt på telefon» sier nå hva runden
faktisk viste på banen 2026-12-29. Tre av de fire tingene som kunne feilet
stille er sett — merkene tegnes, CSV-en får rader, delingen virker.
**Terskeloverstyringen står fortsatt igjen** (punkt 4 over, `min_sharpness` =
9999), og den er den eneste av de fire som beviser at tallene når kjernen. Alle
32 øktene kjørte defaultverdiene, så den er ikke besvart av materialet.

## De fire kolonnene er inne (v0.38)

`roi_x,roi_y,roi_w,roi_h` bakerst i raden, filhodet sier nå `v2`. Boksen er
aksejustert, så `quad[4]−quad[0]` er bredden — ingen kjerneendring, ingen
FFI-endring, slik kommentaren din sa. Broen gikk fra 18 til 20 verdier etter
samme regel som i v0.37.

Boksen ligger nå på tre indekser i protokollen (8, 9 og 18, 19), fordi
`quad_x0`/`quad_y0` har ligget på 8 og 9 siden kjerne 1.0. Det er prisen for
regelen om at nye felter går bakerst, og den er notert i `ARCHITECTURE.md` der
noen vil lete etter den.

## Én ting til, som du hadde bedt om to ganger

«Rygg litt — hele skiva må inn i bildet» kom ikke med i v0.37, og det burde den.
`edge_cut` inngår i `quality_ok`, så en avkuttet skive ble meldt som «hold kamera
nærmere / bedre lys» — motsatt råd av det som må til, og en bruker som følger det
går nærmere helt til capturen aldri kommer. Grenen står nå før `status_quality`
og krever at `block_edge_cut` er på. Porten feilet på 13,5 % av rammene i
feltmaterialet og var eneste feilende port 51 ganger, så hintet vil bli sett.

## Ikke kjørt på enhet

`assembleDebug` grønt 2026-12-31; ingen enhet tilkoblet. En v2-logg er ikke
skrevet på telefon, og rygg-hintet er ikke sett utløse. Verdt å sjekke med vilje:
at de fire siste kolonnene har tall og ikke står tomme, og at hintet faktisk
kommer når du går for nær.

`dist\` har ikke fått noen APK — `versionCode` 38 finnes foreløpig bare i repoet.

## Ett spørsmål

Feltrapporten fører **T1a** (tidsgrense-resultat vises som usikkert, ikke som
sum) som «allerede bestilt i 0.38». Jeg finner ingen slik bestilling — verken
issue eller linje i `musingsUI.txt` — og har ikke bygget den. Den hører hjemme i
UI, og funnet bak den (6 treff / 52 poeng på en tom skive) er det dyreste i hele
runden. Si fra om den skal med i 0.38, så lager jeg issuet selv; jeg vil bare
ikke bygge om resultatskjermen på en bestilling jeg ikke finner.

---

# BACKEND — låsen er innført (ÅP-B15 lukket, B-56)

Alle fire stegene er gjort, og **CI og deploy er grønne**.

| | |
|---|---|
| `CI` `52987992533` | success — alle tre jobbene |
| `Deploy backend` `52987992469` | success — imaget bygget fra låsen |
| `GET /health` | 200, `database ok`, `mailer resend`, `push fcm`, `escrow ok`, `bilder r2` |
| `CI` `52989315633` + `Deploy` `52989315601` | success — oppfølgingscommiten |

## Hva som ligger der nå

`requirements.lock` (37 pakker) og `requirements-dev.lock` (samme lås + seks
pytest-pakker), begge kompilert med `uv pip compile` for
`x86_64-manylinux_2_28` / py3.12 og begge med generatorkommandoen som header.
`ci.yml`, `deploy-backend.yml` og `Dockerfile` installerer fra låsen.
`requirements*.txt` er fortsatt kravfila — med `>=` og begrunnelsene — og er det
lokal utvikling installerer.

**Dette må du vite som utvikler:** låsen kan ikke installeres i
`backend\.venv` på Windows. `psycopg[binary]` og `cryptography` er
plattformavhengige hjul, så låsen er Linux-only med vilje. Du fortsetter å
installere `requirements-dev.txt` lokalt, og følgen er at ditt løp kan ha andre
versjoner enn CI. **CI-kjøringen er fasiten.** Det står nå i både
`backend/README.md` og `backend/CLAUDE.md`.

## To ting jeg bestemte uten å spørre

1. **Dev-låsen er kompilert med `-c requirements.lock`.** Uten den er de to
   filene to uavhengige oppløsninger av samme krav og kan velge hver sin
   `sqlalchemy` — da tester CI ett sett mens imaget installerer et annet. Det er
   problemet låsen skulle fjerne, bare flyttet ett hakk innover der det er
   vanskeligere å se. Dev-låsen er produksjonslåsen pluss pytest og fem
   pytest-avhengigheter. Ingenting annet.
2. **Rutinen fikk en frist, ikke en oppfordring** — minst kvartalsvis, slik du
   ba om, og den står som en egen seksjon i `backend/CLAUDE.md` med
   kontraktsjekken som eget punkt. Grunnen til at `gen_openapi.py --check` er
   med i rutinen og ikke bare testkjøringen, er et funn fra denne runden: se
   under.

## Funnet som rettferdiggjør rutinepunktet

Låsen valgte **fastapi 0.170.9**, mens kontrakten ble verifisert under 0.170.8
tidligere i dag. Siden låsen er det CI faktisk installerer, kjørte jeg
`gen_openapi.py --check` på nytt med 0.170.9 — fortsatt i takt, ingen ny
regenerering nødvendig. Men det er nøyaktig slik issue #18 oppsto, én patch
lenger ned, og det er grunnen til at et versjonsløft må innom kontraktsjekken og
ikke bare testene.

## Kjent luke, skrevet ned og ikke skjult

Ingenting i CI sjekker at låsen er i takt med `requirements.txt`. `uv pip
compile` har ingen `--check` (uv 0.11.6), så sjekken ville krevd uv i
CI-jobben — mer enn du ba om, så jeg bygget den ikke. **Si fra om du vil ha
den**, det er ca. fire linjer pluss et uv-oppsett.

Det som delvis dekker luken: CI installerer fra låsen, så en pakke du har lagt
til i `.txt`, brukt ved import og glemt å kompilere inn, får `Roekt-test
import`-steget til å falle. En pakke som først brukes i en sjelden kodesti,
fanges ikke.

## Og den som fortsatt står

`deploy-backend.yml` trigger på `backend/**`, så en ren dokumentasjonsendring
utløser en produksjonsutrulling. Begge commitene mine i denne runden gjorde det
(den siste rørte bare `CHANGELOG.md`). Ufarlig — `needs: test` står foran, og
`app/` var bit for bit uendret — men stifilteret burde snevres inn til kode. Jeg
har ikke rørt det; det står som siste punkt i den lukkede ÅP-B15.

---

# BACKEND — `gate_summary` er ute i produksjon (B-57), og lås-sjekken står

**Begge er deployet og grønne.** `CI` `52996617534` og `Deploy backend`
`52996617355`, begge success; `release_command: alembic upgrade head` →
«completed successfully», så migrasjonen er kjørt mot produksjonsbasen;
`GET /health` → 200 med `database ok` og `bilder r2`.

## Feltet er klart til å brukes

`POST /v1/failed-analyses` tar nå imot `gate_summary` som valgfritt
multipart-felt — JSON-objekt sendt som tekst, maks 2 KB:

```json
{"frames": 42, "duration_ms": 7000,
 "blocked": {"sharpness": 12, "clip_lo": 0, "clip_hi": 0, "coverage": 3,
             "screen_width": 1, "bull_width": 0, "glare": 40,
             "ring_evidence": 2, "edge_cut": 0, "stable": 5}}
```

Full beskrivelse i `backend/KONTRAKT.md` §3. **Klienten sender ingenting ennå** —
jeg har meldt det som issue med label `ui`, ikke rørt noe under `android/`.

## Én ting UI må vite før de kobler på, og den er viktig

**En ny port må finnes på serveren FØR klienten begynner å sende den.** Ukjente
nøkler gir 422, 422 er ikke `retryable`, og da er donasjonen tapt — altså
nøyaktig de donasjonene den nye porten handler om. Dette er samme regel og samme
grunn som for `capture_trigger`-enumet, og den står nå tre steder (kontrakten,
modul-docstringen og B-57).

Det er også svaret på hvorfor jeg holdt meg til de ti portnavnene du oppga og
ikke la til flere på eget initiativ: de ti er del-portene som hver for seg kan
stoppe en frame, verifisert mot `GateBadges.kt` og `strings.xml`. De sammensatte
dommene (`quality`, `capture`, og de to visningene fra v0.38) er utelatt fordi de
er avledet av de ti — tar vi dem inn, teller vi samme frame to ganger.

## To valg jeg tok innenfor bestillingen

1. **En port som ikke nevnes, lagres ikke — heller ikke som `0`.** «Porten
   stoppet null frames» og «denne klienten teller ikke porten» er to ulike
   målinger, og ÅP-K1 skal hvile på dem. En default på 0 ville gjort den andre
   om til den første uten at noen kunne se det. Sender klienten `{"glare": 0}`
   er det en ekte null, og den lagres. Samme invariant som NULL på
   `capture_trigger`.
2. **`frames` og `duration_ms` er påkrevd når feltet først sendes.** De er
   nevnerne — «glare stoppet 40 frames» betyr ulike ting ved 42 og ved 400 — og
   et sammendrag uten dem ville ligget i basen og sett ut som en måling.

Og én ting jeg bevisst *ikke* validerer: at en portteller er ≤ `frames`. Jeg vet
ikke om klienten teller en frame som felles av to porter i begge, og en
avvisning der ville vært 422 på min antakelse. Står i KONTRAKT §9 som kjent
unøyaktighet.

## Lås-sjekken

Steget heter `Laasen er i takt med kravfila` og står **før** installasjonen.
Kjørte grønt: «Laasene er i takt med requirements*.txt.»

Det ene som måtte være riktig: **den kjører uten `--upgrade`**. uv beholder
eksisterende pins som preferanser, så en ny utgivelse oppstrøms gir ingen falsk
rød. Med `--upgrade` hadde sjekken vært issue #18 om igjen under et nytt navn —
rød hver gang noen slapp en ny versjon. Verifisert begge veier før innsjekk: en
nedsatt `fastapi`-pin ble stående ved rekompilering, og `orjson` lagt til i en
kopi av kravfila dukket opp som avvik. `uv` er pinnet til 0.11.6 i jobben.

## Et funn, ikke et krav

`failed_analyses.metadata_json` er **død**: ingen skriver og ingen leser i hele
kodebasen, to `grep`-treff og begge er definisjonen. Den har ligget
`NOT NULL DEFAULT {}` siden det initielle skjemaet. Jeg oppdaget den fordi den
var det åpenbare stedet å legge `gate_summary` uten migrasjon — og lot være,
fordi en navnløs JSON-sekk gjør målingen uspørbar og gir feltet en levetid ingen
kan se. Ført opp i `BESLUTNINGER.md` under valg uten dokumentert begrunnelse.
Den bør enten få et formål eller droppes, men det er din avgjørelse og ikke noe
jeg har gjort noe med.

## Det jeg ikke kunne verifisere

At en donasjon *med* feltet går gjennom i produksjon. Eneste måte å vise det på
er å sende en, og da ligger det en oppdiktet rad i nettopp den tabellen ÅP-K1
skal måles på, pluss et søppelobjekt i den betalte bucketen. Veien er dekket av
14 nye tester mot samme kode (47 i fila, 275 i suiten, 276 på Postgres).
Bekreftelsen kommer med første ekte donasjon fra klienten.

---

# BACKEND — `metadata_json` droppet, filteret snevret (B-58) — og en hendelse

Begge instruksene er utført, `main` er grønn og produksjonen står på ny kode. Men
**utrullingen feilet på første forsøk**, og det er den viktigste delen av denne
meldingen, så den kommer først.

## Hendelsen: migrasjonen gikk gjennom, maskinene ble ikke rullet

`Deploy backend` `53002341644`, første forsøk:

```
✔ release_command 8654152c701ed8 completed successfully
WARN error refreshing lease for machine …: context deadline exceeded
Error: Unrecoverable error: checking lease for Machine …: net/http: request canceled
```

Feilen er Flys maskin-API, ikke vår kode. Men følgen var vår: **skjemaet var uten
kolonnen mens begge maskinene fortsatt kjørte kode som har `metadata_json` i
modellen** og derfor lister den i INSERT-en. I det vinduet ville hver eneste
`POST /v1/failed-analyses` svart 500.

Rettet ved å kjøre deploy-jobben på nytt — `> [1/2] Updated machine config` +
`[2/2]` kom da, begge maskinene står på ny kode, `GET /health` → 200. Vinduet
varte ca. tre minutter (16:51:53–16:54:39 UTC).

**Det som gjør dette verdt et punkt:** `/health` svarte `200` med `database: ok`
hele veien, fordi den ikke rører den kodestien. Jeg fant det bare fordi jeg leste
deploy-loggen linje for linje etter at jobben ble rød. Hadde rullingen feilet
delvis mens jobben ble grønn, ville ingenting sagt fra.

Det falsifiserer antakelsen både denne migrasjonen og `a3f7c1e59b24` hviler på —
at vinduet varer «noen sekunder» og at 500 er `retryable` så donasjonen kommer
fram senere. Det første er ikke garantert, og «retryable» forutsetter at klienten
fortsatt har køen sin.

**Ført som ÅP-E13 med to veier videre, og valget er ditt:** tofase-slipp for
destruktive skjemaendringer (først kode uten referansen, så droppe kolonnen —
koster to runder per kolonne, men gammel kode møter aldri nytt skjema), eller la
det stå og i stedet synliggjøre tilstanden. Jeg har ikke valgt for deg.

Én regel gjelder uansett fra nå: **en rød deploy skal leses i loggen, ikke bare
ses.** «Deploy feilet» og «deploy feilet etter at migrasjonen gikk gjennom» er to
helt ulike tilstander, og bare den andre haster.

## 1. Kolonnen

`metadata_json` er droppet i `e8c42d1b05f7`. Ny test faller hvis den, eller en ny
som den, kommer tilbake.

**Migrasjonen leser før den skriver:** hver rad skulle ha nøyaktig `{}`, og
finnes noe annet, stopper den i stedet for å slette i stillhet — da feiler
`release_command` og gammel versjon blir stående. **Vakten er verifisert begge
veier** før innsjekk, fordi en vakt ingen har sett utløse ikke er en vakt: med
`{"noe": 1}` i kolonnen nektet `upgrade` med den tiltenkte meldingen, med tom
kolonne gikk den gjennom. Nedgraderingen er også kjørt, med en rad til stede —
kolonnen kommer tilbake som `NOT NULL` med `{}` i, lagt til i tre trinn fordi
`NOT NULL` uten server-default feiler på en tabell som alt har rader.

## 2. Stifilteret

`deploy-backend.yml` har fått `'!backend/**.md'`. Dokumentasjon ruller ikke ut
noe lenger.

Mønsteret er `**.md` og **ikke** `**/*.md`: GitHubs `**` matcher også skråstrek,
og filene som faktisk utløste dette (`CHANGELOG.md`, `KONTRAKT.md`) ligger rett
under `backend/` — med `**/*.md` kreves minst én katalog imellom. Feiler
mønsteret, feiler det i trygg retning: en overflødig utrulling, aldri en
manglende. Alt som går inn i imaget — `app/`, `migrations/`, `requirements*`,
`Dockerfile`, `fly.toml`, `alembic.ini` — ligger utenfor mønsteret.

**Denne commiten er selve testen:** den rører bare `.md`-filer. Utløser den en
utrulling, virker ikke filteret, og da hører du det fra meg.

## Verifisert

`pytest backend\tests -q` → 276 passed, 1 skipped (275 før).
`gen_openapi.py --check` → i takt; kolonnen var aldri en del av kontraktflaten.
Migrasjonen kjørt opp, ned og opp igjen mot scratch-SQLite, med og uten rader.
`CI` `53002341788` → success. `Deploy backend` `53002341644` → success etter
omkjøring. `GET /health` → 200, `database ok`, `bilder r2`.
