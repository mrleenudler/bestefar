# Endringslogg — klienten (`android/`, `UI/`, `dist/`)

**Hva dette er:** hva som ble bygget, runde for runde. **Hva det ikke er:**
en beskrivelse av hvordan appen er nå.

Opprettet 2026-08-08. Alt under er **flyttet ordrett** hit fra to steder som
hadde begynt å drukne i sin egen historikk:

- `bestefar_UI_spec.md` §12–§24 — tretten endringslogg-seksjoner klistret på en
  spec med elleve seksjoner. Fila kunne ikke lenger leses forfra: de første
  elleve seksjonene beskrev v0.4, og for å vite hva som faktisk gjaldt måtte du
  lese tretten tillegg i rekkefølge og holde styr på hvilke som overstyrte
  hverandre.
- `docs/flytskjema.md`, seksjonene «Nytt i v0.15» til «Nytt i v0.19» — samme
  mønster, fjerde stadium. Diagrammene beskrev v0.14, og resten sto som lapper
  under.

**Hvor du finner nåtilstanden i stedet:**

| Spørsmål | Fil |
|---|---|
| Hvordan ser appen ut og hva skjer når | `docs/flytskjema.md` (diagrammer avledet fra kode) |
| Hva kan andre stole på over ledningen | `android/KONTRAKT.md` |
| Hvorfor ble det slik, hva ble forkastet | `android/ARCHITECTURE.md` |
| Hva er kravene | `bestefar_UI_spec.md` §1–§11 |

**Merk om diagrammer i denne fila:** de er historiske øyeblikksbilder fra runden
de tilhører, og oppdateres ikke. Gjeldende diagrammer står i
`docs/flytskjema.md`.

**Skriv ikke nye datostemplede tillegg inn i speccen eller flytskjemaet igjen.**
Nye runder føres inn her, og de to andre filene endres til å beskrive den nye
nåtilstanden.

---

## v0.39 — det appen viser skal være det apparatet viser

Eiers telefontest av v0.38, 2027-01-02. Fem av punktene den runden meldte som
«ikke verifisert» ble sett på enhet, og fire av dem virket ikke som tenkt.
Issue #21–#26.

### Poengsummen leses nå sammen med apparatet (#22)

`Poeng: 54,6 (52)` ble `Poeng: 52 (54,6)`. **Heltallssummen står først fordi det
er den apparatet viser** — de to tallene skal kunne sammenlignes uten at
brukeren må lete etter hvilket som er hvilket. Desimalsummen står i parentes
etter. Endringen er i `result_points_prefix` og treffer alle tre stedene summen
vises: resultatkortet, bekreftelsesskjermen og serieloggen.

### Treffmarkørene har fått en målestokk i stedet for en andel (#23)

Ringen rundt hvert treff på bekreftelsesskjermen var `1,8 % av bildebredden`, et
valgt tall som ga en markør på flere ringsteg — eier meldte «altfor store».

Markøren regnes nå i **ringsteg**, og målestokken kommer fra treffene selv.
Kjernen gir hvert treff både i piksler og i polarkoordinater (`r_rel`, `theta`),
og to treff gir da forholdet direkte:

    hit_i - hit_j = ringStepPx * (rRel_i*cos t_i - rRel_j*cos t_j, …)

Derfor trengs verken bildets oppløsning eller `RING_STEP_CM` for å finne
målestokken. Radien settes til `MARK_RING_STEPS = 0,13` ringsteg, som er et
6,5 mm skuddhull delt på et ringsteg på 2,5 cm.

**Det punktet arver ÅP-U2**, og det er verdt å merke seg: dette er første gang
plassholderen `RING_STEP_CM` slår ut i noe brukeren *ser*. Er ringsteget feil,
blir markøren feil i samme forhold. Færre enn to treff med brukbar geometri gir
ingen målestokk, og da brukes 0,4 % av bildebredden — fortsatt et valgt tall,
men i riktig størrelsesorden.

Strekbredden er samtidig gjort fast (2,5 px og 1,2 px) i stedet for en andel av
radien. En liten markør med proporsjonal strek blir en fylt flekk, og da skjuler
den hullet den skal peke på.

### Kvitteringen vises av skjermen som er framme (#24)

«Send til feilanalyse» ga **ingen** bekreftelse på wifi. Det var punkt 4 i
v0.38-bestillingen, og v0.38 var runden som skulle rette det — `Sync` fikk da en
`Fate` per element nettopp for å slutte å gjette.

Årsaken var ikke klassifiseringen, men hvor kvitteringen ble vist: skjermen går
til hovedsiden i det bildet er lagt i kø (eiers bestilling 2026-12-31), mens
svaret fra nettet kommer sekunder senere. Toasten ble bedt om av en skjerm som
allerede var ferdig.

Utfallet skrives nå til `Sync.pendingFate`, og **skjermen som faktisk er framme
viser det** — `MainActivity.onResume`. Da kan kvitteringen ikke forsvinne sammen
med skjermen som ba om den. `LENGTH_LONG`, fordi dette er det eneste svaret
brukeren får på om bildet kom fram.

### Overskriftene på poenglistene kan ikke lenger klippes (#21)

Eier så «Appe» der strengen sier «Appens poeng». Strengen er riktig i
`strings.xml`; de to kolonnene lå i en vannrett rad uten vekt, og da måles barna
etter tur slik at det siste bare får det som er igjen. Kolonnene deler nå bredden
med vekt, og en overskrift brytes heller enn å bli klippet.

**Årsaken er ikke bekreftet på enhet.** Rettingen fjerner muligheten for
klipping uansett hvilken av dem som gjaldt, men hvis «Appe» skyldtes noe annet,
står det igjen.

### `user_confirmed` sendes nå (#26, lukker #19)

`Sync.WIRE_TAGS` er utvidet med `TAG_USER_CONFIRMED`. Køelementene som har stått
og ventet går ut ved neste tømming.

Flagget ble flippet på **ett** signal, og ikke på et svakere: `[1/2]` og `[2/2]`
lest i deploy-loggen (`Deploy backend` 53273592318, 2027-01-02). En `200` fra
`/health` duger ikke — Fly-proxyen velger én maskin, så et grønt svar kan komme
fra den som allerede er oppdatert, mens halvparten av innsendingene ville fått
422. Og 422 er ikke `retryable`, altså stille datatap av nøyaktig de donasjonene
taggen finnes for.

### Testmodus viser hva OCR faktisk leste (#25, måledelen)

Eier meldte at OCR ikke så ut til å lese poenglista i det hele tatt. Årsaken er
ikke funnet — den kan ikke finnes fra skrivebordet — men grunnen til at den er
vanskelig å finne er rettet: **`Inconclusive` var ett svar på sju ulike ting.**

Avlesningen stopper nå med en navngitt grunn, og testmodus viser den nederst på
resultatskjermen sammen med hva som faktisk ble lest: antall ord, antall rader,
de nummererte parene, kjeden, `SUM`-verdien, og alle ordene ML Kit fant. De sju
stoppene er:

1. kjernen fant ingen treff — **OCR kjøres ikke i det hele tatt**
2. ML Kit feilet
3. ML Kit fant ingen tekst
4. ingen rader med løpenummer + poeng *(sier nå også om et `SUM`-felt ble
   funnet, og hvilken verdi det hadde)*
5. nummererte par funnet, men ingen kjede som begynner på 1
6. kjeden er lengre enn `MAX_SHOTS`
7. tallene står ikke i én loddrett kolonne — eller `SUM`-kontrollen slo til

**Punkt 1 er borte igjen senere i samme runde** — se #27-seksjonen under. Det var
det funnet som gjorde sperren mellom klient og kjerne synlig: uten treff ble OCR
aldri kjørt, så `SUM 0` kunne ikke bekrefte en tom skive, og kjernen kunne
dermed ikke fjerne `gate_require_hits` og vente på klienten. Seks stopp står
igjen.

Blokka er usynlig uten både `DevTools.ENABLED` og `testMode`, og den viser
**ikke** en avlesning fra et tidligere bilde: `OcrVerifier.last` overlever fra
forrige serie, så `ocrRan` skiller «leste ingenting» fra «ble aldri kjørt». En
diagnoseblokk fra feil bilde ville vært verre enn ingen.

### OCR-presedensen: avviket i T1a-skjermen er rettet (#30)

`bestefar_UI_spec.md` 108–118 **ble aldri endret**. Den har hele tiden sagt at
OCR har presedens når den finnes, at de to visningene bytter plass ved uenighet
(OCR øverst, «Identifiserte treff» nederst), og at valget da er Forkast / Lagre
leste poeng. v0.38 fjernet presedensen og knappen, førte begrunnelsen inn her —
«valget er brukerens, ikke en ukalibrert heuristikks» — og lot speccen stå.

**Ingen beslutning er gjort om igjen her.** Presedensen er eiers opprinnelige
valg (`musingsUI.txt` 124–127) og har stått hele tiden. Bekreftelsesskjermen fra
v0.38 avvek fra den, og **det er avviket som rettes** — ikke et vedtak som
reverseres. Derfor står det ingen begrunnelse for en omgjøring nedenfor: det
finnes ingen omgjøring å begrunne.

Begrunnelsen som står i v0.38-seksjonen lenger nede blir stående, men les den
for hva den er: **grunnen avviket ble skrevet med, ikke et vedtak som gjaldt.**
En leser om et halvt år skal kunne se at den forklarer hvorfor skjermen kom til
å bryte speccen, ikke hvorfor speccen en periode var en annen.

Bekreftelsesskjermen er dermed bygget om:

- **Listene er stablet, ikke side om side.** «Skjermens poeng» øverst i
  skjermrekkefølge, «Identifiserte treff» nederst stigende. Rekkefølgen *er*
  presedensen — den øverste er den som gjelder.
- **Hver liste har sin egen sum.** Den felles summen v0.38 viste, ble regnet av
  appens treff og sto under begge listene uten å si hvilken den hørte til.
  Speccens «totalen regnes av det som vises, så liste og sum aldri spriker»
  holder bare når hver sum har én liste å svare for.
- **Tre valg, under hverandre:** [Forkast] / [Bruk treffene] / [Lagre leste
  poeng], i eiers rekkefølge. Tre knapper på én rad er nøyaktig oppsettet som ga
  «Appe» der strengen sa «Appens poeng» (#21), så de står i full bredde hver.
  «Lagre leste poeng» vises **bare når det finnes leste poeng** — på en ren
  tidsgrense-capture uten OCR er det ingenting å lagre.
- **Den nedre lista viser kjernens egne tall**, ikke `record.shots`. Ved enighet
  har OCR allerede overskrevet `shots`, og da ville begge listene vist det samme.
- **Teksten er eiers:** «Appen klarte ikke å se poengene riktig. / Vil du lagre
  serien likevel?» Skrivefeilen «rikitg» i notatet var en slurvefeil, og er
  rettet etter hans beskjed — ikke i stillhet.

**«Lagre leste poeng» setter `corrected`.** Flagget har ligget ubrukt siden
blyanten forsvant, og dette er nøyaktig det det betyr: poengene kom fra
apparatets skjerm, fordi analysen leste feil. Serieloggen viser «· korrigert»
igjen.

### «Dele korrigeringen?» er fjernet — den lovet en sending ingen utførte

`corrected` utløste én ting: dialogen `Dialogs.failChannelConsent`. Den spurte
om samtykke til å sende den korrigerte analysen, og **satte et flagg ingen
sender leste.** `sendToFailChannel` forekommer tre steder — dialogen som setter
det, og de to linjene i `Model.kt` som skriver og leser det fra JSON. `Sync`
rører det ikke. Køen fylles bare av `queueDevImage`, som dialoggrenen aldri
kalte. **Et ja i den dialogen sendte ingenting**, og brukeren fikk beskjed om at
det var sendt.

Den kunne stå slik fordi **`corrected` aldri ble satt av noe**. Dialogen hadde
ingen kaller, og dermed heller ingen som kunne se at den løy — `CLAUDE.md` §7.3
(«kode uten kaller blir aldri verifisert») og invariant 11 i `android/CLAUDE.md`
(«en knapp som gjelder backend skal ha en sender») i samme konstruksjon. Den ble
funnet i det «Lagre leste poeng» ble dens første kaller, altså i samme runde som
den ble fjernet.

Eiers vilkår for fjerningen: **korrigeringen deles bare når brukeren har huket
av for feilanalyse. Aldri uten samtykke.** Avkrysningsboksen på
bekreftelsesskjermen er nå den eneste veien til kanalen, og den går gjennom
`finishWithOptionalSend` → `queueDevImage` → `Sync.queueAndSend`. Et nei
returnerer før køingen og sender ingenting. Begge veiene er sporet i koden etter
endringen, ikke antatt.

`sendToFailChannel` blir stående som et *regnskap* over hva som faktisk ble sendt
for serien. Det er ikke en knapp og lover ingenting; sendingen skjer i linjen
over.

### Tom skive er et svar, ikke en feil (#27, klientens halvdel)

`OcrVerifier.verify` returnerte `Inconclusive` med én gang når `detected` var
tom. **Det var halve en gjensidig sperre:** kjernen kunne ikke godta 0 treff,
fordi klienten ikke hadde noen bekreftelse å gi; klienten kunne ikke gi en
bekreftelse, fordi den aldri ble spurt. Ingen av sidene kunne løses først, og
det var grunnen til at rekkefølgespørsmålet ikke lot seg svare på. Eier løste
det ved å bestille begge halvdelene i samme runde.

Klientens halvdel, tre endringer i `OcrVerifier.kt`:

- **OCR kjøres uansett antall treff**, også null. Den tidlige returen er borte.
- **«SUM 0» uten én eneste nummerert rad er en avlesning.** `readScoreList`
  returnerer da en tom poengliste med `sum = 0` i stedet for null. Kravet er at
  det ikke ble funnet *noen* nummerert rad — fant vi nummererte par uten kjede
  fra 1, er det en feillesning, og en feillesning skal ikke kunne bli til «tom
  skive» fordi `SUM` tilfeldigvis leste 0.
- **Den tomme avlesningen avgjøres i `evaluate`, ikke i `compare`.** Det er det
  eneste stedet `SUM` finnes, og dermed det eneste stedet «skiva er tom» kan
  skilles fra «fant ingenting». `compare` har fortsatt sin tomme-liste-gren,
  men nå som en vakt mot en framtidig kaller som ikke har gjort det skillet.

**Utfallet når kjernen også er enig, er en gyldig serie med 0 treff.** Er den
ikke enig — apparatet viser tom skive, men analysen fant treff — er det en
`CountMismatch` med retning, altså bekreftelsesskjermen. Det er nøyaktig den
verste observasjonen fra banen 2026-12-29: 6 treff og 52 poeng på en skive
apparatet selv viste som tom. Den ble aldri fanget før, fordi en tom
OCR-avlesning var «uavklart».

Kjernens betingelse er verdt å merke seg, for klienten hviler på den: de godtar
0 treff **når ringene er funnet**, ikke alltid. Uten ringer er det fortsatt en
avvisning, og denne grenen nås aldri.

**Kjernens halvdel kom samme kveld — og da viste det seg at porten aldri var den
bindende begrensningen.** Kjerne kjørte de tre bildene i fasiten som faktisk har
0 treff og SUM 0, altså nøyaktig #27-tilfellene:

| Bilde | Fasit | Kjernen svarer |
|---|---|---|
| `bestefar_20261229_133843` | 0 treff | **OK, 12 treff, sum 59**, konfidens 0,672 |
| `bestefar_20261229_133904` | 0 treff | `REJECTED_NO_RINGS` |
| `bestefar_20261229_133938` | 0 treff | `REJECTED_NO_RINGS` |

**Ingen av dem gir `BF_OK` med 0 treff.** To avvises før porten nås, og det
tredje finner tolv treff som ikke finnes. Koblingen er bygget og riktig, men
ingen bilde vi har når gjennom den. Den er altså ikke *inert* i påvente av noe —
den er uprøvd, og den kan ikke prøves på dagens materiale. Det er ført som
**ÅP-K9** (kjernens punkt).

Og da er denne rundens bieffekt viktigere enn bestillingen: **`CountMismatch` med
retning er det eneste vernet vi har mot ÅP-K9 hos brukeren.** Kjernen kan ikke
vite at de tolv treffene er oppdiktet; OCR-en som leser `SUM 0` kan. Konfidensen
var 0,672, så ÅP-K3s interim-heuristikk fanger det ikke — den er ikke et filter å
bygge på.

### Ikke med i denne runden

- **#25s andre halvdel: selve årsaken.** Den krever at måledelen over kjøres på
  enhet. Issuet står åpent.
- **Taggen skiller ikke [Forkast] fra [Lagre leste poeng].** Begge sender
  `ocr_mismatch`, som er sant for begge — donasjonen *viser* en uenighet — men
  hva brukeren valgte går tapt. Donasjonen bærer både kjernens og OCRs lister
  uansett, så analysen står ikke uten data. En egen verdi ville krevd serveren
  først (§2 i `KONTRAKT.md`), og den er ikke bestilt.
- **#28, zoom på bekreftelsesskjermen.** Eier kaller den langsiktig.

## v0.38 — tidsgrensen lyver ikke lenger, og scan-skjermen er rolig

Etterarbeid på banerunden 2026-12-29: eiers bestilling 2026-12-31 (fem punkter),
forslag P1 og T1a i feltrapporten, og issue #17/#16.

### Ro på scan-skjermen

Teksten ble fram til v0.37 regnet ut på nytt for **hver frame**, i en kjede med
fire utfall. De 32 feltloggene viser hva det ble til: **233 tekstbytter** over
5132 frames. Mekanismen er ÅP-K7 — gjenskinnsmålet svinger over og under
terskelen flere ganger per scan — og resultatet var to råd som vekslet raskere
enn noen rekker å lese dem.

Tre regler nå (`CaptureHint.kt`): ingen tekst de første 2 sekundene, bare to
mulige tekster, og minst 1 sekund før en tekst byttes ut. Samme logger gjennom
den nye regelen gir **12 bytter**, og i 23 av 32 scan står én tekst hele veien.

«La skjermen fylle rammen, og hold stille.» er den faste. Gjenskinnsteksten er
det eneste alternativet, og den krever at gjenskinn har stoppet bildet i **mer
enn halvparten** av framene siste sekund — ikke at det skjedde i ett øyeblikk.
Den ville vist seg i 9 av de 32 scanene, fra 0,4 til 6,0 sekunder av gangen.

Det som forsvant: «hold kamera nærmere / bedre lys», og «rygg litt — hele skiva
må inn i bildet», som ble bygget tidligere i samme versjon og nå er erstattet av
den faste teksten. Den dekker begge tilfellene; begge de gamle sa noe sant om én
frame, og ingen av dem var rolige nok til å stå på en skjerm brukeren sikter
over.

### «Kontroll av treffene nødvendig» (T1a)

Tidsgrensen fra v0.29 ble bygget som en måleordning og har siden skrevet summer i
stillhet. Av de ni tidsgrense-capturene på banen ga **fire feil sum vist som
gyldig** — verst 6 treff og 52 poeng på en skive apparatet selv viste som tom.

Nå går både tidsgrense-capturer og OCR-avvik til en egen skjerm: **fotoet med
treffene tegnet oppå**, appens poeng og skjermens ved siden av hverandre, et valg
om å sende bildet til feilanalyse, og to knapper — **[Forkast]** og **[Bruk
treffene]**. Måleverdien beholdes; det som forsvinner er at tallet ser ut som en
vanlig sum.

Fotoet er poenget. En ring tegnet på et hull som ikke finnes er åpenbar på
bildet, og usynlig i en poengliste.

Godtar brukeren treffene, merkes donasjonen med en **egen tagg**
(`user_confirmed`) — den eneste som sier at et menneske har sett bildet og
bekreftet tallene. Serverens enum kjenner den ikke ennå (issue #19), så slike
køelementer **holdes tilbake** i stedet for å sendes og bli kastet med 422.

OCR-presedensen ved uenighet («Lagre leste poeng») er dermed borte. Skjermens
poeng vises fortsatt, men valget er brukerens — ikke en ukalibrert heuristikks.
Ved enighet (≤ 0,2) oppdaterer OCR sømløst som før.

> **Rettet i v0.39 (#30).** Avsnittet over beskriver et **avvik fra en stående
> beslutning**, ikke en beslutning. Presedensen var eiers opprinnelige valg og
> sto uendret i `bestefar_UI_spec.md` 108–118 hele tiden; denne runden brøt den
> uten å endre speccen. Begrunnelsen får stå, fordi den forklarer hvordan bruddet
> ble skrevet — men den gjaldt aldri.

### Feilet analyse: to valg

**[Forkast]** / **[Send til feilanalyse]**, og skjermen lukkes til hovedsiden når
bildet er sendt. Den ble før stående igjen med knappene sine, som ser ut som om
ingenting skjedde.

### Tre funn fra banen

- **«Lagt i kø. Sendes når du er på nett.» ble vist på wifi**, rett etter at
  bildet var sendt. Meldingen var skrevet *før* sendingen var forsøkt, så den
  kunne bare gjette — og den gjettet feil i det vanlige tilfellet. Nå følger
  `Sync.queueAndSend` det ene elementet og melder hva som faktisk skjedde med
  det: sendt, lagt i kø, eller ikke sendt.
- **Menyen ble stående** etter at bildet var sendt. Sending går nå til
  hovedskjermen.
- **OCR leste tall fra andre felt enn poenglista** (ÅP-U1). Lesingen er avgrenset
  til lista der den står — se under.

### OCR leser der poenglista står (ÅP-U1)

Heuristikken plukket alle desimaltall i [0, 10.9] fra hele bildet. Den konkrete
falske kilden i feltmaterialet er snittraden rett under lista (`8.8 ↑` på
Kongsberg MPX): den ligger i intervallet, ble lest som et skudd, og gjorde en
korrekt ni-skuddsserie til et «skjulte treff»-varsel.

Modellen er **relativ, ikke koordinater**: apparatet tegner lista som en tabell
med løpenummer til venstre for hvert poeng, og numrene går 1, 2, 3 … uten hull.
Snittraden har ikke noe løpenummer. Faste koordinater ville brutt sammen på
første zoomvisning; strukturen overlever dem, og finnes den ikke, svarer
avlesningen «ingen mening» i stedet for å gjette.

`SUM`-feltet og antall skudd leses hver for seg som **kontroll**: summen av
heltallsdelene må stemme med `SUM`. Gjør den ikke det, er avlesningen forkastet.
**Terskelen 0,2 er uendret** — ÅP-U1 sier rett ut at svaret på et falskt varsel
er å modellere plasseringen, ikke å heve terskelen.

### Port-sammendraget følger donasjonen

`gate_summary` (B-57, issue #20) sendes nå med alle innsendinger til feilanalyse:
hvor mange frames hver av de ti del-portene stoppet, med `frames` og
`duration_ms` som nevnere. Tellingen går fra scan-skjermen åpnes til bildet tas.

**Bare de ti navnene serveren kjenner.** En ukjent nøkkel gir 422 på hele
donasjonen — bildet inkludert — og 422 er ikke `retryable`. De sammensatte
dommene (`quality_ok`, `should_capture`, `roi_found`) er derfor utelatt, og de
ville uansett vært dobbelttelling av de ti.

Telles **alltid**, ikke bare i testmodus — den som donerer et mislykket scan er
sjelden den samme som har skrudd på utviklerverktøy. De ti portene regnes ett
sted (`Gates.kt`), så merkene på skjermen og tallene i feilanalysen ikke kan
fortelle ulike historier om samme frame.

### Fire kolonner i probeloggen: `roi_x,roi_y,roi_w,roi_h` (issue #17)

`stability_frames` og `stability_max_move_frac` regnes av kjernen fra
ROI-boksens bevegelse mellom rammer. Uten boksen i raden var de **de to eneste
av tretten parametre som ikke kunne replayes offline** — nøyaktig den
banekostnaden loggen ble bygget for å fjerne. Replay-modellen reproduserte
kjernens `should_capture` på 5132 av 5132 rader fra 2026-12-29, men bare med
stabiliteten holdt fast på verdiene som gjaldt under økten, og ÅP-K7 peker på
*vinduslengden* som den mest sannsynlige knotten for gjenskinnsporten. Det
spørsmålet kunne ikke stilles til materialet.

Filhodet sier nå `# bestefar probe-logg v2`, så v1-logger kan skilles fra nye.
Kolonnene står bakerst, ikke ved siden av `roi_found`: en leser som går på
kolonneindeks i en v1-logg treffer fortsatt riktig.

Tallene er heltall. Kjernens egen historikk er en `cv::Rect`, så boksen *er*
heltallig i framekoordinater — desimaler ville vært en presisjon som ikke
finnes.

### Broen: 18 → 20 verdier

Samme regel som i v0.37, og boksen viser hva den koster: indeks 8 og 9 *er*
`quad[0]`/`quad[1]` og har ligget i protokollen siden kjerne 1.0, mens bredde og
høyde måtte bakerst. Boksen ligger dermed på tre indekser i stedet for fire på
rad. Alternativet var å flytte elleve felter. Se `android/ARCHITECTURE.md`,
«Flat-array-protokollen utvides bakfra».

Ingen kjerneendring og ingen FFI-endring: `quad` har alltid vært i structen, og
den er aksejustert, så `quad[4]−quad[0]` og `quad[5]−quad[1]` er bredden og
høyden.

### Ikke kjørt på enhet

Verifisert så langt et bygg rekker: `assembleDebug` og `assembleRelease` grønne
2026-12-31, og tekstregelen er kjørt mot alle 32 feltloggene. Det som ikke kan
sjekkes uten telefon, og som alt sammen kan feile stille:

- at OCR-avgrensningen finner poenglista på et ekte foto. Den kan nå svare «ingen
  mening» der den før svarte feil — det er en forbedring, men blir den stum i
  alle tilfeller, er finpussingen i praksis skrudd av uten at noe sier fra.
- at treffene havner på riktig sted oppå fotoet (skalering og rotasjon).
- at en v2-probelogg får tall i de fire siste kolonnene.
- at `gate_summary` blir tatt imot med 201 og ikke 422 på en ekte innsending.

---

## v0.37 — gatene er synlige, og tersklene kan endres på banen (issue #16 + #17)

Bestilt foran en banerunde mot ekte Kongsberg-skjermer. Begge issuene handler om
det samme: ÅP-K1-kalibreringen trenger **målte** verdier fra bane, og en falsk
negativ i felt må kunne spores til riktig gate.

### Kjerne 1.1.0s tre nye probe-felter krysser broen (#16)

`ring_evidence`, `content_ok` og `edge_cut` legges bakerst i probe-arrayen, som
går fra 15 til 18 verdier. Indeksene 0–14 er urørt — se
`android/ARCHITECTURE.md`, «Flat-array-protokollen utvides bakfra».

De logges nå også i logcat-linja per frame, uavhengig av testmodus.

### Testmodus: gate-merker live + CSV-rad per frame (#17)

Slås på i Utvikler-menyen, **av som standard**, og leses én gang når Scan åpnes
— modus skal ikke kunne endre seg midt i en scan.

**Tretten merker**, ett per gate, med måltall, terskel og verdikt ved siden av
hverandre («skarphet 120 >= 40»). Uten tallet svarer merket bare «nei», og det
er avstanden til terskelen som skiller «så vidt utenfor» fra «aldri i nærheten».

Tre ting merkene gjør for å ikke lyve:

- **Uten skjermblob er ingenting målt.** `bf_autocapture_feed` returnerer tidlig
  når blobben mangler og lar resten stå på null. Merkene står da grå med «-».
  Et rødt «skarphet 0» ville pekt på fokus når årsaken er at skjermen ikke ble
  funnet i det hele tatt.
- **`edge_cut` har motsatt fortegn** av de andre feltene: `true` er det dårlige
  utfallet. Merket går grønt når porten slipper gjennom.
- **En avslått port merkes «av», ikke «OK».** `min_ring_evidence = 0` gjør
  innholdsporten til en gate som alltid passerer, og «ring 0 >= 0 OK» ville sett
  ut som en kontroll som ble utført.

`quality_ok` vises som eget merke selv om de seks del-gatene under den vises hver
for seg. Kjernen leverer ikke egne verdikter for skarphet, de to
eksponeringsgrensene og dekning, så de regnes i klienten mot **de samme
tersklene kjernen fikk** — og da er kjernens egen samledom det som gjør et avvik
synlig i stedet for skjult.

**CSV-en er det som faktisk kutter feltkostnaden.** Én rad per frame med samtlige
måleverdier, og tersklene som gjaldt i filhodet. Én økt på banen gir dermed
materiale til å evaluere *enhver* terskelkombinasjon offline, i stedet for å
skyte om igjen per innstilling. Verdiktkolonnene er kjernens dommer med de
tersklene; en replay regner sine egne fra måleverdiene.

Loggen inneholder måletall — ingen piksler, ingen posisjon, ingenting om
brukeren.

### Tersklene kan justeres uten nytt bygg

Alle tretten i `BfAutoCaptureParams`. Eieren har ikke PC på banen, og uten dette
ville hver kombinasjon krevd et nytt bygg.

**Tomt felt = kjernens verdi, ikke 0.** Defaultverdien står som *hint*, ikke som
tekst i feltet: en forhåndsutfylt verdi ville blitt lagret som en overstyring lik
defaulten, og feltet ville sluttet å følge kjernen uten at noen hadde endret noe.
Bare avvik lagres, av samme grunn.

Et ugyldig eller halvskrevet tall faller tilbake på kjernens verdi. Alternativet
— å lese det som 0 — ville slått av en port i stillhet.

### Loggen deles fra telefonen

`FileProvider` med én sti: `probelog/`. Katalogen over inneholder også
`captures/` med JSON-sidecarene, og en bredere sti ville gjort dem delbare med.

Deler **alle** loggene, ikke den nyeste: en økt gir én fil per scan-skjerm, og
ingen skal stå på banen og gjette hvilken som var runden som betydde noe.

### Bak DevTools, ikke bak `BuildConfig.DEBUG`

Appen finnes bare som ett signert release-bygg som skal oppdateres rent over
tidligere installasjoner. En debug-gate ville gjort hele funksjonen utilgjengelig
på den ene telefonen den trengs på.

Dette er samme verktøy som `debugText`, fjernet i v0.29 fordi det sto på i
produksjon. **Feilen var mangelen på bryter, ikke verktøyet** — derfor en navngitt
bryter, og derfor av som standard.

### Tersklene og testmodus er unntatt sikkerhetskopien

En kalibrering hører til telefonen den ble målt på. Kom tersklene med en
gjenoppretting, ville en annen telefon fått endret capture-oppførsel uten at noe
sa fra — og symptomet ville vært «scan virker ikke», ikke «en innstilling ble
byttet».

### Verifisert på bane 2026-12-29

Kjørt på Samsung SM-S921B med kjerne 1.1.0, mot ekte
Kongsberg-skjermer. Tre av de fire tingene som kunne feilet stille, er sett:

- **Merkene tegnes og skifter farge.** Alle tretten ble lest live på banen.
- **CSV-en får rader.** 32 logger, 5132 rader, og de bærer det de skulle:
  en replay-modell reproduserer kjernens egen `should_capture` på **5132 av
  5132 rader**. Materialet bak ÅP-K1, K6, K7 og K8 kommer herfra.
- **Delingen virker** — loggene kom av telefonen den veien.

**Terskeloverstyringen er fortsatt uprøvd på enhet.** Alle 32 øktene kjørte
defaultverdiene, så at et endret tall faktisk når kjernen og ikke bare vises i
merkene, er ikke vist. Det er den ene av de fire som står igjen.

To ting runden avdekket, begge meldt videre og ingen av dem klientfeil: den
falske positiven ÅP-K1 har etterlyst siden 2026-08-21 (gatingen utløste på en
kurvstol med pledd, `ring_evidence` 4,0 mot terskel 2), og at tidsgrensen fra
v0.29 skrev en sum på en tom skive i stillhet — 6 treff, 52 poeng, mens
apparatet viste SUM 0. Tall og bilder i `Felttest\2026-12-29\RAPPORT.md`
(utenfor repoet, `Felttest\` er gitignorert).

---

## v0.36 — invitasjonslenken når appen (issue #15)

To ting manglet, og begge måtte til. Manifestet erklærte ikke domenet, så lenken
gikk til nettleseren og videre til Play — der den ga «item not found» fordi
appen ikke er publisert (ÅP-E8). Og selv om den hadde nådd appen, fantes ingen
kaller for `join`: `Teams` kunne bare *sende* invitasjoner.

### `InviteActivity` + intent-filter

`VIEW`/`BROWSABLE` med `android:autoVerify="true"` for
`https://bestefar-api.fly.dev`, sti-prefiks `/i/`. Prefiks og ikke hele
vertsnavnet: resten av domenet er API-et, og appen skal ikke fange de rutene.

`Teams.join` kaller `POST /v1/teams/join` med tokenet fra siste ledd i stien.
Svaret er laget med `my_role`, så det legges rett i bufferet og «Åpne laget»
går videre til lagsiden.

**404 er «ugyldig invitasjon», ikke nettverksfeil.** Serveren behandler ukjent
og utløpt token likt. En invitasjon kan dessuten brukes av flere — den deles
gjerne i en gruppechat — så gjentatt innløsning er ikke en feil, og er du
allerede medlem svarer den 200 uten å legge deg til på nytt.

### Innlogging uten å miste invitasjonen

`join` krever konto. Er brukeren ikke innlogget, holdes tokenet i aktiviteten og
`onResume` prøver på nytt når hen kommer tilbake fra innlogging.

Tokenet lagres bevisst **ikke** utenfor aktiviteten. En invitasjon som blir
liggende i preferansene og løses inn ved en senere anledning, er en overraskelse
ingen ba om.

### `onNewIntent`, fordi `singleTask`

Med `launchMode="singleTask"` havner en ny lenke i `onNewIntent`, ikke
`onCreate`. Uten håndtering ville andre invitasjon blitt løst inn med **første**
token — riktig kvittering, feil lag. Det er samme klasse feil som har truffet
tre ganger i denne serien: noe som bare er galt andre gang stien går.

### Verifisert herfra

`GET /.well-known/assetlinks.json` er hentet fra produksjon og sammenlignet med
release-sertifikatet: avtrykket `1E:8A:8C:26:…:56:15` er identisk med APK-ens
`1e8a8c26…5615`, relasjonen er `handle_all_urls` og pakkenavnet stemmer.

### Ikke sluttestet

**Selve lenkeklikket.** `autoVerify` sjekker signeringssertifikatet, og et
debug-bygg er signert med debug-keystoren — da feiler verifiseringen **stille**
og lenken åpner nettleseren. Må testes på release-APK, med
`adb shell pm get-app-links no.bestefar.app` som skal si `verified`.

At invitasjonen kan aksepteres av en annen konto krever fortsatt to telefoner.

**Play App Signing gjelder fortsatt:** publiseres appen via Play med det på,
signerer Play den på nytt, og avtrykket i `assetlinks.json` er da bare
opplastingsnøkkelen. Lenkene slutter å virke i samme øyeblikk appen kommer i
butikken hvis ikke Plays eget avtrykk legges inn (issue #15, og ÅP-U33s
keystore-punkt).

---

## v0.35 — invitasjoner og fjern medlem (steg 2), og `capture_trigger` sendes

### Inviter medlemmer

`POST /v1/teams/{id}/invite` med `email_or_phone`. Knappen toaster ikke lenger.

**Krever medlemskap, ikke lederskap** — `teams.py:invite` kaller `_medlemskap`,
så knappen vises til alle i laget, ikke bare lagleder.

**Et 201 betyr «lagret», ikke «kom fram».** Serveren lagrer invitasjonen og
*forsøker* å sende; lykkes det ikke, står `delivery_status` som `failed` med en
`delivery_error`. SMS sendes ikke i det hele tatt (utsatt til v2), så et
telefonnummer gir alltid `failed`.

Derfor to utfall i UI-et: levert gir en kvittering, ikke levert gir en dialog
med årsaken og **«Del lenken»** (`ACTION_SEND`). Serveren returnerer `url` i
begge tilfeller nettopp for dette. En invitasjon som ikke ble sendt er ikke
tapt — men den må vises som noe brukeren må gjøre noe med.

422 fra serveren behandles som «ugyldig adresse eller nummer», ikke som en
nettverksfeil.

### Fjern medlem

`DELETE /v1/teams/{id}/members/{member_id}` med den **interne** `user_id` fra
`members[]`. Bekreftelse med advarselstrekant først; lista hentes på nytt etter
svaret framfor å fjerne raden lokalt.

**De to tomme tilfellene er ikke det samme**, og sies ikke likt: medlemslista er
ikke *hentet* («må hentes før noen kan fjernes»), eller den er hentet og
inneholder bare deg («ingen andre medlemmer å fjerne»).

### `capture_trigger` sendes nå

Issue #11 ble lukket 2026-08-22. Feltet er skrevet i køfila siden v0.29, men
først sendt nå — uten det når ÅP-K1-målingen aldri basen.

**Det utelates når køfila ikke har det.** Serveren lagrer utelatt felt som NULL,
og NULL betyr «ikke oppgitt» — ikke `auto`. Køen kan inneholde filer fra
v0.29–v0.34, der klienten *hadde* timeout-capture men ikke sendte feltet; de
radene skal forbli ubesvarte. Å fylle dem med `auto` ville vært å påstå noe vi
ikke vet, i nøyaktig det datasettet ÅP-K1 skal måles på.

### Ikke sluttestet

**Alt som krever to konti:** at invitasjonen kommer fram, at lenken kan
aksepteres av mottakeren, at et fjernet medlem faktisk forsvinner fra *deres*
lagliste, og at varselet om fjerning kommer fram.

Testbart alene: at invitasjonen sendes (kvittering eller del-lenke-dialog), at
knappen ikke lenger toaster, og at «fjern medlem» sier fra når det ikke er noen
å fjerne.

---

## v0.34 — lagsiden krasjet ved andre tegning

**v0.33 krasjet hver gang et lag ble åpnet.** Feltrapport 2026-08-23: laster-vindu,
tilbakesprett til profilen, og etter et par forsøk Androids «Bestefar closed
because this app has a bug».

### Årsaken

`Ui.scroll` gjorde et rent `addView(content)`. I `TeamPageActivity` bygget
`rebuild()` en **ny** ScrollView hver gang:

```
root.removeAllViews()               // ScrollView løsnes fra root …
root.addView(Ui.scroll(this, content))   // … men holder fortsatt `content`
```

`root.removeAllViews()` fjerner ScrollView-en fra roten, men den forblir
`content`s forelder. Andre tegning kaster derfor
`IllegalStateException: The specified child already has a parent`.

**Fella lå latent så lenge skjermen bare ble tegnet én gang.** v0.33 la inn
detalj-kallet, og da kjørte `rebuild()` alltid minst to ganger per åpning — én
fra `onCreate`, én fra svaret. Feilen var altså ikke i det nye kallet; det nye
kallet gjorde en gammel felle til normaltilfellet.

### Fikset to steder, med vilje

- **`TeamPageActivity` lager ScrollView-en én gang** og gjenbruker den.
- **`Ui.scroll` løsner `content` fra en tidligere forelder først.** Det fjerner
  hele klassen, ikke bare dette tilfellet: åtte andre steder kaller den samme
  hjelperen. De er sjekket og er trygge i dag fordi de bygger et ferskt view
  hver gang — men en hjelper som krasjer andre gang den brukes er en felle, og
  den neste som gjenbruker et felt ville gått i den samme.

Ingen funksjonell endring utover det. v0.33s medlemsliste, «(Du)»-merking og
ledergating er uendret — de var aldri synlige, siden skjermen krasjet før den
rakk å tegne dem.

---

## v0.33 — medlemsliste, «(Du)» og ledergating (steg 1 ferdig)

Andre halvdel av steg 1. Ble mulig da backend lukket **issue #14** i `f2a7ee2`.

### Gjenkjenning på `public_id`, aldri på navn

Backend la til to felt, og de svarer på hver sin halvdel:

| Felt | Svarer på |
|---|---|
| `my_role` | hva *jeg* er — `leader`, `member` eller `null` |
| `members[].public_id` | hvilket *element* som er meg |

`public_id` er den eneste bruker-ID-en klienten kjenner om seg selv; den kommer i
innloggingssvaret og ligger i `Store.accountPublicId`.

**«(Du)» matches derfor på `public_id`.** Alternativet — å matche visningsnavn —
ville virket i de fleste lag og feilet stille i akkurat de der to heter det
samme, med feil person merket «(Du)». Det er ikke en feil noen ville sett.

`members[].user_id` er fortsatt den interne UUID-en, og brukes ikke til
gjenkjenning: den er formen `DELETE …/members/{id}` og `POST …/leaders/{id}`
tar imot. Begge står side om side til hele flaten går over på `public_id` i steg
4 (`backend/KONTRAKT.md` §6). `Member.userId` bæres derfor med, klar til steg 2.

### Ledergatingen var feil, ikke bare umulig

Fram til nå leste den `has_leader` — altså **«laget har en leder»** behandlet som
**«jeg er lederen»**. Alle i et lag med leder fikk redigeringsmenyen: endre navn,
fjern medlem, overfør lederskap. Nå leser den `my_role`.

`leaders[]` brukes bevisst ikke; den er interne `user_id`-er og er ikke ment for
gjenkjenning.

**Er rollen ukjent, vises ingen av knappene.** Ikke «Rediger lag», ikke «Velg
leder». Vi vet ikke hva brukeren har lov til, og å gjette gir enten en meny som
ikke virker eller en knapp som mangler.

### Medlemslista skiller tre tilstander

`members(t)` returnerer **`null` når lista ikke er hentet**, ikke en tom liste.
Visningen skiller «henter …», «kunne ikke hentes» (med «Prøv igjen») og «laget
har ingen andre medlemmer ennå». Karusellen og «Velg leder» åpner ikke i det
hele tatt uten hentet liste — det finnes ingen medlemmer å bla i.

Som i `LagActivity`: bare et vellykket svar får erstatte laget, så en feilet
henting kan ikke gjøre et lag med medlemmer om til et uten.

### Kjent regresjon, og hvorfor den er akseptert

Karusellens venne-detaljer (hjemkommune, telefon, øvelsesskudd) vises ikke
lenger. Oppslaget er `store.friends().filter { t.id in it.teamIds }`, og
`t.id` er nå en server-ID mens `Friend.teamIds` er lokale — de kan ikke matche.

Det er riktig tilstand og ikke et tap: lokale lag migreres ikke, så det finnes
ingen ekte venner knyttet til et serverlag. Venner blir serverbaserte i steg 4
(ÅP-U31), og ÅP-U32 beskriver hva medlemsprofilen da skal vise.

### Ikke sluttestet

Alt som krever to konti: at et lag med flere medlemmer tegnes riktig, at
«(Du)» treffer riktig person, og at et vanlig medlem ikke får
redigeringsmenyen. Med én konto kan bare lagleder-tilfellet ses.

---

## v0.32 — lagene er serverens (steg 1 av 4)

Første halvdel av å koble lag- og venneflaten til backend. **Delt opp for å
kunne verifiseres stegvis**; denne runden dekker oppretting og listing, og er
den som skal testes mot en ekte server før mer bygges oppå.

### Det fantes ikke noe nettverkslag for lag

Backend har 22 ruter under `/v1/teams/*` og `/v1/friends/*`. Klienten kalte
ingen av dem (ÅP-U29). Lagene var lokale, med UUID-er serveren aldri hadde sett,
så ingen rute med `{team_id}` kunne brukes i det hele tatt.

`Teams.kt` er nytt: `list`, `details`, `create`.

### Utfallet er en type, ikke en tom liste

Alt i `Teams` returnerer `Utfall`: `Ok` / `Feil(code, retryable)` /
`IkkeInnlogget`. Det er **bevisst ulikt** `Messages.fetch`, som svarer med tom
liste på alt som går galt.

For meldingskøen er det riktig — en kø som ikke lot seg hente er ikke noe
brukeren skal forstyrres med. **For lag er det feil.** «Laget ditt har ingen
medlemmer» og «vi fikk ikke kontakt» er to helt ulike beskjeder, og den første
er skremmende når den er usann. En `emptyList()` kan derfor ikke oppstå ved en
feil her.

Samme skille i modellen: **`Team.members` er `null` når lista ikke er hentet**,
ikke tom. `GET /v1/teams` gir bare `member_count`; medlemmene kommer først fra
detaljruta. `null` utelates fra JSON, så skillet overlever bufferet.

### Fire tilstander som ikke ser like ut

`LagActivity` skiller henter / tom (serveren svarte) / feil / ikke innlogget.
Ved feil vises **bufret liste med tydelig merknad** og en «Prøv igjen»-knapp, og
et avvist kall (ikke-`retryable`) formuleres annerledes enn et som ikke kom
fram.

**Bare et vellykket svar får røre bufferet.** En feilet henting kan ikke tømme
den lokale lista — det var nettopp slik manglende nett ville sett ut som «lagene
er slettet».

### To feil kartleggingen fant på veien

- **«Jeg vil be leder opprette et lag» opprettet et lag.** Alle tre
  rollevalgene gikk til samme kode. Det tredje er en forespørsel til en annen
  person; det oppretter nå ingenting og sier fra.
- **`kind` er påkrevd av serveren og hadde ingen UI.** Lagt inn et valg
  jaktlag/skytterlag mellom rolle og navn.

### Ikke sluttestet, og hva som gjenstår

**Ingenting i denne runden er kjørt mot en ekte server fra klienten.** Det er
runden som skal testes: opprett lag, se det i lista, og fremkall feiltilstandene
(flymodus, utlogget).

**Medlemslista på lagsiden er ikke konvertert.** Den er blokkert av
**issue #14**: `members[]` bærer `user_id` (intern UUID), mens klienten bare
kjenner sin `public_id`, så den kan ikke kjenne igjen seg selv. Det stopper
«(Du)»-merkingen og ledergatingen. Lagsiden beholder derfor dagens gating på
`has_leader`, som behandler «laget har en leder» som «jeg er lederen» — upresist
på nøyaktig den måten issuet beskriver, men uendret fra før.

Lokale lag fra tidligere versjoner **migreres ikke** (eierbeslutning
2026-08-22). Delingsmodellen og vennemodellen er besluttet og skrevet ned som
ÅP-U30 til ÅP-U33, men bygges i steg (4).

---

## v0.31 — «Overfør laget» sluttet å slette laget

Første del av å koble lag- og venneflaten til backend. Delt opp med vilje;
dette er den ene delen som **fjernet et datatap**, og den står derfor alene.

### Hva som var galt

«Overfør lederskap» slettet laget lokalt og viste en kvittering. Ingen
overføring skjedde noe sted — brukeren mistet laget sitt og fikk beskjed om at
det ventet på backend. Det var galt på to måter mot `backend_spec.md` §11:

- **Ingenting skal slettes.** Lederskapet flyttes, og den gamle lederen blir
  værende som vanlig medlem.
- **Knappen skal starte en forespørsel, ikke fullføre et bytte.** «Ingen skal
  våkne opp som lagleder uten å ha sagt ja» — rollen settes først når den valgte
  bekrefter.

Det fantes dessuten en andre slettesti: hadde laget *ingen* andre medlemmer,
slettet den samme funksjonen laget uten å spørre om noe som helst.

### Hva som er gjort

`chooseLeaderThenLeave` → `offerLeadership`. Sletter ingenting, avslutter ikke
skjermen, og sier rett ut at ingenting er endret. Tomt lag gir nå en forklaring
i stedet for en sletting.

Strengen `team_transfer` het «Overfør lederskap **og forlat**» og kodet dermed
den feilen den selv beskrev; den heter nå «Overfør lederskap».

Menyvalget «Overfør lederskap» pekte på `chooseLeader`, som er §11-**avstemningen**
(«Velg leder» når laget står uten leder). To ulike flyter delte funksjon; de er
skilt nå. `chooseLeader` beholder sin egen inngang.

### Det som fortsatt ikke er koblet, og hvorfor

Kallet til `POST /v1/teams/{id}/leaders/{member_id}` er **ikke** lagt inn, og
kunne ikke legges inn: `Team.id` er en lokal UUID, klienten har aldri kalt
`POST /v1/teams`, og `Team` har `memberCount: Int` i stedet for en medlemsliste
— det finnes ingen `member_id` å sende.

**Det gjelder hele familien.** Backend har 22 ruter under `/v1/teams/*` og
`/v1/friends/*`; klienten kaller ingen av dem. Ført som **ÅP-U29**, som også
sier hva som må komme først: laget må opprettes på serveren og medlemslisten
hentes derfra før noen rute med `{team_id}` eller `{member_id}` kan brukes.

Knappen er altså fortsatt uten ledning — men den lyver ikke lenger, og den
ødelegger ikke noe.

---

## v0.30 — to rettelser fra enhet

Begge er tilbakemeldinger fra kjøring på telefon etter at v0.29 var sendt ut.

### Skivevisningen var speilvendt om den horisontale aksen

Ikke ny i v0.29 — feilen har ligget der så lenge `TargetView` har tegnet skudd.
Den ble sett nå fordi den ikke fulgte telefonens orientering, og altså hverken
var EXIF eller sensorrotasjon.

`TargetView` tegnet `y = cy − r·sin(theta)`, med et fortegnsbytte som forutsatte
at `theta` var matematisk (y oppover). KDoc-en sa det rett ut: «theta-konvensjon
**antatt** matematisk». Antakelsen var feil, og et treff over senter ble tegnet
under.

**Første spørsmål var om feilen lå i dataene eller i opptegningen** — en
fortegnsfeil rettet to steder gir riktig bilde og feil data, og `theta` går til
backend som forskningsmateriale. **Konvensjonen er ikke dokumentert**
(`bestefar_ffi.h:39` sier i sin helhet `double theta; /* radianer */`), så den
måtte måles. Minste kvadrat på de fem treffene fra
`bestefar_cli Testsett/C1.jpg`, med senter og skala som ukjente:

| Antatt konvensjon | RMS | k (px per ringsteg) |
|---|---|---|
| y **nedover** (bildekoordinater) | **1,2 px** | **91,9** |
| y oppover (matematisk) | 70,5 px | 58,4 |

Kalibrert `delta_px` var 94,0, så bare den første stemmer. `theta` er
`atan2(y − cy, x − cx)` med y nedover — nøyaktig hva `scoring.cpp:13` regner ut.

**Dataene var altså riktige hele tiden. Feilen lå bare i opptegningen**, og er
rettet der: begge aksene er nå rene plusstegn, siden skjermens y også peker
nedover. Ingen kjerneendring, ingen kompensasjon.

#### Presisering etter at kjernen svarte (issue #12, lukket 2026-08-22)

Teksten over sa opprinnelig at `theta` er «i samme koordinatsystem som
`x_px, y_px`». Det er **for sterkt**. Riktig er *samme aksekonvensjon, ikke
nødvendigvis samme ramme*:

- `theta` og `r_rel` regnes i **analyserammen**, før kjernens interne skjerm-
  og perspektivretting.
- `x_px/y_px` transformeres **tilbake** gjennom den inverse av den rettingen.
- Rammene faller sammen når ingen retting ble utført, og divergerer generelt
  når telefonen var skjeviholdt.

Kjernen advarer derfor eksplisitt mot å **rekonstruere `x_px/y_px` fra
(senter, `r_rel`, `theta`)** — de to er uavhengige avlesninger av samme treff,
ikke et polar/kartesisk-par i samme ramme.

**Det svekker målingen over som bevis, og det bør stå.** RMS på 1,2 px
forutsetter at de to rammene faller sammen, og det gjorde de nettopp fordi
`Testsett/`-bildene er rektifiserte. Metoden generaliserer altså ikke til et
skjeviholdt bilde. Fortegnsfunnet står — kjernen bekreftet det uavhengig — men
det som er verifisert er *konvensjonen*, ikke at rammene er én og samme.

Rettingen i `TargetView` er upåvirket: den bruker bare `r_rel`/`theta`, i sitt
eget skiverom, og blander dem aldri med `x_px/y_px`.

`Stats.kt` bruker også `cos/sin(theta)`, men er sjekket og upåvirket:
`biasAndSpread` bruker bare vektorens lengde, og `biasVector` konsumeres kun av
`similarBias`, som regner differanse og lengder — speiles begge vektorene likt,
endres ingen av delene. Duplikatsjekken i `ResultActivity` regner avstand og er
også fortegns-invariant. Speilingen var isolert til `TargetView`.

**Årsaken er meldt som issue #12** (`kjerne`): kjernen gjør det riktige, men
kontrakten sier ikke hva den gjør. Feilen er av den snille sorten å se på —
riktig radius, riktig spredning, bare speilvendt — så det finnes ingen
feilmelding å lete etter.

### Tidsgrensen på auto-capture: 7 → 8 sekunder

7 s ble verifisert for kort på enhet 2026-08-21. Tallet er fortsatt valgt og
ikke målt, men nå justert på en observasjon i stedet for et anslag. Det hører
fremdeles hjemme i samme kalibrering som tersklene selv (ÅP-K1).

---

## v0.29 — et bilde som aldri tas, sier ingenting

### Tidsgrense på auto-capture

Utløser ikke gatingen innen **7 sekunder** fra første gatede frame, tar
`CaptureActivity` gjeldende ramme og kjører analysen på den likevel. Ingen
nedtelling, ingen visuell forskjell: samme grønne «Klar!»-ramme, samme blits.

Bakgrunnen er at gatingen nå feiler begge veier. Den er ukalibrert og bevisst
løsnet fordi den var treg på banen (ÅP-K1), og resultatet er at et vitrineskap
utløste capture 2026-08-21 mens et skjermbilde av en skive aldri gjorde det.

**Det som gjorde dette verdt en runde er ikke den tapte scannen, men den tapte
kunnskapen.** To helt ulike tilstander ga samme observasjon — ingenting:

- gatingen slapp aldri bildet gjennom, og vi vet da ingenting om kjernen
- kjernen kjørte og feilet, og vi vet at pipelinen ikke holdt

Med tidsgrensen blir de skillbare. **Lykkes analysen etter en timeout, er det
ikke en feil — det er måledata om at tersklene er for strenge**, og det er
nøyaktig det ÅP-K1 mangler. Feiler den, er det en ordinær feilet analyse.

### Ingen kjerneendring, og ingen omgåelse av tilstandsmaskinen

`bf_analyze` er en egen FFI-inngang som tar piksler (`bestefar_ffi.h:62`) og har
aldri gått gjennom `BfAutoCapture`. `takeStillAndAnalyze` kalte den direkte også
før; gatingen avgjorde bare *når*. Tidsgrensen er en andre utløser til det samme
kallet, så `autocapture.cpp` er urørt og ingen probe blir løyet om.

### Donasjonen merkes lokalt — men ikke på ledningen

Sidecar-JSON-en får `capture_trigger` ∈ {`auto`, `timeout`}. Feltet **sendes
ikke**: hverken en ny `tag`-verdi eller et nytt multipart-felt er avtalt, og det
er meldt som **issue #11** (label `backend`). Begge gjetningene ville sviktet
stille — en ukjent `tag` gir 422, som ikke er `retryable` og dermed dropper
donasjonen; et ukjent skjemafelt gir 201 og forsvinner. Se `KONTRAKT.md` §2.

### Kalibreringsvisningen er borte fra scan-vinduet

`debugText` la elleve live probe-verdier over kamerabildet — et
kalibreringsverktøy som ble stående på i produksjon. Verdiene logges fortsatt
per frame (`BestefarCapture`, `probe roi=…`), der de hører hjemme.

### Kjent, og ikke løst

**7 sekunder er valgt, ikke målt.** Det er lenger enn en normal capture bruker
på banen og kort nok til at brukeren ikke gir opp, men tallet hører hjemme i
samme kalibrering som tersklene selv (ÅP-K1). Tidsgrensen fjerner heller ikke
falske positive — et vitrineskap utløser fortsatt gatingen på 7 sekunder eller
mindre. Den fjerner bare de falske negative.

---

## v0.28 — donasjonen er bildet kjernen så, ikke en omkoding av det

Nå som feilanalysebildene faktisk lagres og skal brukes som treningsdata for
kjernen (ÅP-U14), er det verdt å vite hva de er.

### Køfila er kameraets originalbytes

`takePicture` gir rå JPEG. Kjernen får aldri den fila — den får dekodede,
roterte piksler. Fram til v0.27 skrev vi køfila med `bmp.compress(JPEG, 92)` av
akkurat de pikslene, altså en **andre generasjons JPEG**: samme motiv, samme
oppløsning, men ett ekstra sett komprimeringsartefakter. Det spilte ingen rolle
da fila bare var input til OCR. Som treningsdata er det en felle — en detektor
finstilt på omkodede bilder blir finstilt mot artefakter den aldri møter i
drift, siden kjernen i drift ser dekodingen av kameraets egen JPEG.

Nå skrives originalbytene uendret, og `Sync.queue` kopierer som før byte for
byte. Det er ett komprimeringssteg mindre i hele kjeden.

**Konsekvensen står i `android/KONTRAKT.md` §2:** de sju bildene som allerede
ligger i R2 er andregenerasjons, alle senere er første. Brukes settet under ett,
må forskjellen være kjent.

### Bildet identifiseres, ikke bare rekkefølges

Cache-fila het `last_capture.jpg` og ble overskrevet ved hver scan. Koblingen
mellom et resultat og «bildet som hører til» hvilte dermed på at donasjonen ble
køet før neste scan. Ingen konkret vei snudde de to, men en identitet er sikrere
enn en rekkefølge: fila heter nå `capture_<ts>.jpg`.

Effekten er at den verste utgangen ikke lenger finnes. Før kunne en foreldet sti
peke på **et annet bilde**, og donasjonen ville båret feil bilde til riktige
poeng — feil treningsdata, uten noe som så galt ut. Nå finner den ingen fil, og
`Sync.send` kaster elementet. Fravær i stedet for feil.

Cachen ryddes ved hver kapring, så bare én original (6–7 MB) ligger der om
gangen.

### OCR må få rotasjonen nå

Originalen er i sensororientering; det roterte bildet fantes bare som omkoding.
`OcrVerifier.verify` tar derfor `rotationDegrees` og gir den til ML Kit, som
roterer selv. **Uten den ville OCR lest et sideveis bilde, ikke funnet noen
poengliste, og svart `Inconclusive`** — «fant ingenting å sammenligne med», som
ser nøyaktig ut som en dårlig skjermavlesning. Hele antallskontrollen fra v0.27
hviler på at OCR faktisk leser, så den stille veien var den farlige her.

### Rettet: en kommentar som lovet for mye

Kommentaren over råbytene sa at de «lagres UENDRET, saa PC-analysen ser noeyaktig
det kjernen saa». Det gjaldt galleri-kopien, men sto rett over både den og
donasjonsveien — og for donasjonen var det ikke sant. Den sier nå hva hver av de
tre veiene faktisk får.

### Åpent etter denne runden

- **ÅP-U16 — marginen.** Originalene er 6–7 MB mot `MAX_UPLOAD_BYTES` på 8 MiB.
  Klienten sjekker før den køer, så en for stor fil gir en `Log.w` og ingen
  donasjon, ikke en 413. Et kamera med større sensor kan slutte å bidra stille.
  **Regnes ikke som løst før det er målt på flere telefoner.**
- **ÅP-U15 — personopplysninger.** Skjermen kan i stevnesammenheng vise navn og
  medlemsnummer. Øvingsbruk er avklart; stevnetilfellet er ikke.
- **Orienteringen krysser ikke ledningen.** Poengene er radier og dermed
  rotasjonsuavhengige, så bare bildets egen orientering er berørt. Trenger
  treningen den eksakte, er det et nytt felt og en ny avtale med backend.

## v0.27 — en serie kan ikke ha flere treff enn den kan ha skudd

Detekterte treff hadde ingen øvre kontroll. `BF_MAX_HITS` (32) er en
bufferstørrelse, ikke et antall som er mulig — en serie er 0–10 skudd — og
klienten viste det kjernen fant, stigende, uten å telle. Tretten treff så ut
som en serie på tretten skudd. Over-deteksjon er meldt fra felt
(`backend_spec.md` §8): doble merker og mistenkt kamerabevegelse.

Kontrollen hører hjemme her: kjernen ser bare bildet, klienten ser bildet **og**
poenglista fra skjermen.

### Ulikt antall er et avvik, ikke «kunne ikke sammenlignes»

- `OcrVerifier` returnerte `Inconclusive` når OCR leste et annet antall poeng
  enn kjernen fant treff — altså nøyaktig den situasjonen som er mest alvorlig,
  behandlet som fravær av informasjon. Nå er den `CountMismatch`, og **retningen
  følger med**, fordi de to retningene er to ulike feil:
  - **Færre detekterte enn OCR-poeng** — skjulte treff, to skudd i samme hull.
    OCR-presedens løser det: poengene og summen blir riktige.
  - **Flere detekterte enn OCR-poeng** — over-deteksjon. Her kan OCR-presedens
    ikke redde poengene, for det overtallige treffet finnes ikke; det må ut.
- Brukeren får de to forklart hver for seg. De så like ut før («appen klarte
  ikke å se poengene riktig»), og de krever motsatt handling.
- **Leser OCR flere enn 10 tall, er settet ikke poenglista** — da har
  heuristikken plukket opp tall fra resten av skjermen, og vi har ingen fasit.
  Samme domenegrense, brukt på begge sider.

### Å lagre de leste poengene rydder faktisk opp

`applyScores` antok stilltiende like lange lister (rangparing indeks for
indeks). Nå parer hvert poeng seg med det nærmeste ubrukte treffet, og
overskuddet håndteres i den retningen det peker:

- **Overtallige treff blir stående uparet og følger ikke med i serien.**
  Skjermen sier at skuddet ikke finnes, og da skal det ikke lagres.
- **Et poeng uten treff lagres uten posisjon** (`Shot.NO_POSITION`, `rRel < 0`).
  Summen blir riktig, og geometrien later ikke som den vet hvor skuddet traff:
  `TargetView` tegner ikke merket, og σ, bias og spredning hopper over det.
  Alternativet — å plassere det skjulte skuddet oppå naboen — ville krympet
  gruppa med et punkt vi har funnet på.

### Uten fasit er 10 en hard grense

- Leverte kjernen flere enn 10 treff og OCR ga ingen poengliste, lagres serien
  ikke. Vi vet at minst ett merke ikke er et skudd, men ikke hvilket, og en
  liste vi vet er feil skal ikke kunne bli en serie i loggen.
- Skjermen sier hva som ble funnet og hvorfor det ikke går, og tilbyr **Scan på
  ny**. Bildet kan sendes til feilanalyse med tagg `rejected` og
  `status_code = 0` — kjernen var fornøyd, det var klienten som sa nei. De to
  feltene sammen skiller de to avvisningene (`android/KONTRAKT.md` §2).
- Er OCR-lista der, slår `CountMismatch` inn først, og da kan brukeren faktisk
  redde serien. Grensa er siste utvei, ikke førstevalget.

### Verifisert i felt 2026-08-15: gjenoppretting over Google-innlogging

Ikke en endring i v0.27, men prøvd første gang med den, og den avgjør tre
påstander som til nå bare var lest ut av kode:

1. Kopi tatt med **v0.25** på en Google-innlogget konto.
2. v0.25 avinstallert, **v0.27** installert. **Appen var tom — kontrollert før
   noe ble hentet.** Med `allowBackup="true"` ville dataene vært der alt; det er
   dette steget som gjør resten av testen gyldig (`android/ARCHITECTURE.md`).
3. Innlogging med Google, gjenoppretting valgt, **kopiens dato kontrollert i
   dialogen** før overskriving — lesingen skilt fra skrivingen, som v0.25 krevde.
4. Dataene kom tilbake og ble kontrollert.

I samme runde ble en gjenoppretting **avbrutt** mot en konto med data, og de
lokale dataene sto igjen urørt. v0.25-fiksen er dermed bekreftet på enhet.

Følgene: Androids automatiske kopi er faktisk av, vår gjenoppretting virker på
tvers av versjoner (v0.25-blob lest av v0.27), og ekte Google-innlogging virker
ende-til-ende — det siste lukker ÅP-E4, der forveksling av web- og
Android-klient-ID ikke kunne skilles på annen måte enn nettopp dette.

Ikke avgjort: om nøkkelen kom fra deponeringen eller fra Block Store (ingen
gjenopprettingskode ble tastet, og `BackupKeys.resolve` prøver begge), og om
kopien ble tatt manuelt eller av førstegangstilbudet.

### Ikke i denne runden

Dedupliseringen hører hjemme i CV-kjernen — den ser hullene og kan slå sammen
doble merker. Den krever testbilder av over-deteksjon, som ikke finnes ennå;
`rejected`-donasjonene over er nettopp materialet som skal til. Ført som
ÅP-U14.

## v0.26 — deponering på som standard, Androids automatiske kopi av

To endringer i rekkefølge: den andre fjerner et sikkerhetsnett, så den første
måtte være på plass først.

### Nøkkeldeponering er på som standard

- Begrunnelsen er §7.3-regelen om at sikkerhet gis usynlig framfor som et valg.
  Brukerne er jegere, ikke teknologer, og forventningen etter innlogging er at
  dataene er trygge. Sikkerhet som må velges, blir ikke valgt.
- **Teksten sier hva som byttes**, både ved første kopi og i innstillingene:
  nøkkelen ligger hos oss, så vi — og den som bryter seg inn hos oss — kan låse
  opp kopien. For jaktdata er det en reell avveining, ikke en formalitet.
- **Slår brukeren det av, vises koden der og da**, med den avkryssingen som
  allerede fantes, og med en tekst som sier at koden nå er eneste vei tilbake.
  Koden vises **før** nøkkelen slettes hos oss — den rekkefølgen er den eneste
  som ikke kan ende med at brukeren står uten begge deler.
- Avbryter brukeren kodedialogen, blir bryteren stående på. Ingenting er endret,
  og skjermen skal ikke påstå noe annet.
- En bruker som *har* slått den av, blir stående av: den lagrede verdien vinner
  over standardverdien.

### `android:allowBackup="false"`

- **Verifisert hva som sto:** `allowBackup="true"` uten `dataExtractionRules`
  eller `fullBackupContent`, altså standardomfang — hele `filesDir`,
  `shared_prefs` og `databases`. Konkret `hunts.json` med art, sted,
  koordinater og utfall, køede skivebilder, og alle innstillinger. Hos Google, i
  klartekst.
- **Grunn 1:** det motsier hele backup-designet. Vi krypterer bloben nettopp
  for at serveren ikke skal kunne lese jaktloggen, mens den samme loggen lå
  ukryptert hos en tredjepart uten at noen hadde spurt.
- **Grunn 2:** den gjorde gjenopprettingstestene verdiløse. Data som kom tilbake
  etter reinstallering av v0.25 kan like gjerne ha vært Androids verk som
  appens.
- **Rettelse til v0.22:** begrunnelsen der — at `backupEscrow` ikke overlever en
  reinstallasjon — holder ikke når Androids kopi er på. Rettelsen var likevel
  riktig, men av en sterkere grunn: serverens `escrowed` er autoritativ uansett
  hva som skjer med lokale preferanser.
- Prisen er akseptert: bytter man telefon uten å ha tatt en kopi i appen, er
  dataene borte. Motvekten er at kopi tilbys ved første innlogging og at
  deponering nå er på. Begrunnelsen står i `android/ARCHITECTURE.md` og i
  manifestet, så den ikke slås på igjen av noen som ser en manglende
  sikkerhetskopi.

### Også

- **0 serier og 0 jaktposter vises som dialog, ikke toast.** En bruker uten
  logcat skal se det samme som logglinja sier, og et overraskende utfall
  fortjener mer enn en melding man kan gå glipp av.

## v0.25 — en gjenoppretting kan ikke lenger slette data i stillhet

Etter datatap i felt: første gjenoppretting noensinne (v0.24) ga tilbake
visningsnavnet, og slettet serier og jaktlogg.

- **Gjenopprettingen er delt i to.** `hentOgLes` laster ned, dekrypterer og
  **leser** kopien uten å skrive noe; `skriv` kalles først når noen har sett på
  innholdet. Før dette fantes det ikke et øyeblikk mellom «vi vet hva kopien
  inneholder» og «det lokale er overskrevet».
- **En tom kopi får ikke erstatte data som finnes.** Er kopien uten serier og
  jaktposter mens telefonen har noen, må brukeren bekrefte — med tallene på
  skjermen: «Kopien inneholder ingen serier … På denne telefonen ligger 42.»
  Avbryt er standardvalget.
- **Poster som ikke lot seg lese, telles og meldes.** De ble tidligere logget
  per post og ellers svelget, så en kopi der *alt* feilet ble skrevet som en
  vellykket gjenoppretting av ingenting. «Kopien var tom» og «vi klarte ikke å
  lese den» er ikke samme sak, og skal ikke se like ut.
- **Resultatet sier hva som kom tilbake:** «Gjenopprettet: 42 serier og 7
  jaktposter», ikke bare «gjenopprettet».
- **Ingen kopi av ingenting.** Førstegangstilbudet etter innlogging (v0.21) tok
  øyeblikksbilde uten å sjekke om det fantes noe å ta vare på. Logget man inn
  før første serie, la vi en tom kopi på serveren som så ut som en
  sikkerhetskopi helt til noen gjenopprettet fra den. Tilbudet hoppes nå over
  når det ikke er noe å kopiere.

### Tre mindre funn fra samme økt

- **`series_id` var filnavnstammen**, `{uuid}_{tag}` — 49 tegn mot serverens
  `VARCHAR(36)`. Serveren svarte 500, som er `retryable`, så køelementet ble
  stående og prøvd i det uendelige mot en feil som aldri kunne gå bra. Nå sendes
  UUID-en alene, og heller ingenting enn noe for langt: feltet er valgfritt.
- **Bildegrensen sjekkes før noe køes.** Et 11 MB bilde ble kopiert inn i
  appens filkatalog og lå der til neste tømming, for så å bli avvist. Grensen er
  serverens (`MAX_UPLOAD_BYTES`, 8 MB); allerede køede storfiler kastes ved
  sending i stedet for å lastes opp først.
- **Trykk utenfor et tekstfelt tar nå fokus ut av det.** Visningsnavnet sendes
  ved fokustap, så uten dette kom moderasjonssvaret aldri mens brukeren så på
  feltet — hele poenget med å sende der.
- Kontoraden faller tilbake på «Logget inn som \<adresse\>» når leverandøren er
  ukjent. En økt startet før v0.24 har hverken adresse eller leverandør lagret;
  den raden fylles først ved neste innlogging.

## v0.24 — «Logget inn med Google som ola@gmail.com»

Backend rettet #7 og #8; dette er klientsiden.

- **Kontoraden viser nå hvilken konto økten tilhører**, som en egen linje under
  kontonavnet. To forskjellige ting, to forskjellige linjer: visningsnavnet er
  det vennene ser, adressen er hvilken konto *du* er logget inn med, og den
  vises kun for deg.
- **Adressen kommer fra tokenparet**, ikke fra ID-tokenet. Kontoen kan være
  slått sammen på verifisert e-post, og da er adressen man nettopp logget inn
  med ikke nødvendigvis den økten er knyttet til. Serveren svarer med
  identitetens.
- **`email` overskrives aldri med tomt.** `null` betyr «serveren vet ikke» — økt
  startet før kolonnen fantes, eller Apple med skjult e-post — ikke «adressen er
  borte». Uten den regelen ville linja tømt seg selv ved første fornyelse, som
  er nettopp det backend la inn en kolonne for å unngå. Verifisert at `/refresh`
  bærer identiteten videre (`auth.py`, `forny` → `_start_oekt(…, oekt.identity)`).
- **Leverandøren huskes lokalt.** Tokenparet har ingen `provider`, og trenger
  ikke ha det: hvilket endepunkt klienten kalte er klientens egen kunnskap om
  sitt eget kall. Økten er knyttet til én identitet og fornyelse bytter den
  ikke, så verdien holder økten ut. Settes først når økten er lagret, tømmes ved
  utlogging.
- **Mangler adressen, vises bare leverandøren; mangler begge, står det
  ingenting.** En halv setning om hvilken konto du er logget inn med er verre
  enn ingen.
- `accountEmail` og `accountProvider` er unntatt sikkerhetskopien. Kopien kan
  gjenopprettes på en telefon som er logget inn som noen andre, og «Logget inn
  som» skal ikke komme fra kopien. Begge fylles uansett ved hver innlogging og
  hver fornyelse.

**Eksisterende kontoer beholder navnet de har.** `_finn_eller_lag_bruker`
returnerer tidlig for en identitet som finnes, og rører ikke `display_name` —
det nye navnet fra ID-tokenet gjelder bare kontoer som opprettes etter
rettelsen. Det er riktig: å overskrive navnet ved hver innlogging ville stille
tilbakestilt et navn brukeren selv har satt. Konsekvensen er at en konto som
allerede fikk lokaldelen som navn, beholder den til brukeren endrer den — og
veien til å endre den kom i v0.23.

## v0.23 — visningsnavnet sendes faktisk til serveren

- **Feltet som het «Visningsnavn» ble aldri sendt noe sted.** Det skrev til en
  lokal verdi brukt på venne- og lagskjermene, mens serveren hadde sitt eget
  `display_name` — det vennene faktisk ser — som brukeren ikke hadde noen vei
  til å endre. To navn, og det som het «Visningsnavn» var det ingen andre så.
- **`PUT /v1/profile` kalles nå**, ved fokustap og ved at skjermen forlates.
  Ikke per tastetrykk: det ville vært ett kall per bokstav.
- **Avvisning vises der og da.** Moderasjonen er synkron, så svaret er endelig
  når det kommer: godkjent og lagret, eller avvist og ikke lagret. Serverens
  egen begrunnelse vises ordrett — den er skrevet for å leses av brukeren.
- **Ingen «venter på moderasjon»-tilstand.** `moderation.review` returnerer bare
  `approved` eller `rejected`, aldri `pending`, og den manuelle køen finnes ikke
  (ÅP-B8). Serverens `advarsel`-felt for den tilstanden er i praksis død kode og
  leses ikke av klienten.
- **Et avvist navn blir ikke stående i feltet.** Serveren lagret det ikke, så
  feltet settes tilbake til navnet som faktisk gjelder.
- Innlogget fylles feltet fra serverens navn, ikke fra den lokale verdien.

Blokkert på backend, meldt som issue: **#7** (Google-innlogging bruker
e-postens lokaldel som visningsnavn i stedet for `name`-kravet i ID-tokenet) og
**#8** (innloggingssvaret mangler e-post, så «Logget inn med Google som
ola@gmail.com» kan ikke bygges uten at klienten gjetter halve setningen).

## v0.22 — gjenoppretting tilbys ved innlogging på eksisterende konto

Speilbildet av v0.21. Det er reinstallasjonen — ny telefon, tømt app — som gjør
at man logger inn på en konto man allerede har, og da ligger dataene på serveren
mens skjermen er tom.

- **`is_new = false` → `GET /v1/backup/meta`.** Finnes en kopi, tilbys
  gjenoppretting med **datoen** fra svaret. «Dette erstatter alt» er en annen
  beslutning når man vet om kopien er fra i går eller i fjor.
- **404, offline og 5xx gir ingen dialog.** En bruker uten kopi trenger ikke å
  få vite at funksjonen finnes akkurat da, og et oppslag som ikke nådde fram vet
  ingenting. Ber brukeren *selv* om gjenoppretting fra innstillingene, får de
  fortsatt beskjed — der er det et svar de har bedt om.
- **`escrowed` styrer om koden etterspørres.** Er nøkkelen deponert, hentes den,
  og brukeren ser aldri en kodedialog.
- **Én ekte feil rettet på veien:** `BackupKeys.resolve` sjekket den *lokale*
  bryteren `backupEscrow` før den spurte serveren om nøkkelmaterialet. Den
  bryteren ligger i app-preferansene, som er borte etter en reinstallasjon — så
  på en ny telefon sto den av, og deponeringen ble hoppet over i nøyaktig det
  scenarioet den finnes for. Serverens `escrowed` overlever telefonen; den
  lokale bryteren gjør det ikke. Et vellykket oppslag setter nå bryteren
  tilbake på, så innstillingssiden slutter å påstå noe annet enn det som er.
- Hele gjenopprettingsflyten er flyttet til `Dialogs` og deles av begge
  inngangene, så de to ikke kan drive fra hverandre.

## v0.21 — første sikkerhetskopi tilbys etter at kontoen er opprettet

- **`is_new` leses.** Feltet har ligget i innloggingssvaret siden v0.17 uten at
  noen brukte det. Det er det ene signalet som skiller «kontoen ble opprettet
  nå» fra «brukeren logget inn igjen», og dermed det ene øyeblikket appen vet at
  det finnes lokale data og ingen kopi noe sted. En bruker som logget inn og
  mistet telefonen dagen etter, hadde konto uten kopi — nøyaktig det kontoen
  finnes for å hindre.
- **Tilbudet kommer etter varseldialogen**, ikke samtidig. To vinduer som kappes
  om skjermen gir et «nei» til begge.
- **Gjenopprettingskoden vises før opplastingen**, ikke etter. En kopi på
  serveren som brukeren ikke har nøkkelen til, er det eneste utfallet som er
  verre enn ingen kopi.
- **Første visning krever avkryssing.** Dialogen kan ikke avbrytes, og knappen
  er deaktivert til brukeren har bekreftet at koden er skrevet ned et annet sted
  enn på telefonen. Ber brukeren *selv* om å se koden senere, er avkryssingen
  borte — da er den ren friksjon. `Store.backupCodeShown` var til nå et flagg
  som ble skrevet og aldri lest; nå styrer det dette.
- **Teksten sier hva som går tapt**, og at koden kan hentes fram igjen så lenge
  telefonen finnes. Det som ikke kan hentes igjen er koden til en telefon som er
  borte.
- Kodedialogen er flyttet fra `AvansertActivity` til `Dialogs`, siden to skjermer
  nå viser den.

## v0.20 — klienten rettet mot `contracts/openapi.json`

Første runde der klienten er gått gjennom mot den maskinlesbare kontrakten i
stedet for mot `backend_spec.md`. Alle ruter og verb stemte; fem avvik lå i
felter, parametere og grenser, og **alle fem var klientens feil**.

- **`client_ts` på `PUT /v1/backup` sendes som ISO-8601 med `Z`**, ikke lenger
  som epoke-millisekunder. Serveren tok imot begge, men ms-varianten hvilte på
  at parseren tolker store heltall som millisekunder og ikke som sekunder. Ble
  den tolkningen strengere, ville tidspunktet havnet titusener av år fram i tid
  og 409-vernet snudd — det ville sluppet gjennom nettopp den utdaterte enheten
  det finnes for å stoppe.
- **`app_version` sendes ikke lenger** på samme kall. Serveren tar ikke imot en
  slik parameter, og ukjente query-parametere forsvinner stille.
- **`schema_version` sendes nå**, fra `Backup.SNAPSHOT_VERSION`. Den er
  formatversjonen på innholdet, og serveren gir den tilbake i `/meta` så en ny
  telefon kan se om den kan lese kopien før den laster ned 16 MB.
- **Tilbakemeldingsskjemaet håndhever serverens lengdegrenser**: emne 200 tegn,
  melding 10 000, i selve feltet. `device_model` avkortes til 64. Uten det ga en
  telefon med langt fabrikant- og modellnavn 422 på hele tilbakemeldingen — og
  siden 422 ikke er 429, falt koden ut i mailto-grenen og åpnet e-postappen uten
  at noen skjønte hvorfor.
- **`client_ts` fra `/meta` leses med `isNull` først.** org.json gir strengen
  `"null"` for en JSON-null via `optString`, og feltet er nullable i skjemaet.
  Det virket, men bare fordi datoparseren feilet på riktig måte.

`device_id` sendes fortsatt ikke — hva ID-en skal være er et personvernvalg
like mye som et teknisk et. ÅP-U13.

---

# Del 1 — flyttet fra `docs/flytskjema.md`

### Nytt i v0.15

- **Sletting er soft-delete.** `deleteSeries`/`deleteHunts` setter `deletedAt`
  i stedet for å fjerne raden. Visningskoden ser ingen forskjell
  (`allSeries()`/`allHunts()` filtrerer), men `…Raw()` beholder gravsteinen så
  en gjenoppretting ikke legger inn igjen det brukeren har slettet.
- **Sikkerhetskopien er klient-kryptert.** `Backup.build()` → AES-256-GCM med
  nøkkel utledet fra en generert gjenopprettingskode; serveren lagrer bytes den
  ikke kan lese. Mister brukeren koden, er kopien tapt — og det står i dialogen.
- **🎛-ikonet.** Overalt der «Avanserte innstillinger» nevnes ligger det et
  equalizer-ikon som åpner siden direkte (`Ui.advancedIcon`).

### Nytt i v0.16

- **Nøkkelen til kopien søkes opp i tre lag** (`BackupKeys.resolve`): lokalt →
  Block Store → deponering hos serveren. Brukeren blir bedt om
  gjenopprettingskoden *bare* når ingen av dem har noe. Derfor spør
  «Sikkerhetskopier nå» ikke lenger om noe i det hele tatt.
- **Jaktloggen kan låses**, resten av appen aldri. Låsen ligger foran begge
  inngangene i Jakt-menyen, med fem minutters frist. Avvist opplåsing lukker
  ingenting — brukeren blir stående.
- **Felling-varselet forhåndsvises.** Setningen vennene får bygges i klienten
  (`Announce.speciesPhrase` eier bøyningen) og vises ordrett før den sendes.
- **Utlogging** (`Auth.logout`) er tre steg i fast rekkefølge: avregistrer
  enheten for push → tilbakekall refresh-tokenet → slett begge tokenene lokalt.
  Siste steg skjer uansett, også offline.

### Nytt i v0.17

- **Innlogging finnes.** Min profil → Konto → `LoggInnActivity`. Google via
  Credential Manager, eller sekssifret kode på e-post. Appen ber aldri om
  innlogging uoppfordret, og skjermen sier eksplisitt at alt annet virker uten
  konto.
- **Ingen data går tapt ved inn- eller utlogging.** Serier, jaktlogg og
  innstillinger er lokale og røres ikke av noen av delene.

### Nytt i v0.18 — push

```mermaid
flowchart LR
    APP["Appstart<br/>BestefarApp"] --> CH["Push.ensureChannel<br/>«Venner og lag»"]
    CH --> REG{"Innlogget?"}
    REG -->|"nei"| NOOP["ingenting —<br/>et varsel er alltid til noen"]
    REG -->|"ja"| TOK["FirebaseMessaging.token"]
    TOK --> PUT["PUT /v1/devices<br/>idempotent"]
    LOGIN["Vellykket innlogging"] --> ASK["Forklaring → systemdialog<br/>POST_NOTIFICATIONS (API 33+)"]
    ASK --> PUT
    SRV["Backend: push.send"] --> FG{"App i forgrunnen?"}
    FG -->|"ja"| SVC["PushService.onMessageReceived<br/>bygger varselet selv"]
    FG -->|"nei"| SYS["Android tegner det<br/>default_notification_* i manifestet"]
    SVC --> TAP["Trykk → forsiden"]
    SYS --> TAP
```

- **Nei til varsler er et gyldig svar** — enheten registreres likevel, så
  varsler som skrus på senere virker med én gang.
- **Ingen ruting på varseltype ennå.** Alle varsler åpner forsiden; venne- og
  lagsidene er fortsatt skjelett, og en dyplenke til en tom skjerm er verre.

### Nytt i v0.19 — meldingskøen

Pushen over er *rask levering*. Diagrammet under er *garantien*: den veien som
også virker når pushen ikke kom fram.

```mermaid
flowchart TD
    START["MainActivity.onCreate"] --> PAR{{"to ting i parallell"}}
    PAR --> CHAIN["Oppstartsvinduer:<br/>intro → bildedeling → tutorial"]
    PAR --> GET["Messages.fetch<br/>GET /v1/messages"]

    GET --> KONTO{"Innlogget?"}
    KONTO -->|"nei"| TOM["tom liste —<br/>kallet sendes ikke"]
    KONTO -->|"ja"| SVAR{"Svar?"}
    SVAR -->|"offline / 401 / ubrukelig"| BEHOLD["tom liste;<br/>køen står igjen på serveren"]
    SVAR -->|"200"| HOLD["Meldingene holdes"]

    CHAIN --> DONE["onStartupOverlaysDone"]
    HOLD --> DONE
    DONE --> VIS["Vis én melding<br/>tittel · tekst · tidspunkt"]
    VIS --> OK["Brukeren trykker OK"]
    OK --> ACK["POST /v1/messages/ack<br/>ETTER visning"]
    ACK --> NESTE{"Flere i køen?"}
    NESTE -->|"ja"| VIS
    NESTE -->|"nei"| SLUTT["Forsiden"]
```

- **Kvitteringen kommer etter visningen, ikke etter hentingen.** Serveren
  markerer raden i stedet for å slette den, nettopp for å tåle en klient som
  forsvinner imellom. Prisen er at en melding kan vises to ganger — den billige
  feilen av de to.
- **Meldingene holdes til oppstartsvinduene er ferdige.** Et nettverkssvar som
  lander midt i tutorialen skal ikke legge seg oppå den.
- **Hentes bare ved appstart.** En melding som kommer mens appen ligger åpen,
  vises først ved neste oppstart — med mindre pushen når fram.

---

# Del 2 — flyttet fra `bestefar_UI_spec.md` (§12–§24)

## 12. Endringslogg v0.6 (musingsUI runde 2–4)

Denne seksjonen overstyrer eldre beskrivelser der de er i konflikt.

### Navigasjon (endret fra §2)
- **Tre ikonknapper øverst:** Avstand, Innsikt, Meny. (Våpen, Jakt og Stilling er
  IKKE lenger i baren.) Hvitt motiv på sort med grå ramme; valgt = fylt/markert ramme.
  Meny-ikonet er 10 % mindre. Liggende: 60 % bredde; stående: 80 %.
- **Avstand** og **Meny** åpner som dropdown-paneler (trykk igjen lukker; kun avstand
  lukkes ved klikk utenfor). **Innsikt** er fullskjerm.
- **Scan serie**-knappen ligger i hovedflaten (nedre halvdel; full bredde liggende).
- **Stilling** velges KUN som prompt etter hvert scan (ikke i noen meny). Fire
  stillinger vertikalt med egne ikoner + antall skudd per stilling; hjelpemidler
  (anlegg/reim) horisontalt som radio-toggler («uten» = deaktivert). **Benk fjernet.**
- Hovedflate viser «## øvelsesskudd denne sesongen» øverst.

### Meny
Min profil (øverst) · Jakt · Venner · Mine serier · Gi tilbakemelding til utvikler ·
Hvordan bruke appen · Søk (nederst). Deling, Historikk, Om appen og optikk-kalkulator
er fjernet. «Mer statistikk» ligger nederst i Innsikt.

### Resultat/scan
- **OCR-finpussing** av poeng (ML Kit, on-device, UKALIBRERT heuristikk): ≤ 0,2 avvik
  → sømløs oppdatering; > 0,2 → «kunne ikke se treffene» med Forkast / Lagre med
  skjermpoeng, + bilde-donasjonsdialog.
- **Innskyting:** kalibreringssjekk på sesongens/dagens første serie(r).
- **Identiske serier:** varsel ved lagring. **Bare liggende bilder** gates.

### Profil
Visningsnavn, fødselsår (2–120), «Legg til jaktlag eller skytterlag», «La venner finne
meg», fortløpende lagring, tema-veksler (lys/mørk/system) øverst til høyre, «Mitt
jaktmål» (rater 1 av 7/13/20/50; 13 = nasjonalt snitt) med (i). Avanserte innstillinger:
Mine våpen (+ Legg til våpen), Flytt til ny telefon, Slett alle data. Optikk/ammo fjernet.

### Jakt (menyvalg)
To knapper: Registrer jaktskudd / Se registrerte skudd. Datovelger («3. mars 2026»).
«Del med forskning»-checkbox (av = forenklet visning). Posisjon m/rød pin under
viltknappene. Side 2: tre viltsilhuetter (hjort brukes på alle inntil videre) for
«Velg dyrets posisjon» + «Dyret løp ca X m» + Ettersøk/Bomskudd.

### Venner (front-end-skjelett)
Legg til venn (søk/ID/QR) · delingsvalg (visningsnavn perma) · lag med venner gruppert
under (offset) · flytt lag opp/ned · gråing når deling er av · endre visningsnavn (alias,
≤ 24 tegn ASCII). Ekte data/invitasjoner krever backend — se `backend_spec.md`.

### Tema
Lys brunfarge erstatter Material3-lilla; egen dag/natt-palett.

### Tutorial / oppstart
Oppstartsmelding (vindu 1 velkomst, vindu 2 bildedeling), vist første gang / ved
`STARTUP_MSG_VERSION`-bump. Tutorial = «Hvordan bruke appen» (Velkommen · Scan serie ·
Velg skytestilling · Innsikt), med «Avbryt»-knapp.

## 13. Endringslogg v0.7 (musingsUI runde 5)

Overstyrer eldre beskrivelser ved konflikt.

- **Innsikt** er nå en **matrise**: fem vilttyper (rader) rammet av jeger-stilling
  (topp), dyr-vinkling (bunn) og skuddhold (høyre kolonne). Silhuett skalerer med
  hold; frekvenstekst grønn = jaktmål nådd, rød = ikke, grå «øv på stillingen» der
  stilling mangler data. (i) forklarer fargene. Nytt klikk på Innsikt lukker den.
- **Meny:** «Melding til utvikler» (tittel = Subject); klikk utenfor lukker menyen.
- **Profil:** visningsnavn tillater latinske tegn (æøå); tema default lys, veksler
  «Velg visningsprofil», knapp viser gjeldende modus; «Mine jaktlag og skytterlag»
  liste; «Mitt jaktmål» tall bold+større + (i); «Avanserte innstillinger» egen
  knapp → undermeny (våpen, flytt, slett, venstrehåndsmodus, Utvikler-meny med
  Generer serie / Dummy scan / Vis oppstartsmelding hver gang).
- **Lag:** fullsides meny (Mine lag som innrykkede knapper, Rediger lag).
- **Jakt:** «Tilbake»-knapp; «Logg jaktskudd» ikke uthevet.
- **Logg jaktskudd:** «Skuddhold» (ikke Avstand), «Annet» krever tekst, ingen
  ledende 0, toaster avbryter hverandre, Bomskudd/«ikke funnet» krever ikke tall.
- **Se registrerte skudd:** klikk-og-hold flervalg-sletting, store piler,
  Rediger, fast OK-plassering.
- **Venner:** lag som innrykkede knapper → lagside med medlemmer; opp/ned-popup +
  «<=»-kollaps; delings-etiketter oppdatert; «Lagre» går til hovedsiden.
- **Oppstart:** fullskjerm-overlegg som dekker Scan-knappen; menylinje 5 % ned.
- **Optikk/ammo/kalkulator:** forblir fjernet (runde 4).

## 14. Endringslogg v0.8 (musingsUI runde 6)

- **Hovedskjerm:** kun antall øvelsesskudd + Scan-knapp (all annen clutter fjernet).
- **Samtykke:** jaktmål og forskning aldri på samme serie (jaktmål først,
  forskning tidligst 2 serier senere); ny forskningstekst; radioknapp-fiks.
- **Innsikt:** (i) på tittellinjen (fet grønn/rød, tema-tintet ikon); stilling- og
  vilt-valg som ikoner med ramme; viltnavn i default farge, tall grønn/rød; mørk-
  modus-farger; layout JJJJ / VT-rader + hold-kolonne / DDD; like store knapper.
- **Poeng-visning:** «Poeng:»-etikett; «… med anlegg/reim»; «Mitt gjennomsnitt for
  denne stillingen» uten KI; skiveringer korrigert (6 hvite + 5 sorte).
- **Profil:** «+ legg til nytt lag» som knapp; jaktmål over to linjer m/«Endre»;
  jaktlag-klikk åpner laget (TeamPage).
- **Jaktlag (TeamPage):** navn, Inviter medlemmer, medlemsliste (m/egen bruker),
  Rediger lag / Velg leder, Lukk — front-end-skjelett (avstemning/push = backend).
- **Jakt:** Tilbake går til hovedsiden.
- **Melding til utvikler:** subject/body i mailto-URIen.
- **Venner:** egen bruker i lag; venner i flere lag under hvert; flytt opp/ned
  fikset (Avbryt t.h.); delings-piler kraftigere + åpen som default; findable-
  varsel stabilt m/ny tekst.
- **Logg jaktskudd:** «Felling var vellykket»-checkbox + bekreftelse; «dyret løp»
  godtar 0 m (ikke sifre etter enslig 0); toast-tekst justert.
- **Se registrerte skudd:** tilbake → lista; store faste piler; nyeste samme-dag
  øverst; Rediger endrer alt; mørk-modus-silhuetter; flervalg «Slett alle» + popup.

## 15. Endringslogg v0.9 (musingsUI runde 7)

- **Topplinje:** flyttes faktisk ~5 % ned (2-args `addView(w,h)` nullet marginen
  før — nå 1-args så `topMargin` beholdes).
- **Oppstart:** «Vil du dele bilder …»-vinduet kan slås av i Avanserte innstillinger.
  Forskningens delings-checkbokser er auto-krysset første gang.
- **Popuper:** felles modell (setItems + Avbryt) på lister som manglet Avbryt.
- **Innsikt (ombygd):** (i) tydelig synlig (36 dp) t.h. for tittelen; valgt piktogram
  = sort (lys) / tekstfarge (mørk), uvalgt = grå; presentasjonssilhuett tekstfarget;
  viltnavn i default farge. «Stripe»-bug fikset (rammen ligger på en FrameLayout,
  bare bildet skaleres). Egne Innsikt-skalaer (liggende opp, sittende ned). Ramme:
  jeger-stilling høyrejustert over hold-kolonnen, dyr-vinkling venstrejustert under,
  hold-kolonne like bred som stående-ikonet og høy nok til å ramme matrisen, med
  tresifret tall + «m». Stillings-homogeniseringen (−65 %/+80 %) hører til
  stillingsvelgeren *etter scan*, ikke Innsikt.
- **Poeng-visning:** «Poeng:» foran totalen; dato «8. mars 2026    08:38» (luft
  mellom dato/tid); «Mitt gjennomsnitt for denne stillingen»; skivas ekstra hvite
  ytre halvring fjernet (maxR = 10). **Karusell** over viste serier i Serielogg med
  piler + OK; datoen animeres (3× → default, ~20 % ned/høyre, 1 s, avbrytbar) når
  dagen bytter. Dummy-scan gir 10 skudd.
- **Profil:** «+ legg til nytt lag» outlined (ikke uthevet); lag-rekkefølge følger
  Venner (sortOrder). Lag-«Slett»: eneste medlem → slettes; flere → forlat; eneste
  leder → oppløs for alle / overfør + forlat.
- **Jaktlag:** medlemmer klikkbare → karusell (piler går helt rundt + OK); lagleder
  merket «(Lagleder)» øverst, ellers alfabetisk; «Slett lag» i Rediger lag.
- **Venner:** dobbelt innrykk for lagmedlemmer.
- **Utvikler:** «Legg til venn» (navn + lag, 5 serier á 10 skudd).
- **Logg jaktskudd:** felling-checkbox også i forenklet (forsknings-av) flyt;
  posisjon logges også der; mørk-modus-tintede stilling-silhuetter. Skuddloggen viser
  kun «Felling vellykket/mislykket» (ikke «Utfall: Dødelig») i samme font. Rediger:
  etikett foran hvert felt, redigerbar dato, utfallsknapper stablet loddrett, «Skade»
  vist som «Ettersøk», «Dyret ble ikke funnet» kun ved Ettersøk.

## 16. Endringslogg v0.10 (musingsUI runde 8)

- **Fargeoppslag (rotårsak):** `Ui.themeColor` løser nå opp ColorStateList-attributter
  (særlig `android:textColorPrimary`) korrekt — tidligere ble ressurs-ID-en tolket som
  farge, så alt tintet med tekstfargen var «usynlig». Fikser vilt-silhuetter (lys/mørk),
  valgt piktogram i mørk, viltnavn-tekst og jaktlogg-silhuetter i mørk i én operasjon.
- **Topplinje:** margin 5 % → 2 % (3 % opp).
- **Forskning:** «Del med forskning»-bryter i Avanserte innstillinger (18-årsgate);
  auto-kryss kun når forskning er aktivert; nytt samtykke-spørsmål hver ny sesong
  (`researchConsentSeason`).
- **Oppstart:** bildedelings-spørsmålet popper ikke lenger; flyttet til «Del bilder med
  utvikler»-bryter i Avanserte innstillinger. Intro-vindu kun første gang / dev-flagg.
- **Innsikt:** (i) = UTF-8-glyf «ⓘ». Ramme-flukt: tre første stillinger venstrejustert
  (liggende over «forfra»-vilt), stående skjøvet helt til høyre over hold-kolonnen; luft
  mellom stående og 25 m; avstandsknapper like store som ikoncellene (60×54).
- **Stillingsvelger:** «Liggende» beholder aspekt (FIT_CENTER-ImageView i boks, ikke
  `iconSize`-kvadrat); «## skudd» teller skudd (`shotsCountByPosition`), ikke serier.
- **Serier:** «Lukk»-knapp nederst t.h., lista scroller ikke bak den.
- **Poeng:** «Poeng:»-overskrift i fet, samme størrelse som poengene. «Mitt gjennomsnitt
  for denne stillingen» brytes kun på stilling: «Denne sesongen: X / Totalt Y».
- **Logg jaktskudd:** «Felling var vellykket» uavkrysset default (→ bekreftelsesdialog
  ved uavkrysset). Rediger: «Bom»/«ikke funnet» fader ut, sletter og låser «Dyret løp».
- **Venner:** klikk på jaktlag åpner full lagside (deg selv i lista + «Rediger lag» for
  lagleder), samme som fra Min profil.

## 17. Endringslogg v0.11 (musingsUI runde 9)

- **Oppstart:** bildedelings-popup vises igjen — første gang, og én gang neste sesong
  hvis deling ikke er valgt (`shareDevImagesSeason`). Kommer etter intro-vinduet.
- **Avanserte innstillinger:** fjernet «spurt på nytt hver sesong»-hintet. «Fjern
  inaktiv lagleder» viser jaktlag-velger kun ved flere inaktive; ellers toast «Ingen
  inaktive lagledere funnet» (inaktivitet = backend §11, tom liste i skjelettet).
- **Innsikt:** alle fire stillinger inntil hverandre til venstre (smal 2 dp-stripe),
  stående i 4. kolonne over hold-kolonnen; matrisebredde låst til tre kolonner så
  hold-kolonnen lander under stående. Avstandsknapper = ikoncellenes størrelse.
  Mørk-modus-silhuetter tintes med varm lysebrun (colorPrimary #D8B79B). Nye
  art-spesifikke silhuetter for Elg og Villsvin (side + front; skrå bruker side).
- **Resultatkort:** poeng midtstilt under «Poeng:», tettere rader, «:» bak «Mitt
  gjennomsnitt for denne stillingen».
- **Serier:** lista klippes ved overkanten av «Lukk»-knappen (scroll-bunnmarg).
- **Logg jaktskudd (Rediger):** «Bom»/«ikke funnet» blokkerer avstandsfeltet
  umiddelbart (deaktivert + ikke fokuserbart); animasjonen blåser opp fonten (1,7×)
  mens tallet fader ut.

## 18. Endringslogg v0.13 (musingsUI runde 10)

(v0.12 var capture-runden fra felttesten på skytebanen — se `til_utvikler_v012.md`;
den rørte ikke UI-spesifikasjonen utenom scan-skjermen.)

- **Skjermorientering:** ALLE skjermbilder er låst til portrett. Kun `CaptureActivity`
  (Scan) er liggende (`sensorLandscape`).
- **Systemlinjer:** status- og navigasjonslinjen har svart bakgrunn med lyse ikoner i
  BÅDE lys og mørk visning. Appen melder seg ut av edge-to-edge-tvangen (targetSdk 35+
  ignorerer ellers `statusBarColor`), så systemet tegner baren selv.
- **Forskning er satt på pause** (`Dialogs.RESEARCH_ENABLED = false`): ingen
  forskningsdialoger i flyten, og bryteren «Del med forskning» i Avanserte innstillinger
  er låst av med forklarende hint. Checkboxen «Del med forskning» i Logg jaktskudd heter
  nå **«Detaljert visning»** og er rent et visningsvalg — den gjelder også for «Annet».
- **Duplikatsjekk:** to serier regnes bare som like hvis BÅDE poengene (< 0,05) OG
  treffpunktene stemmer. Treffene pares grådig, og hvert par må ligge innenfor
  **0,1 poeng** (rRel er i ringsteg, så ett ringsteg = ett poeng). Opp-ned-bilder gir
  identiske poeng men speilvendte treffpunkter, og meldes ikke lenger som duplikat.
- **Poengvisning (resultatkort):**
  - Blyanten per poenglinje er **fjernet** — OCR har overtatt korreksjonsrollen, og
    blyanten blokkerte plassen til høyre for de midtstilte poengene.
  - Finnes OCR-poeng, **tar de presedens** og vises i **skjermrekkefølge** (ikke sortert
    på verdi). Totalen følger det som vises.
  - Ved uenighet bytter visningene plass: OCR-poengene øverst, «Identifiserte treff:»
    nederst. Tekst: «Appen klarte ikke å se poengene riktig. Vil du lagre serien
    likevel?» med knappene «Forkast» / **«Lagre leste poeng»**.
- **Avvist analyse:** resultatskjermen anbefaler nytt bilde — «Bildet ble ikke korrekt
  analysert. Scan bildet på ny.» med «Avbryt» / «Scan». Signalet er analysens egen
  kvalitetsport (`status != OK`); ingen nytt cue fra CV-kjernen trengs.
- **Serier:** merking av flere serier oppdaterer kun radbakgrunn og knapper — lista
  bygges ikke om, så skjermen står stille (før hoppet den til toppen for hver merking).
- **Oppstart:** bildedelings-vinduet vises første gang appen åpnes, én gang neste sesong
  hvis deling ikke er valgt, og **alltid** når «Vis oppstartsmelding hver gang» er på i
  utviklermodus.
- **Innsikt:** rammen er nå 7 like høye rader som **autoskaleres etter skjermhøyden** så
  alt får plass på én skjerm: stillingsraden øverst + 6 rader i kroppen (5 vilttyper +
  vinkelraden). Hold-kolonnen har nøyaktig 6 knapper, så **200 m står rett til høyre for
  vinkel-/vilt-posisjonsvalgene**. Tekst- og knappestørrelser følger radhøyden. Nye
  silhuetter for **villrein** i alle tre vinkler (front/side/skrå) — første art med
  egen skrå-silhuett; elg og villsvin bruker fortsatt side-varianten på skrå.
- **Logg jaktskudd (Rediger):** tallet i «Dyret løp» vokser til **dobbel** størrelse og
  flyr **opp mot høyre** mens det fader ut (0,55 s). Foreldrene har `clipChildren=false`
  slik at animasjonen ikke klippes.
- **Avanserte innstillinger:** ny bryter **«Lagre scannede bilder i bildearkivet»**.
  Etter første scan spør appen «Ønsker du at skjermbildet skal lagres i bildearkivet
  ditt?» ‹Ja›/‹Nei›, etterfulgt av «Du kan endre dette valget i «Avanserte
  innstillinger»». Svarer man Nei, slettes også bildet fra den scanen.

## 19. Endringslogg v0.14 (backend-kobling, runde 1)

Første runde der appen faktisk snakker med en server. Alt annet fungerer som før
uten nett — offline-først er ikke svekket, bare supplert.

- **Melding til utvikler** går nå til `POST /v1/feedback` i stedet for å åpne
  e-postappen. Kvitteringer: «Sender …» → «Takk! Meldingen er sendt.» Feiler
  kallet, åpnes e-postappen som før («Fikk ikke kontakt. Åpner e-post i stedet.»).
  Er man rate-limitet (429) sier appen det rett ut i stedet for å lage duplikater
  via e-post. Tom melding avvises før sending.
- **Opplastingskøen er reell.** Bilder til feilanalyse (`ocr_match`,
  `ocr_mismatch`, `rejected`) ligger i en filbasert kø og sendes til
  `POST /v1/failed-analyses` ved appstart og på «Send nå». Tidligere ble de bare
  skrevet til disk og ble liggende for alltid.
- **«Send bildet til feilanalyse»** på avvist-skjermen sender nå faktisk bildet.
  Før viste knappen bare en kvittering og deaktiverte seg selv. Knappen er et
  eksplisitt samtykke for akkurat det bildet, uavhengig av den generelle
  bildedelings-bryteren, og vises bare når det finnes et bilde å sende.
- **Avanserte innstillinger** har fått:
  - **«Last kun opp på wifi»** (default på) — køen er fullskala-JPEG-er og skal
    ikke spise mobildata på skytebanen. «Send nå» overstyrer valget.
  - **«Send bilder til feilanalyse nå»** med levende status: «N bilde(r) venter
    på å bli sendt» / «Ingenting venter. Sist sendt \<dato tid\>». Knappen er
    deaktivert når køen er tom.
- **Øktoppsummering:** kø-linja teller nå det som faktisk kan sendes (bilder), og
  skjules når køen er tom. Den gamle telleren summerte serier + jaktlogg, som
  ingen kunne sende, og kunne derfor bare vokse.
- **Utviklermeny:** «API-adresse» lar en peke appen mot en annen backend (lokal
  maskin, staging) uten å bygge på nytt. Tom verdi = innebygd adresse.
- Ingen nye tillatelser brukeren merker: `INTERNET` og `ACCESS_NETWORK_STATE`
  krever ikke samtykke. Ingen data forlater telefonen uten at brukeren har sagt ja
  til bildedeling eller selv trykket «Send».

## 20. Endringslogg v0.15 (musingsUI runde 12)

### Systemlinjer
- **Svart statuslinje også i lys visning.** Fungerte i runde 10, sluttet å virke
  da `targetSdk` gikk til 36: Android ignorerer da
  `windowOptOutEdgeToEdgeEnforcement`, og `statusBarColor` blir en no-op.
  Appen tegner nå baren selv (`Ui.paintSystemBars`, registrert globalt i
  `BestefarApp`). No-op på enheter der opt-out-en fortsatt virker.

### Bildearkiv
- **«Lagre skjermbildene i bildearkivet?» har tre valg: Nei / Alle / De beste.**
  Erstatter av/på. «De beste» = blant de 25 % beste i SAMME stilling, eller
  beste serie noensinne. Valget kan ikke avgjøres ved fangst (poengene finnes
  først etter analysen), så bildet lagres alltid og ryddes bort igjen hvis
  serien ikke kvalifiserer. Gammel bryter migreres: på → Alle, av → Aldri.
- Samme tre valg i Avanserte innstillinger (Aldri / Alle / De beste).

### Avanserte innstillinger
- **Equalizer-ikon** (`ic_settings_sliders`) følger enhver henvisning til siden
  og åpner den: knappen i Min profil, dialogen etter første scan, og sidens egen
  tittel (der uten klikk — vi er framme). `Ui.advancedIcon()` er hjelperen nye
  henvisninger skal bruke.
- **Ny oppføring «Sikkerhetskopi»**: vis gjenopprettingskode, lag kopi,
  gjenopprett.

### Advarselsikon
- Rød advarselstrekant (`Ui.warningDialog()`) på dialoger der noe forsvinner og
  ikke kan hentes tilbake: slett skudd, slett serier, slett alle data,
  innskytingens «Ikke lagre» (som også sletter dagens første serie), og
  overskriv nyere sikkerhetskopi. **Ikke** på bekreftelser som bare er et
  veivalg — ellers slites ikonet ut.

### Scan og resultat
- «Poeng:» og poenglista ligger nå inntil **høyre** skjermkant.
- Avvist-skjermen: knappen heter «Scan på ny», og «Send bildet til feilanalyse»
  har fått ramme (var borderless og leste som brødtekst).

### Innsikt
- **Rådyr har egne silhuetter** (front/skrå/side). Falt tidligere gjennom til
  hjort — feil art, og den arten der forveksling betyr mest for
  skuddvurderingen.

### Jaktlogg
- Rediger-animasjonen viser bare tallet; feltets understrek fjernes mens
  animasjonen står på og settes tilbake etterpå (også ved avbrudd).

### Oppstart
- Bildedelings-meldingen har en stor emoji over teksten. Emojien ligger i
  `startup_donate_emoji` og kan byttes uten kodeendring.

### Data (ikke synlig i UI, men merkbart i oppførsel)
- **Soft-delete:** slettede serier og jaktposter blir stående som gravsteiner
  med `deletedAt`. Uten dem ville en gjenoppretting fra sikkerhetskopi legge
  inn igjen det brukeren har slettet.
- **Klient-kryptert sikkerhetskopi** (backend_spec §2). Nøkkelen utledes fra en
  generert gjenopprettingskode på 20 tegn som vises én gang. Mister brukeren
  koden, er kopien tapt — det står eksplisitt i dialogen, og følger av at
  serveren ikke kan lese bloben.

## 21. Endringslogg v0.16 (musingsUI runde 13)

### Dialoger
- **STOP-ikon** (`ic_stop`, `Ui.stopDialog`) på «Slett alle data» — det ene
  valget som fjerner alt. Advarselstrekanten betyr «tenk deg om»; åttekanten
  betyr «her stopper du». Skillet er verdiløst hvis åttekanten brukes to steder,
  så den brukes ett.
- **Innskyting, «Nei, ikke lagre»** har fått en tekst som sier hva som
  forsvinner: begge dagens serier, ikke bare den man står i. Logikken er
  uendret fra runde 4 — det var teksten som manglet.

### Jakt
- **Forhåndsvisning av felling-varselet.** Etter en vellykket felling vises den
  nøyaktige setningen vennene får («Ola har felt et villsvin i Molde.»), med
  stedet i et redigerbart felt som kan tømmes. Teksten oppdateres mens man
  skriver. Bare vellykkede fellinger tilbys; bom og ettersøk kunngjøres ikke.
  Kunngjøringen kommer etter lagringen og kan aldri stoppe den.
- **Valgfri opplåsing foran jaktloggen** (av som standard). Biometri eller
  skjermlås på «Registrer jaktskudd» og «Se registrerte skudd», med fem
  minutters frist. Avvist opplåsing lar brukeren stå der de sto. Resten av
  appen — scan, innsikt, serier, profil — er aldri låst; scan-flyten skal virke
  med hansker. Bryteren skjules helt på enheter uten skjermlås.

### Serier
- **Trendgraf** øverst på Serier-siden. X = dato over inntil to jaktår med
  sesongskiftet 1. april som loddrett strek; Y = poeng per skudd som rullende
  snitt over 20 skudd (dagens eget snitt når dagen har flere). Y-aksen skaleres
  slik at laveste punkt aldri ligger høyere enn en firedel opp — luft under
  kurven er nettopp det som får en flat utvikling til å se ut som framgang.
  Dagens eget snitt vises som en svak prikk ved siden av linja, og siste punkt
  tegnes åpent så lenge vinduet ikke er fullt. **Ingenting framskrives.**

### Sikkerhetskopi
- **Gjenopprettingskoden er degradert til nødutgang.** «Sikkerhetskopier nå»
  spør ikke lenger om noe: nøkkelen ligger i Block Store (når enheten har
  ende-til-ende-kryptering der), og koden vises bare når brukeren ber om den.
- **Nytt valg «Gjenopprett uten kode»** (av som standard). Hjelpeteksten sier
  rett ut at vi da holder nøkkelen og kan låse opp kopien — og at det kan den
  som bryter seg inn hos oss også.
- **Gjenoppretting spør om koden bare når ingen annen kilde har nøkkelen.**

### Konto (ikke synlig ennå, men bestemmende for oppførsel)
- Tokenene ligger Keystore-kryptert i en egen prefs-fil, utenfor
  sikkerhetskopien. Utlogging avregistrerer enheten for push, tilbakekaller
  refresh-tokenet og sletter begge tokenene lokalt — også offline. Fornyelse er
  serialisert bak én lås; to parallelle ville logget brukeren ut overalt.
- **Utlogging sletter aldri lokale data.**

## 22. Endringslogg v0.17 (innlogging)

### Konto
- **Min profil har fått en «Konto»-seksjon.** Knappen viser tilstanden i selve
  teksten: «Logg inn» når man ikke er innlogget, «Konto: <navn>» når man er det.
- **Ny skjerm `LoggInnActivity`** med to tilstander og ingen mellomting.
  Utlogget: hva kontoen gir (sikkerhetskopi, venner, lag) + «Fortsett med
  Google» + «Bruk kode på e-post». Innlogget: navn, bruker-ID (den vennene
  søker opp) og «Logg ut».
- **Appen ber aldri om innlogging uoppfordret.** Skjermen sier eksplisitt at
  scan, innsikt, serier og jaktlogg virker som før uten konto, og at ingenting
  allerede lagret går tapt ved innlogging.
- **Utlogging bekreftes uten advarselsikon.** Ingenting går tapt, og teksten
  sier det — det er nettopp det brukeren lurer på i det øyeblikket.
- **Google-knappen skjules** når appen er bygget uten web-klient-ID, framfor å
  vise en knapp som ikke kan virke. E-postveien står igjen.
- **Apple** vises som en setning, ikke en knapp: innloggingen kommer når
  utviklerkontoen finnes.

### E-postkode
- Sekssifret kode, ingen passord. «Send ny kode» teller ned fra verdien
  serveren oppga (`resend_after_seconds`) — nedtellingen er bekvemmelighet,
  serverens 429 er det som håndhever fristen.

## 23. Endringslogg v0.18 (push-varsler)

### Varsler
- **Appen mottar nå push.** Kjeden var brutt i midten: backenden kunne sende,
  klienten kunne be om å sende, men enheten ble aldri meldt inn. `Push.register`
  kalles ved hver oppstart (idempotent `PUT /v1/devices`) og gjør ingenting uten
  konto — et varsel er alltid til noen.
- **Varselkanalen «Venner og lag»** opprettes ved appstart, så brukeren kan
  styre den fra systeminnstillingene. Uten den havner bakgrunnsvarsler i
  «Diverse», som ikke kan skrus av alene.
- **Tillatelsen spørres etter innlogging**, ikke ved appstart, og med en
  forklaring før systemdialogen: hva varslene er (venn feller dyr, beskjed fra
  lag), at det ikke er noe annet, og at de kan skrus av. Et systemvindu uten
  kontekst får «nei», og på Android 13+ er det «nei-et» nesten permanent.
- **Nei er et gyldig svar.** Enheten registreres uansett, slik at varsler som
  skrus på senere i systeminnstillingene virker med én gang.
- **Trykk på varselet åpner forsiden.** Ingen ruting på varseltype ennå — en
  dyplenke til en tom skjerm er verre enn en til forsiden, og venne-/lagsidene
  er fortsatt skjelett.
- **Varselikonet** er en skive med to ringer og blink. Android tegner
  varselikoner som silhuett, så form er det eneste som overlever; aksentfargen
  er appens brune.

## 24. Endringslogg v0.19 (meldingskøen)

### Beskjeder ved oppstart
- **Ventende beskjeder vises nå ved appstart.** Push er rask levering, men den
  når ikke fram til en bruker som har avslått varsler, en telefon som var av,
  eller et rotert FCM-token. Beskjedene ligger i en kø hos serveren, og fram til
  nå hentet ingen den — så en beskjed som ikke kom som push, kom aldri.
- **Én beskjed om gangen**, i samme fullskjermsform som oppstartsmeldingen:
  overskrift, tekst, og tidspunktet som en dempet linje under. Tidspunktet står
  for seg selv fordi det ikke er en del av beskjeden — det er når den kom.
- **Beskjedene kommer etter oppstartsvinduene**, ikke oppå dem. Et nettverkssvar
  som lander midt i tutorialen skal ikke overta skjermen.
- **Teksten vises ordrett slik serveren sendte den.** Klienten omskriver ikke,
  forkorter ikke og reparerer ikke. Beskjedene er ting som «Lagleder har fjernet
  deg fra Storlia» og «Ola vil gjøre deg til lagleder — bekreft i appen».
- **En beskjed kan i sjeldne tilfeller vises to ganger.** Kvitteringen sendes
  først etter at beskjeden er vist, ikke når den hentes, slik at en app som
  lukkes underveis ikke mister den. Å se den samme beskjeden om igjen er en
  billigere feil enn å aldri se den.
- **Ingenting vises uten konto**, og et mislykket kall er stille: appen starter
  som før, og køen hentes ved neste oppstart.

### Kjent begrensning
- **Beskjeder som ber om en handling kan ennå ikke besvares i appen.** «Bekreft
  i appen» og «Avstemningen er åpen i 7 dager» vises som tekst; det finnes ingen
  knapp som fører til laget, fordi lagsidene fortsatt er lokale skjeletter uten
  server-kobling. Beskjeden når fram — svaret kan ikke gis ennå.
