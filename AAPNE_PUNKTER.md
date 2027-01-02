# ÅPNE PUNKTER

Alt i de tre spesifikasjonene som **ikke kan besluttes i kode**: `TODO(eier)`,
eksplisitt åpne spec-punkter, og verdier som er merket ukalibrerte eller
provisoriske.

**Punktene står her fordi de ikke kan finnes på.** En terskel som skal kalibreres
mot maskinvare, en radius som skal kildebelegges, et feltinnhold som skal
defineres av prosjekteier — ingen av dem blir riktigere av at en instans gjetter
en plausibel verdi. Denne fila foreslår derfor ingen verdier. Den sier hva som
mangler, hvor det står, og hvem som kan avgjøre det.

**Unntaket er seksjon F**, som ble lagt til 2026-08-22. Den holder utestående
arbeid fra en feltrunde — ting som *kan* besluttes i kode, men ikke er gjort.
De står her for å ha en ID å lukkes fra. Blandes de sammen med A–E, mister
begge kategorier mening: en ukalibrert terskel og en uimplementert knapp er
ikke samme slags åpent punkt.

Sist gjennomgått: **2026-08-07**.

**Bruk:** referer punkt-ID i issues (`ÅP-K3`) og i `til_utvikler_v##.md`. Legg
til nye punkter når du oppdager dem. Stryk aldri et punkt uten at eier faktisk
har avklart det — flytt det da til «Avklart» nederst med dato.

**ID-ene:** `K` kjerne, `B` backend, `U` klient, `E` krever eier, `D` delt
(treffer alle tre og passer derfor ikke i eierskapsmodellen).

Kilder: `bestefar_CV-kjerne_spec.md` (kjerne-spec), `backend_spec.md`,
`bestefar_UI_spec.md` (UI-spec).

---

## A. Ukalibrerte verdier

Verdier som står i koden i dag, med startverdier som er merket som gjetninger.
De virker — men ingen vet om de er riktige, og det er ikke lest av noen måling.

### ÅP-K1 — Auto-capture-tersklene · label `kjerne`
> «Terskelverdiene for begge kriteriene … **kan ikke bestemmes teoretisk**. De må
> kalibreres mot faktisk maskinvare.»
> — kjerne-spec §4, linje 89–91; gjentatt i §8, linje 145

Gjelder: hvor mange rammer stabilitet krever, hvor stramt skarphetskravet er,
hvor stor andel av skiven som må være synlig.

Står i koden som: `core/include/bestefar/config.h:181` (`min_bull_width_frac`),
`:185` (`max_glare_frac`), `core/include/bestefar/bestefar_ffi.h:72,82,83`,
samlet i `AutoCaptureParams` (`docs/ARCHITECTURE.md:109`).

Krever: målesesjon med faktisk telefon mot faktisk skive. Feltrunden i
`til_utvikler_v012.md:63` er nærmeste vi har, og satte bevisst permissive verdier.

**Feltobservasjon 2026-08-21 — falsk positiv:** auto-capture utløste på et
**vitrineskap**. Observert av eier under en annen test (frikoblingen, ÅP-B13), ikke
under en kalibreringsrunde — så den er et enkelttilfelle uten måletall ved
siden av seg, og den sier ikke *hvilket* av kriteriene som slapp den gjennom.

Det er første registrerte tegn på at de bevisst permissive verdiene har en
kostnad, og det er en kostnad som treffer brukeren: en utløsning uten skive
koster irritasjon og tillit. Notert her fordi det er her
tersklene diskuteres; materialet hører også hjemme i ÅP-U14. **Eies av kjernen
— backend har bare ført observasjonen inn.**

**Feltobservasjon 2026-08-21 — falsk negativ, motsatt vei:** et **skjermbilde av
en skive** utløste aldri capture. Sammen med vitrineskapet betyr det at
tersklene bommer i begge retninger, og de to feilene kan ikke rettes med samme
justering.

**Merknad om forholdene bak begge observasjonene over (fra eier):** dette er
ikke opptak av en fysisk skive på bane. Begge er fotografier av det gamle
testsettet og av en PC-skjerm. Vitrineskapet og et separat funn — 17
fantomtreff detektert i et bilde av en **sofa** — er tatt under de samme
forholdene. Det svekker ikke observasjonene som *tegn på at tersklene bommer i
begge retninger* (det er de fortsatt), men en terskel som skulle vært
kalibrert mot banelys, ekte blenk fra en opplyst skjerm sett fra flere
avstander/vinkler, og faktisk skivedybde, er **ikke** kalibrert mot det bare
fordi den er målt mot skjermbilder — lysforhold, blenk og manglende dybde
skiller de to. Gjelder alle feltobservasjoner fra eier «den siste tiden»
(datostemplet her, ikke bare disse to) inntil en runde faktisk gjøres på bane.

**Den ene retningen har fått en målekanal (2026-08-22, B-53).** Donasjonen
bærer nå `capture_trigger` ∈ {`auto`, `timeout`}, så en analyse som *lyktes*
etter at gatingen ga opp — `capture_trigger = timeout` med `status_code = 0` —
er direkte spørrbar, med bilde ved siden av seg. Det er raden som sier at
tersklene er for **strenge**.

Den motsatte retningen får ingen slik rad: på vitrineskapet *utløste* capturen,
så donasjonen ser ut som en hvilken som helst mislykket scan. For løs gating må
fortsatt observeres, den kan ikke spørres fram.

Og målingen starter når klienten begynner å sende feltet, ikke før: `NULL`
betyr «klienten sa det ikke», og donasjonene fra v0.29-vinduet er dels
timeout-utløste uten å kunne si det. De kan ikke telles bakover.

**Klienten fikk en tidsgrense i v0.29, og den er en måleordning — ikke en
løsning.** Utløser ikke gatingen innen 8 sekunder, tar `CaptureActivity`
gjeldende ramme og analyserer den likevel (`android/CHANGELOG.md` v0.29).
Hensikten er å skaffe punktet denne saken mangler: fram til nå ga en falsk
negativ *ingen* observasjon, og var derfor ikke til å skille fra «kjernen kjørte
og feilet». En analyse som **lykkes** etter timeout ville vært et direkte bevis
på at tersklene var for strenge for akkurat det motivet, med bilde ved siden av
seg.

**Men det er ikke observert, og hensikten er derfor ikke innfridd (2026-08-22).**
Tidsgrensen er verifisert som *mekanisme* — den utløser, tar bildet og kjører
analysen. Den utløste bare i tilfeller der **ingen skive var vist**. Hvert
forsøk med et faktisk skivemotiv endte i ordinær auto-capture før de 8 sekundene
var gått, så tidsgrensen har aldri sluppet gjennom et skivebilde gatingen
avviste. Det ene den ble bygget for å fange, er altså fortsatt ufanget.

En tidligere versjon av dette punktet antydet at timeout-bildet hadde scoret en
reell skive. **Det er feil, og strykes her framfor å bli stående som en
observasjon andre kan bygge på.**

Merk hva det gjør med bevisverdien: en timeout som utløser på en vegg eller et
tilfeldig motiv sier ingenting om tersklene — den sier bare at det ikke var noen
skive der. Materialet som er verdt noe, er en timeout **med** skive i bildet, og
det finnes ikke ennå. Den falske negativen fra 2026-08-21 (skjermbildet av en
skive) lot seg ikke gjenskape.

To ting den ikke gjør: den rører ikke tersklene, og den hjelper ikke mot falske
positive — et tilfeldig motiv utløser fortsatt gatingen innen 8 sekunder.

**Kjernesiden gjorde et desktop-pass 2026-11-11 (kjerne 1.1.0) — det lukker
ikke punktet.** Tre endringer, alle målt mot `Testsett/`, ingen mot bane:

1. **Den falske negativen hadde en målbar årsak:** `min_screen_width_frac`
   0,90 avviste 7 av 10 C-bilder som analysen scorer feilfritt (målt
   skjermbredde 0,59–0,96). Satt til 0,55; `min_bull_width_frac` 0,10 → 0,07
   (tre feltfoto med bull 0,08–0,09 analyserer OK). Det forklarer trolig
   «skjermbildet av en skive utløste aldri».
2. **Mot den falske positiven (vitrineskapet) finnes nå en innholdsport:**
   `ring_evidence` teller konsentriske ringavvik rundt bull-kandidaten, og
   `content_ok` krever ≥ 2. Alle 32 skivefoto i Testsett som analysen scorer,
   måler ≥ 2 (de fleste 4–11); et syntetisk vitrineskap som passerer
   kvalitets- OG størrelsesgatene stoppes av den. UKALIBRERT mot bane.
3. Tersklene er fortsatt merket UKALIBRERT, og banemålingen dette punktet
   krever er ikke gjort — skjermbilder er ikke banelys (se merknaden over).

**Klienten fikk måleverktøyet i v0.37 (2026-12-29, issue #16 + #17) — og det
lukker heller ikke punktet.** Tre ting er nå mulige på bane som ikke var det før:

1. **Gatene er avlesbare live.** Tretten merker på capture-skjermen viser
   måltall, terskel og verdikt per gate, inkludert `ring_evidence`/`content_ok`
   fra 1.1.0. Spørsmålet «hvilken gate stoppet?» har et svar i det øyeblikket en
   capture uteblir, i stedet for å måtte utledes etterpå.
2. **Én CSV-rad per frame, med tersklene i filhodet.** Det er den delen som
   kutter feltkostnaden: én økt gir materiale til å evaluere *enhver*
   terskelkombinasjon offline, i stedet for å skyte om igjen per innstilling.
   Loggen deles fra telefonen (ingen PC på banen).
3. **Tersklene kan endres i appen uten nytt bygg**, alle tretten.

**Men ingen måling er gjort.** Verktøyet er ikke engang kjørt på telefon ennå
(ingen enhet var tilkoblet da APK-en ble bygget — `android/CHANGELOG.md` v0.37,
«Ikke sluttestet»). Det som gjenstår er nøyaktig det punktet alltid har krevd:
en runde på bane, med banelys, ekte blenk fra en opplyst skjerm og faktisk
skivedybde. **Et verktøy for å måle er ikke en måling.**

**Målingen er gjort 2026-12-29.** Skytebane, app 0.37, kjerne 1.1.0, Samsung
S24: 32 probelogger (5132 rammer) og 34 bilder, med fasit lest fra
apparatskjermen og verifisert av eier 2026-12-31. Materialet ligger i
`Felttest\` og er **ikke i repoet** (`.gitignore`, commit `dbbc7e1`);
rapporten med alle tabellene ligger som `Felttest\2026-12-29\RAPPORT.md`.
Replay-modellen reproduserer kjernens egen `should_capture` på 5132 av 5132
rader, så tallene under er kjernens oppførsel og ikke en tilnærming.

**Fire av ni porter er målt inerte.** Andel av 4925 rammer med ROI der porten
feiler, og målt spenn:

| port | feiler | målt spenn | terskel |
|---|---|---|---|
| `min_sharpness` | 0,0 % | 86 – 2944 (p05 497) | 40 |
| `max_clip_lo_frac` | 0,0 % | 0 – 0,020 | 0,30 |
| `max_clip_hi_frac` | 0,1 % | 0 – 0,247 | 0,20 |
| `min_coverage` | 0,0 % | 0,899 – 1,000 | 0,80 |
| `edge_cut` | 13,5 % | — | på |
| `max_glare_frac` | 13,3 % | 0 – 0,184 | 0,05 |
| `min_screen_width_frac` | 37,5 % | 0,247 – 1,000 | 0,55 |
| `min_bull_width_frac` | 53,4 % | 0 – 0,673 | 0,07 |
| `min_ring_evidence` | 65,8 % | 0 – 12 | 2,0 |

De fire øverste kan ikke utløse på denne maskinvaren. **Verdiene bør ikke
endres, men merkingen bør:** de er ikke lenger ukalibrerte gjetninger, de er
målte og uten virkning. De tre nederste er de som faktisk gater.

**Én terskelendring er belagt, og det er å stramme — ikke løsne.** Offline
replay av hele økten mot alternative terskelsett:

* `max_glare_frac` 0,05 → **0,02** fjerner 2 av 3 feil summer blant de gatede
  capturene og koster null riktige. De to som forsvinner utløste med gjenskinn
  0,0493 og 0,0469, rett under taket. Forbehold: 0,01 gir nøyaktig samme
  utvalg, så materialet plasserer grensen et sted i 0,02–0,0245 og ikke på
  0,02 presist.
  **IKKE GJENNOMFØR DENNE ENNÅ (eier, 2026-12-31):** terskelen skal ikke
  røres før robusthetseksperimentet er ferdig. Grunnen er at den er målt på
  materiale der 23 av 34 bilder gir flere svar under støy (ÅP-K8), og en
  terskel flyttet på det grunnlaget kan ikke skilles fra en terskel flyttet
  på flaks. ÅP-K7 viser dessuten at mekanismen er vinduslengden og ikke
  tallet, så en endring nå ville låst feil knott. Forslaget står — det er
  utsatt, ikke forkastet.
* `min_bull_width_frac` og `min_screen_width_frac` endrer **ingenting** i noen
  retning — de er aldri den bindende porten i det øyeblikket kjernen knipser.
* `min_ring_evidence` 2 → 1 gir +2 riktige og +1 feil, og den ene feilen er
  52 poeng rapportert på en tom skive. Frarådes.

**Den falske positiven er endelig observert med måletall ved siden av seg.**
2026-12-29 kl. 12:49:49 utløste gatingen på en **kurvstol med pledd**, og
innholdsporten målte `ring_evidence = 4,0` — dobbelt av terskelen (`bull` 0,11,
`skjerm` 1,00, `glare` 0, `skarphet` 2333). Analysen avviste bildet, så
brukeren så ingen sum, men porten som ble bygget mot vitrineskap-klassen i
1.1.0 stoppet den ikke. Avsnittet over om at «for løs gating ikke kan spørres
fram, bare observeres» gjelder fortsatt — dette er én observasjon, og den sier
ikke hvor ofte tekstil måler høyt.

**Datapunkt nr. 2 i samme klasse (2027-01-02).** Under eiers telefontest av
v0.38 utløste auto-capture på et **bilde på veggen**. Eiers egne ord: samme
svakhet i innholdsporten som kurvstolen. Dermed finnes det to observasjoner av
samme klasse — et rektangulært, flatt, innrammet objekt som ikke er en skive —
og kurvstolen er ikke lenger et enkelttilfelle. Måletall ble **ikke** lest av
for veggbildet, så det sier fortsatt ingenting om hvor ofte klassen utløser.

**Tidsgrensens måleformål er innfridd, og svaret er det motsatte av det
punktet antok.** Avsnittene over sier at en vellykket analyse etter timeout
ville vært «direkte bevis på at tersklene var for strenge», og at det aldri var
observert. Det er nå observert 7 ganger på bane. Av de 9 tidsgrense-capturene
etter at skiva kom i bildet:

* 3 ga **riktig** sum — der var portene for strenge
* 4 ga **feil** sum, vist som et gyldig resultat
* 2 ble avvist av analysen

Verste tilfelle: kl. 13:39:04 ble en **tom** skive (apparatet viste SUM 0 og tom
skuddtabell) rapportert som «6 treff, 52 poeng». *Den observasjonen har fått
eget punkt — se ÅP-K9, der klassen er reprodusert på et annet bilde og er
målbar mot oraklet. Bildet her er fasitraden `133904`.* Gatingen avviste nøyaktig samme
skive 21 sekunder før og 34 sekunder etter; tidsgrensen overstyrte den.
Tidsgrensen skiller altså ikke mellom de to tilfellene, og kan ikke gjøre det.
**Dette er nå et UI-punkt og ikke bare en målekanal** — se forslag T1 i
rapporten (vis tidsgrense-resultatet som usikkert, eller begrens tidsgrensen til
testmodus).

**En grense for hva terskelkalibrering i det hele tatt kan oppnå ble oppdaget
i samme runde, og den har eget punkt: ÅP-K8.** Kort: 23 av de 34 bildene gir
mer enn ett svar under ±1 LSB støy, og marginale bilder ligger dermed på en
knivsegg som ingen terskel fjerner. **Den er en forutsetning for dette
punktet** — en terskel kalibrert mot ustabile bilder er ikke kalibrert mot
noe. Detaljene hører i ÅP-K8 og gjentas ikke her.

**Åpent, og eid av kjernen:** selve kalibreringen. Én økt, én bane, én telefon,
ett lysforhold — tallene over er målinger, ikke en ferdig kalibrering, og
merkingen i `config.h` skal si hvilken økt de kommer fra.
**Målt hos UI 2026-12-29:** de 20 vellykkede gatingene på bane utløste på
**1,9–7,4 s** (median 3,7 s). Alle ligger under vinduet, så 8 s avbryter ingen
scan som ville klart seg — men marginen er tynnere enn tallet antyder: den
treigeste lå 0,6 s fra å bli en tidsgrense-capture. Hevingen fra 7 til 8 s
2026-08-21 var riktig: med 7 s ville den treigeste (7,4 s) blitt en timeout,
og fire til lå mellom 6,4 og 6,7 s. (Den
21. gatingen som utløste var hjemmetesten på kurvstolen, 0,6 s — den teller
ikke som skivemåling.) **Lengden er dermed ikke lenger det åpne hos UI.** Det
som gjenstår er hva tidsgrensen *gjør* med resultatet når den først utløser.

*Dette punktet sto fram til 2026-12-29 som «**Blokkert:** merket kommer ikke
fram til basen ennå — issue #11». Det er ikke lenger sant: klienten begynte å
sende `capture_trigger` i v0.35, og #11 ble lukket 2026-08-22. Setningen står
her strøket og ikke slettet, fordi den har vært lest som gjeldende i tre
måneder. Forbeholdet som fortsatt gjelder er det neste avsnittet i
v0.35-oppføringen: donasjoner fra v0.29–v0.34 har feltet som `NULL`, og de
radene kan ikke telles bakover.*

### ÅP-U1 — OCR-heuristikkens avviksterskel · label `ui`
> «OCR-finpussing av poeng (ML Kit, on-device, **UKALIBRERT heuristikk**): ≤ 0,2
> avvik → sømløs oppdatering; > 0,2 → «kunne ikke se treffene»»
> — UI-spec §12, linje 166

Skjermlayouten på Kongsberg-apparatet er ikke modellert
(`android/…/OcrVerifier.kt:14`). Grensa 0,2 er valgt, ikke målt.

**Fikk større konsekvens i v0.27.** Heuristikken plukket alle desimaltall i
[0, 10.9] fra hele skjermbildet, og *antallet* tall styrte en dialog: leste den
ett tall for mye eller for lite, fikk brukeren et avviksvarsel der det før ble
stille forkastet som `Inconclusive`. Grensa på 10 tall silte bort de groveste
tilfellene, men et enkelt streiftall gjorde en korrekt serie til et «skjulte
treff»-varsel.

**Plasseringen er modellert i v0.38 (eiers bestilling 2026-12-31).** Poenglista
leses som en tabell med løpenummer — 1, 2, 3 … uten hull — og `SUM` og antall
skudd leses hver for seg som kontroll. Snittraden rett under lista (`8.8 ↑` på
Kongsberg MPX), som var den konkrete falske kilden i feltmaterialet, faller fordi
den ikke har noe løpenummer. Begrunnelsen står i `android/ARCHITECTURE.md`, «OCR
leser der poenglista står».

**Punktet er ikke lukket, og det er terskelen som står igjen.** 0,2 er uendret og
fortsatt valgt, ikke målt — det var med vilje: svaret på et falskt varsel er å
modellere plasseringen, ikke å flytte grensa. Det som nå mangler er en felttest
av begge deler: at avgrensningen *finner* lista på ekte foto (en avlesning som
alltid svarer «ingen mening» er finpussingen skrudd av uten at noe sier fra), og
at 0,2 er riktig verdi når den først sammenligner.

### ÅP-U2 — `RING_STEP_CM` · label `ui`
Ringavstanden på Kongsberg-skiva i cm per ringsteg er plassholder
(`android/…/Stats.kt:20`). Verdien går inn i klikkforslag og spredningsmål, så
den forplanter seg til alt som presenteres i cm.

### ÅP-B1 — Karantenetersklene for telefonsøk · label `backend`
> «5 mislykkede telefonsøk på én dag → karantene. **Anbefaling:** 1 dag karantene
> ved første overtredelse, eskalerende til 7 dager ved gjentakelse.»
> — backend_spec §3.1, linje 390–396

Speccen oppgir dette som en anbefaling, ikke som en besluttet verdi. Samme
avsnitt nevner IP-heuristikk og CAPTCHA ved terskel uten å tallfeste noen av dem.

---

## B. Feltinnhold og datamodell

### ÅP-K2 — Konkret feltinnhold i forskningsdatasettet · `TODO(eier)`
> «Det **konkrete feltinnholdet** i forskningsdatasettet er ikke avklart ennå.
> Fable skal etablere strukturen … og la selve feltdefinisjonene være et tydelig
> merket, utfyllbart punkt.»
> — kjerne-spec §6, linje 123–125; gjentatt §8, linje 145

Speilet i `backend_spec.md:324`
(`# TODO(eier): konkret feltinnhold for forskning ikke endelig avklart`) og
markert tre steder i koden: `backend/app/models/research.py:42`,
`backend/app/services/research_filter.py:15`,
`backend/app/routers/research.py:154`.

Konsekvens i dag: `research_filter.py` er en **tillatelsesliste** nettopp fordi
lista ikke er endelig — ukjente nøkler droppes stille i stedet for å bli delt som
standard. Når feltlista foreligger, er det den filen som utvides.

### ÅP-B2 — Skadedata: navn og feltliste stemmer ikke med eieravklaringen · label `backend`
> «**EIERAVKLARING 2026-08-06:** … 1. Egen bryter i `ResearchSharingPreference`
> (forslag: `share_wound_data`), av som standard. 2. `outcome`, `follow_up` og
> `ran_m` inn på tillatelseslista.»
> — backend_spec §7, linje 300–320

Implementert er en bryter som heter `share_injury_data`, med feltlista `wounded`,
`injury`, `hit_placement`, `shots_fired`, `tracking_distance_m`,
`tracking_time_min`, `dog_used`, `recovered` (backend_spec §7, linje 290–299).

Åpent: om de tre feltene i eieravklaringen er de samme opplysningene under andre
navn, eller tre felter som mangler. Krever at ÅP-K2 lander — feltnavn kan ikke
harmoniseres mot en liste som ikke finnes.

### ÅP-U3 — Dødelig-sone-radius per art × vinkling · label `ui`
> «Tabellverdier (minste halvakse ved hver vinkel), **kildebelagt**. Dette er nå
> hele sonedatajobben.»
> — UI-spec §10 punkt 1, linje 135

Uten disse tallene har hele Innsikt-flaten ingen modell bak fargene. UI-spec §9
lister «kilder for dødelig-sone-radier» som eget hjelpepunkt — kildene skal altså
vises til brukeren, ikke bare brukes.

### ÅP-U4 — Vinkeltaksonomien er ikke verifisert · label `ui`
> «Provisorisk 30°/60° + side/front/bak beholdt, men *ikke verifisert*. Hentes fra
> BH-materialet før implementasjon; skytter-oppgitt-vinkel er en kjent
> målefeilkilde å håndtere i forskningsdesignet.»
> — UI-spec §10 punkt 2, linje 136

### ÅP-U5 — «Dyret løp kortere enn x meter» — er x artsavhengig eller 100? · label `ui`
UI-spec §4 (linje 60) sier utfallet «dødelig» er operasjonalisert som «dyret løp
kortere enn x meter, **x artsavhengig**». UI-spec §8 (linje 122) sier «dyret løp
kortere enn **100 meter**». De to kan ikke begge være riktige, og kriteriet går
rett inn i jaktloggen og i forskningsdataene.

### ÅP-B13 — Skivebildene: koblingen fjernes, og vellykkede scans lagrer koordinater · label `backend`

**Retningen er avklart av eier 2026-08-20.** Den erstatter en tidsfrist på
skivebildene — 3 år ble diskutert og forkastet, fordi en frist utsetter
koblingen i stedet for å fjerne den, og fordi den krever en ryddejobb som ikke
finnes (ÅP-E2 er den samme mangelen ett annet sted).

**Del 1 er LUKKET 2026-08-21. Del 2 står åpen, og holder punktet åpent.**

Del 1 ble ikke lukket av at koden var skrevet, men av en observasjon: en ekte
donasjon kom inn i produksjon 2026-08-21 etter frikoblingen — `failed_analyses`
gikk fra 9 til 10 rader, mot et skjema uten `series_id` og uten `user_id`. En
donasjon *kan* dermed ikke bære en kobling til en konto; det er lest i basen,
ikke sluttet fra koden. `personvernerklaring.txt` ÅPENT PUNKT 6 er lukket på
samme observasjon.

### Målingen fra før frikoblingen — den kan ikke gjøres om igjen

Talt i produksjonsdatabasen 2026-08-21, rett før migrasjon `b8d24a0f5c17`:

| | |
|---|---|
| Rader i `failed_analyses` | **9** |
| Av dem med `series_id` | **6** |
| Av dem med `user_id` | **0** |

Det er altså **seks koblinger til en konto som forsvant** — ikke null, og ikke
elleve. Tallene står her fordi de er umulige å hente i ettertid: etter
migrasjonen finnes ikke kolonnene å telle.

**Avviket mot tallene i ÅP-E11, som ser ut som de teller det samme:** de gjør
det ikke, og de har tre ulike kilder.

- **9** er rader i databasen, målt 2026-08-21.
- **7** («sju objekter, 16 096 622 byte») er *objekter i R2*, målt av
  kopieringsjobben 2026-08-18. En rad uten `object_key` — en donasjon der
  opplastingen feilet — har ingen objekt å telle.
- **11** er ingen telling i det hele tatt. Det er **rad-ID-en** til
  verifikasjonsdonasjonen i ÅP-E11 steg 3 («rad 11»), og ID-er er en sekvens,
  ikke en beholdning. At ID 11 er utdelt mens bare 9 rader finnes, er ventet:
  `POST /v1/failed-analyses` gjør `flush()` for å få ID-en *før* opplastingen,
  og ruller raden tilbake hvis R2 svarer feil — sekvensverdien er da brukt opp.
  Nettopp det skjedde gjentatte ganger under de fire feilkonfigurasjonene
  2026-08-18 (ÅP-B12).

At «11» ble lest som et radtall, skjedde i en samtale og ikke i denne fila —
men det er verdt å ha skrevet ned hvorfor de tre tallene ikke skal stemme
overens.

### Det som skal bygges

1. ~~**`series_id` skal ikke lagres på donasjonen.**~~ **LUKKET 2026-08-21
   (B-52).** Ruten tar ikke lenger imot feltet, og migrasjon `b8d24a0f5c17`
   dropper kolonnen — også for radene som alt fantes, siden en «vi slutter å
   skrive den»-løsning ville latt seks eksisterende koblinger stå igjen.
   `user_id` på samme tabell ble droppet i samme migrasjon: den var tom, men
   en ferdig oppkoblet fremmednøkkel til `users` er en mulighet det nå kreves
   en ny migrasjon for å gjenåpne. **Ingen klientendring var nødvendig** —
   FastAPI ignorerer skjemafelt ruten ikke erklærer, og et 4xx ville vært
   ikke-`retryable` og dermed stille tap av donasjonen.
2. **Vellykkede scans skal ikke lagre bildet i det hele tatt**, bare
   treffkoordinatene (f.eks. polarkoordinater per poengenhet). Det gjelder
   taggen `ocr_match` (`android/KONTRAKT.md` §2), altså donasjonen som sendes
   når kjernen og OCR var enige. **Ikke bygget.**

**Del 2 er en kontraktendring, og halve jobben ligger hos klienten.** `image`
er påkrevd i ruten, og koordinater finnes ikke som felt; klienten køer sidecar
og JPEG (`android/KONTRAKT.md` §2–§3) og må slutte å legge ved bildet for
`ocr_match`. Meldt som **issue #10** med label `ui` 2026-08-21, med forslag om å
gjenbruke `{r_rel, theta, decimal, integer}` fra `/v1/stats` (`models/training.py`,
`Shot`) — det er kjernens §3-output, allerede kontraktfestet, og svarer til
«polarkoordinater i poengenheter». Serverhalvdelen bygges ikke før feltnavnene
er avtalt: et endepunkt uten kaller blir aldri verifisert (rot-`CLAUDE.md` §7.3).

**Konsekvensen som bør ses før det bygges:** `ocr_match`-bildene er det eneste
materialet som viser kjernen på en scan som *gikk bra*. ÅP-U14 trenger
over-deteksjon, og den ligger i `rejected` og `ocr_mismatch`, så den rammes
ikke — men muligheten til å etterprøve en vellykket analyse mot bildet
forsvinner. Hva koordinatene skal inneholde for at det fortsatt skal være
kalibreringsmateriale, er en del av oppgaven.

### Midlertidig unntak i testfasen — testbryteren sender bilder med vilje

**Opprettet 2027-01-02 på eiers bestilling. Issue #29 (backend), UI-halvdelen er
et eget issue.**

Retningen over sier at vellykkede scans skal sende **koordinater og ikke bilde**.
Testbryteren «Send alle bilder (test)» i Utvikler-menyen gjør det **motsatte, med
vilje**: den er av som standard, og slått på sender den hvert bilde med
analyseresultat, OCR-verdier, `gate_summary` og brukerens valg. Taggen er
`test_sample`.

Unntaket finnes fordi materialet ÅP-K8 mangler ikke kan skaffes på annen måte i
dag: koordinatveien i del 2 er ikke bygget, og uten bildene finnes det ingenting
å etterprøve en analyse mot. Å vente på del 2 ville betydd å samle inn
ingenting i hele testfasen.

**SLUTTBETINGELSEN, og den er en betingelse og ikke en intensjon:**

> **Bryteren og `test_sample` fjernes før butikklansering.** Lanseringen er ikke
> klarert så lenge bryteren finnes i en utgitt APK.

Formuleringen er bevisst bundet til en hendelse som uansett må skje, ikke til en
dato eller en hensikt. Et unntak med «ryddes opp senere» blir permanent, og dette
unntaket gjelder nøyaktig den koblingen resten av ÅP-B13 ble laget for å fjerne.

**Hva som må gjøres når betingelsen inntreffer:** bryteren ut av klienten,
`test_sample` ut av `FailedTag` og `contracts/openapi.json` — og en avgjørelse om
hva som skjer med radene og objektene som alt er samlet inn. Den avgjørelsen er
eiers og er **ikke** tatt; den hører ikke hjemme i koden.

**Tre ting som gjør omfanget større enn det ser ut (verifisert 2027-01-02):**

- **Ruten har ingen kvote og ingen ratebegrensning.** `ratelimit.py` brukes bare
  av `/v1/feedback` og `/v1/friends`, og `app/main.py` har ingen middleware.
  «Send hvert bilde» er dermed ubegrenset, med inntil 8 MB per bilde
  (`MAX_UPLOAD_BYTES`).
- **En kvote per bruker kan ikke legges på uten å oppheve B-52.** Raden har
  ingen `user_id` — den ble fjernet i `b8d24a0f5c17` nettopp for at donasjonen
  ikke skal kunne knyttes til en konto. En begrensning måtte derfor vært per IP
  (i minnet, per maskin — ÅP-B9 sier den alt er unøyaktig med to maskiner) eller
  global. Det er ikke en anbefaling, det er en opplysning om hvilke valg som
  finnes.
- **Ingenting håndhever lagringsfristene** (ÅP-B14). I testfasen blir
  `test_sample` etter alt å dømme den hyppigste verdien i tabellen — hvert bilde,
  ikke bare de som gikk galt — og den vokser inn i et punkt som allerede er
  åpent.

TODO(eier): om noen av de tre skal gjøres noe med før bryteren tas i bruk, eller
om testfasen er kort nok til at de kan stå. Meldt, ikke besluttet.

---

## C. Åpne designspørsmål fra eier

Punkter der eier selv har satt spørsmålstegn i speccen.

### ÅP-U6 — Gir kapabilitetskartet mening? · label `ui`
> «### Kapabilitetskart (sekundærvisning) **[Usikker på denne - gir den mening?]**»
> — UI-spec §5, linje 87

Ikke bygget. Innsikt-matrisen (v0.7, UI-spec §13) dekker deler av samme behov, så
spørsmålet er om kartet fortsatt har en rolle.

### ÅP-U7 — Hvor hører «år uten skadeskudd» hjemme? · label `ui`
> «**«År uten skadeskudd»** [Denne hører kanskje til kompetansekortet?]»
> — UI-spec §5, linje 93

Speccen sier samtidig at målet skal plasseres «i refleksjon/historikk, aldri som
et grønt lys i planleggingen» (linje 96) — de to utsagnene trekker i hver sin
retning.

### ÅP-U8 — Skal mørk modus kunne sensorstyres? · label `ui`
> «mørk modus (kan det sensorstyres? Bør i tilfelle også være valg)»
> — UI-spec §9, linje 131

I dag: lys/mørk/system som eksplisitt valg (UI-spec §12, «Profil»).

### ÅP-B3 — Er `trend` riktig størrelse? · label `backend` + `ui`
> «Merk at dette er en **retning** (en differanse), ikke et løpende snitt. Skal
> klienten vise nivået over de siste tjue skuddene, er det `avgScore` med et
> vindu — et annet felt og et annet delingsvalg.»
> — backend_spec §3, linje 213–220

Klienten har siden bygget en trendgraf på rullende 20-skudds-snitt (UI-spec §21,
«Serier»). Åpent: om `trend`-feltet fortsatt skal være en differanse, og om en
venn skal kunne se grafen — sistnevnte krever i så fall et nytt delingsvalg og et
nytt endepunkt.

### ÅP-B4 — Hvem eier sannheten når serie-synken kommer? · label `backend` + `ui`
> «**Serie-synk-køen er bevisst IKKE bygget ennå.** To parallelle synkveier over
> samme data (blob + per-post `/v1/stats`) bør ikke finnes før det er avgjort
> hvilken som eier sannheten. **Forslag:** bloben eier «alt mitt», `/v1/stats`
> eier det som skal kunne deles/aggregeres.»
> — backend_spec §13, linje 534–537

Forslaget er ikke bekreftet. Beslutningen må tas før §5-synken bygges, ikke etter.

### ÅP-U9 — Når tilbys forskningssamtykke? · label `ui`
Tre ulike svar i samme dokument:
- «etter fem skutte serier» (UI-spec §1, linje 21)
- «etter tredje fullførte økt» (UI-spec §7, linje 116)
- «jaktmål først, forskning tidligst 2 serier senere» (UI-spec §14, v0.8)

Klienten kan bare implementere én av dem.

### ÅP-U10 — Veikart, ikke besluttet omfang · label `ui`
> «Papirskive-støtte med auto-gjenkjenning; dyrefigur-CV; bevegelige mål i
> modellen; personlige målsettinger per stilling; **gamifisering av øvingen** …
> må balanseres mot at appen ikke skal oppmuntre til uforsvarlige skudd eller
> gjøre skadeskyting til «poengtap» som frister til underrapportering.»
> — UI-spec §10 punkt 4, linje 138

Parkert som veikart. Står her for at det ikke skal bli glemt, ikke fordi det
haster.

---

## D. Krever eier — juridikk, kontoer og drift

Ingen av disse kan lukkes av en instans. De blokkerer reell funksjonalitet.

### ÅP-E1 — Personvernerklæring + DPIA før forskningsdata samles inn
> «Personvernerklæring må foreligge, og det må avklares om Datatilsynet krever
> DPIA (sannsynlig, gitt forskningsformålet og sensitiviteten i jaktdata).
> Endepunktet kan bygges teknisk før dette, men **reell innsamling fra brukere
> venter til det juridiske er på plass**.»
> — backend_spec §7, linje 325–328; gjentatt §9, linje 369–370

Holdes av `RESEARCH_ENABLED` (backend) og `Dialogs.RESEARCH_ENABLED` (klient),
begge av. ÅP-B2 gjør ikke vurderingen mindre nødvendig — et mer sensitivt felt
gjør den mer nødvendig.

### ÅP-E2 — Ingen rutine tømmer `research.deletion_requests`
> «Selve slettingen i forskningslageret er et **manuelt/driftsansvar** — det
> finnes ingen jobbkjører som tømmer `research.deletion_requests`. `completed_at`
> er kolonnen den kvitteres i.»
> — backend_spec §9, linje 366–368

En bruker som har slettet kontoen sin, har fått en anmodning lagt inn — ikke
data slettet. Det er en forpliktelse med en frist, ikke et teknisk løst punkt.

### ÅP-E5 — Apple: utviklerkonto og verifisert domene
> «Krever Apple Developer Program + verifisert domene, fordi Sign in with Apple på
> Android går via web-flyten. Services ID-en er verdien.»
> — backend_spec §1 og §15, linje 582–586

Endepunktet er bygget og røres ikke. Klientknappen finnes ikke.

### ÅP-E7 — Eget domene for API og OAuth-redirect
> «Domene: eget domene for API-endepunkt og OAuth-redirect-URLer.»
> — backend_spec §0.1, linje 416

I dag `bestefar-api.fly.dev`. Domenet `jegeropplæring.no` finnes; e-postadresser
må bruke punycode-formen (`xn--jegeropplring-cgb.no`).

### ÅP-E8 — App-navn og språkstøtte før butikklansering
> «Bokmål i v1; **app-navn avklares før butikklansering**. Støtte for systemspråk
> / andre relevante språk.»
> — UI-spec §10 punkt 3, linje 137

**To ting til som må gjøres i samme runde som lanseringen** (ført inn
2026-08-23, backend):

- **Debug-avtrykket ut av `assetlinks.json`.** Det ligger der nå for å kunne
  teste App Links på et debug-bygg (B-55, `ANDROID_CERT_FINGERPRINTS` i
  `config.py`). En debug-keystore er ikke hemmelig — passordet er «android» og
  stien er standard — så etter lansering ville hvem som helst med den kunne
  lage en app som fanger lenkene til domenet vårt. Risikoen er liten mens
  appen ikke er i butikk, og ikke liten etterpå.
- **Play App Signing-avtrykket inn.** Er den på, signerer Play appen på nytt,
  og avtrykket vi har er bare *opplastingsnøkkelen*. Uten Plays eget
  signeringsavtrykk slutter invitasjonslenkene å virke i det øyeblikket folk
  installerer fra butikken — verdien står i Play Console under «App signing».

Begge er én `flyctl secrets set ANDROID_CERT_FINGERPRINTS=…` eller én linje i
`config.py`, men ingen av dem oppdages av noe: symptomet er at lenken stille
åpner nettleseren.

### ÅP-E9 — Telefon-OTP krever betalt SMS-leverandør
> «Telefonnummer (OTP) **utsatt til v2** — krever betalt SMS-leverandør
> (Twilio/Vonage o.l.)»
> — backend_spec §1, linje 19–21

Konsekvens i dag: telefoninvitasjoner til lag får `delivery_status: failed` med
lenken vedlagt, så klienten kan dele den via ACTION_SEND (backend_spec §4).

### ÅP-E13 — Migrasjonen kan lykkes mens utrullingen feiler, og da står gammel kode mot nytt skjema

**Observert i produksjon 2026-12-31**, under utrullingen av `e8c42d1b05f7`
(droppet `metadata_json`). `Deploy backend` `53002341644`, første forsøk:

```
✔ release_command 8654152c701ed8 completed successfully
WARN error refreshing lease for machine …: context deadline exceeded
✖ [1/2] Failed to clear lease for 0804d76be264d8: lease not found
Error: Unrecoverable error: checking lease for Machine …: net/http: request canceled
```

**Migrasjonen gikk gjennom. Maskinrullingen gjorde det ikke.** Feilen er Flys
maskin-API (lease-kall som time-er ut), ikke vår kode — men følgen er vår:
skjemaet var uten kolonnen, mens begge maskinene fortsatt kjørte kode som har
`metadata_json` i modellen og dermed lister den i INSERT-en. I det vinduet ville
**hver eneste `POST /v1/failed-analyses` svart 500**. Rettet ved å kjøre
deploy-jobben på nytt; `> [1/2] Updated machine config` og `[2/2]` kom da, og
begge maskinene står nå på ny kode. Vinduet varte ca. tre minutter
(16:51:53–16:54:39 UTC).

**Det som gjør dette til et punkt og ikke bare uflaks:** `GET /health` svarte
`200` med `database: ok` hele veien, fordi den ikke rører den kodestien. Vi hadde
altså ingen måte å se tilstanden på utenfra. Jeg oppdaget den bare fordi jeg
leste deploy-loggen linje for linje etter at jobben ble rød — hadde jobben vært
grønn og bare rullingen delvis feilet, ville ingenting sagt fra.

**Antakelsen som ble falsifisert:** både `a3f7c1e59b24` og `e8c42d1b05f7`
begrunner engrepsmigrasjonen med at vinduet varer «noen sekunder» og at 500 er
`retryable`, så donasjonen kommer fram senere. Det første er ikke garantert.
Varer vinduet til noen oppdager det manuelt, er «retryable» avhengig av at
klienten fortsatt har køen sin.

Åpent, og det er en avveining eier bør ta:

- **Tofase-slipp for destruktive skjemaendringer** (expand/contract): først
  slippe kode som ikke refererer kolonnen, så droppe den i en senere utrulling.
  Da er det aldri gammel kode mot nytt skjema, uansett hvor lenge rullingen
  henger. Prisen er to runder per kolonnefjerning.
- **Eller: la det stå, og gjør tilstanden synlig** — noe som sier fra når
  `release_command` har kjørt men maskinene ikke er rullet. Billigere, men
  oppdager feilen i stedet for å hindre den.

Det som uansett gjelder fra nå: **en rød deploy skal leses i loggen, ikke bare
ses.** «Deploy feilet» og «deploy feilet etter at migrasjonen gikk gjennom» er
to helt ulike tilstander, og bare den andre krever handling med én gang.

**Utvidet 2027-01-02: punktet handler ikke om maskinrullingen, det handler om at
produksjonstilstanden er usynlig.** Tre daterte observasjoner på to døgn, alle
samme hull — vi kan skrive til produksjon og rulle ut til den, men ikke lese den:

1. **2026-12-31 — delvis maskinrulling usynlig.** Beskrevet over. `GET /health`
   svarte `200` med `database: ok` gjennom hele vinduet der hver
   `POST /v1/failed-analyses` ville gitt 500. Oppdaget bare ved å lese
   deploy-loggen linje for linje.
2. **2027-01-02 — per-maskin-verifisering forsøkt, og den lot seg ikke gjøre.**
   Etter utrullingen av `user_confirmed` (#19) forsøkte jeg å bekrefte verdien
   på hver maskin for seg, lesende, med `fly-force-instance-id` mot
   `/openapi.json`. Begge kallene svarte med verdien — men svarene bærer ingen
   `fly-machine-id`, bare ulike `fly-request-id`, **så det lar seg ikke avgjøre
   hvilken maskin som svarte.** Det kan ha vært samme maskin to ganger.
   Per-maskin-beviset måtte fortsatt komme fra deploy-loggens `[1/2]`/`[2/2]`.
3. **2027-01-02 — ingen lesevei til det vi nettopp rullet ut.** At
   `user_confirmed` faktisk *lagres*, og ikke bare besvares med 201, lot seg
   ikke bekrefte. `grep '@router\.'` i `app/routers/failed_analyses.py` gir én
   linje, `@router.post` på 172. Svarmodellen `DonasjonMottatt` har ett felt,
   `id` — ingen `object_key`, ingen `tag`. Eneste vei er produksjonens
   `DATABASE_URL`, som bare eier har. En 201 er her nøyaktig den «stille
   suksessen» rot-`CLAUDE.md` §7.3 advarer mot: feil feltnavn i multipart ga
   201 med tomme poenglister en gang, og ingen så det.

**Følgen for de to alternativene over:** «gjør tilstanden synlig» er ikke lenger
bare et billigere alternativ til tofase-slipp. Det er den eneste av de to som
også treffer observasjon 2 og 3, og de har ingenting med destruktive
skjemaendringer å gjøre.

**Et vilkår som må med, ellers gjenåpner rettelsen noe som var lukket med
vilje:** mottaket er skrive-bare fordi raden ikke skal kunne knyttes til en
person (B-52, `series_id` og `user_id` fjernet i `b8d24a0f5c17`). Fraværet av en
leserute er altså **ikke** en forglemmelse. En leseflate her må derfor være
aggregert og ikke-identifiserende — et antall per `tag`, ikke en rad. Blir den
per rad, er terskelen B-52 ble laget for å sette, borte igjen.

TODO(eier): om dette skal bygges, og i hvilken rekkefølge. Kandidatene som er
meldt, ingen av dem besluttet: `/health` rapporterer `FLY_MACHINE_ID`, alembic-
revisjonen maskinen faktisk ser, og en kodeidentifikator (treffer 1 og 2); og
`object_key` i 201-svaret, siden nøkkelen inneholder tag-verdien og klientens
egen kvittering da ville bevist den lagrede verdien (treffer 3, men eksponerer
lagringsoppsettet for klienten — lagt fram med den motforestillingen).

---

## E. Uavklart teknisk retning

Ikke gjeld — beslutninger som mangler.

### ~~ÅP-B12 — `/health` sier «r2» også når lagringen er ubrukelig~~ · **LUKKET 2026-08-18**

Bygget som B-51. **Ingen av de to foreslåtte utfallene ble valgt.**
Feilkonfigurasjon teller *ikke* som «ikke konfigurert» — det ville vært å
behandle en feil som et fravær, nøyaktig fellen `BackupKeys.resolve` gikk i
(rot-`CLAUDE.md` §7.3), og `objstore` har forbudt det for opplastingsveien
siden B-45. Det ble heller ikke et eget felt, for da hadde `bilder` fortsatt
sagt `"r2"` mens lagringen ikke virket, og det er selve påstanden som var
usann.

I stedet fikk `bilder` en **tredje verdi**, som `database` allerede hadde:
`r2` | `ikke konfigurert (§6)` | `feilkonfigurert (<hva>)`. Bare et helt tomt
oppsett er «av»; halvveis satte secrets er «feilkonfigurert», med navnene på de
manglende i teksten. `POST /v1/failed-analyses` avviser det feilkonfigurerte
tilfellet før kroppen leses og logger hvilken tilstand det var; `kan_brukes()`
er definert som «`tilstand()` sier `r2`», så mottaket og `/health` ikke kan
komme i utakt igjen.

Sjekkene er de som er **alltid** feil, og de kjører uten nettverk: linjeskift
eller mellomrom rundt en verdi, `R2_ENDPOINT` som ikke er en URL eller har sti,
`R2_BUCKET` med skråstrek, `R2_ACCESS_KEY_ID` som ikke er 32 tegn. Den tredje
produksjonsfeilen — token uten EU-jurisdiksjon — er **fortsatt bare synlig ved
et faktisk kall**, og `tools/r2_check.py` kjører nå de lokale sjekkene først så
den ikke bruker en rundtur på å oppdage noe som var åpenbart.

Se `backend/BESLUTNINGER.md` B-51 for det som ble forkastet og hvorfor.

### ÅP-B10 — 34 av 48 svar er utypet, så kontrakten beskriver dem ikke · label `backend`
Målt 2026-08-08 ved generering av `contracts/openapi.json`. **De 14 rutene
Android-klienten faktisk kaller, har fått `response_model`** (lista i
`contracts/README.md`). De øvrige 34 er annotert `-> dict`, og FastAPI kan bare
utlede `{"type": "object", "additionalProperties": true}`.

Konsekvensen for de 34: den innsjekkede kontrakten forteller hvilke ruter som
finnes og hva de tar imot, men ikke hva de svarer med. `backend/KONTRAKT.md`
beskriver svarene i prosa; ingenting holder de to i takt.

Det gjenstående er venne-, lag- og forskningsflatene, `/v1/stats`, `/v1/profile`
og `/health` — altså det klienten ennå bare har front-end-skjelett for.

Åpent: om resten skal få modeller, og når. **Det er ikke gratis.** En
`response_model` filtrerer svaret, så et felt som i dag sniker seg med,
forsvinner uten at noe feiler. `PUT /v1/profile` er det konkrete eksempelet:
den legger på `advarsel` *bare* når et visningsnavn venter på moderasjon, og en
modell som glemmer det feltet ville fjernet meldingen brukeren skal se — stille,
og bare i det ene tilfellet en test sjelden dekker. Rekkefølgen bør derfor følge
hva klienten tar i bruk, ikke hva som er raskest å skrive.

### ÅP-B9 — Feedback-kvoten teller i minnet, per maskin · label `backend`
> «Holder for MVP med én maskin. Ved flere Fly-maskiner er telleren per maskin —
> den reelle grensen blir da N x limit.»
> — `backend/app/ratelimit.py`, modul-docstring

`FEEDBACK_RATE_PER_HOUR` er 5, men Fly kjører to maskiner, så den faktiske
grensen er 10 per IP per time. E-postkodene ble flyttet til basen av nettopp
denne grunnen; `/v1/feedback` ble stående igjen.

Åpent: om grensen skal flyttes til basen slik `services/quarantine.py` og
e-postkodene allerede er, eller om 10/time er en akseptabel grense — i så fall
bør tallet i konfigurasjonen si det, ikke halvparten av det.

Merk at selve verdien 5 heller ikke har noen dokumentert begrunnelse
(`backend/BESLUTNINGER.md`, «uten dokumentert begrunnelse»).

### ÅP-B6 — `GET /v1/teams/near` sorterer i Python · label `backend`
> «Det holder lenge, men må byttes til PostGIS eller en geohash-kolonne når
> tabellen vokser.»
> — backend_spec §4, linje 239–241

Åpent: hvilken av de to, og ved hvilket antall lag.

### ÅP-B14 — Ingenting håndhever lagringsfristene · label `backend`

Eier besluttet 2026-08-20 en oppbevaringstid per kategori driftsdata.
**Verdiene står i `personvernerklaring.txt` ÅPENT PUNKT 2 og skal ikke
gjentas her** — to kopier av en frist blir før eller siden to ulike frister.

Det som mangler er alt: det finnes ingen ryddejobb i koden, og ingen av
fristene håndheves. Brukte engangskoder, tilbakekalte økter,
karanteneoppføringer med IP, leverte meldinger, ubesvarte invitasjoner,
avstemninger og meldinger til utvikleren blir stående til kontoen slettes —
og de tre siste også etter det.

**Derfor kan ÅPENT PUNKT 2 i erklæringen ikke lukkes av at tallene er
bestemt.** Erklæringen sier hva som skal skje, ikke hva som skjer, og en
erklæring som lover sletting uten at noe sletter er verre enn ingen — det
står allerede i den fila, og det er fortsatt sant. Punktet her lukkes når en
jobb faktisk kjører og det kan vises hva den slettet.

Åpent: hva som kaller den (samme spørsmål som ÅP-B7 — se vurderingen der),
og om slettingen skal være hard eller en anonymisering for de kategoriene som
har verdi i aggregat.

Merk at skivebildene **ikke** hører hjemme her: de løses ved frikobling
(ÅP-B13), ikke ved en frist.

### ÅP-B7 — Frister avgjøres lat · label `backend`
> «Nå som push (fase 8) er på plass **bør et periodisk kall legges inn**, så
> varselet går ut på fristen og ikke ved neste besøk.»
> — backend_spec §11, linje 460–465

Gjelder lederavstemning og inaktiv-leder-utfordring, begge med 7-dagers frist.
Åpent: hva som skal kalle det — Fly cron, ekstern pinger, eller noe annet.

**Ryddejobben i ÅP-B14 trenger det samme (vurdert 2026-08-20).** Vurderingen,
uten at noe er valgt:

- **Mekanismen er én oppgave.** Begge trenger nøyaktig det samme: noe som kjører
  uten at en bruker har spurt om noe. Å bygge to måter å bli kalt på ville gitt
  to steder å glemme, og valget mellom Fly cron, ekstern pinger og noe annet er
  det samme valget i begge tilfeller. Det er også dette valget som blokkerer
  begge — ingen av jobbene kan skrives ferdig uten å vite hva som kaller dem.
- **Jobbene er to oppgaver**, og de hører til hver sin risikoklasse. ÅP-B7 gjør
  en avgjørelse tidligere enn den ellers ville blitt gjort; kjører den for ofte
  eller to ganger, skjer det ingenting galt, og verste utfall er et varsel som
  kommer sent. ÅP-B14 **sletter**, og en feil der er ugjenkallelig og treffer
  data brukeren ikke kan skaffe igjen. Den trenger ting den andre ikke trenger:
  tørrkjøring, tall per kategori før og etter, en øvre grense per kjøring, og en
  logglinje som kan siteres i erklæringen. Å slå dem sammen til én funksjon
  ville gitt slettingen samme letthet som avstemningen.
- **Hastene er ulike.** ÅP-B7 er en brukeropplevelse. ÅP-B14 holder
  `personvernerklaring.txt` ÅPENT PUNKT 2 åpent, og det punktet står mellom
  utkastet og en erklæring som kan publiseres.

Konklusjonen som *ikke* er trukket: hvilken mekanisme. Den er fortsatt det
åpne i dette punktet, og bør avgjøres én gang for begge.

### ~~ÅP-B15 — Ingen avhengighet har øvre grense, så CI måler også oppstrøm~~ · **LUKKET 2026-12-31**

Eier avgjorde samme dag punktet ble meldt: **lockfil.** Bygget som B-56.

`backend/requirements.lock` (37 pakker) og `requirements-dev.lock` (samme lås +
seks pytest-pakker, kompilert med `-c requirements.lock` så de ikke kan sprike).
Begge kompilert med `uv pip compile` for `x86_64-manylinux_2_28` / py3.12, og
begge bærer generatorkommandoen som header. `ci.yml`, `deploy-backend.yml` og
`Dockerfile` installerer nå fra låsen; `requirements*.txt` er fortsatt kravfila,
og er det lokal utvikling installerer — låsen er Linux-only, fordi
`psycopg[binary]` og `cryptography` er plattformavhengige hjul.

Rutinen som løfter låsen står i `backend/CLAUDE.md` («Avhengigheter»): egen
commit, full testkjøring **og** `gen_openapi.py --check`, ved behov og minst én
gang per kvartal. Fristen er en del av tiltaket — uten den er prisen for
reproduserbarheten et usynlig etterslep på sikkerhetsoppdateringer.

**Lås-sjekken kom samme dag** (eiers instruks, etter at punktet først ble lukket
uten den). CI-steget `Laasen er i takt med kravfila` kompilerer låsene til samme
sti og feiler på avvik, og står før installasjonen. Det avgjørende er at den
kjører **uten `--upgrade`** — uv beholder eksisterende pins som preferanser, så
oppstrøms-utgivelser gir ingen falsk rød. Med `--upgrade` ville sjekken vært
issue #18 om igjen. Verifisert begge veier før innsjekk; se B-56.

**Siste punkt lukket samme dag** (eiers instruks). `deploy-backend.yml` trigget
på `backend/**`, og hele backend-dokumentasjonen ligger under `backend/`, så hver
retting i `CHANGELOG.md` utløste en produksjonsutrulling — tre ganger
2026-12-31. Filteret har nå `'!backend/**.md'`. Mønsteret er bevisst `**.md` og
ikke `**/*.md`: GitHubs `**` matcher også skråstrek, og filene som utløste dette
ligger rett under `backend/`. Feiler det, feiler det i trygg retning — en
overflødig utrulling, aldri en manglende. Se B-58.

Teksten under er slik punktet ble meldt, og står uendret.

### ÅP-B15 (som meldt) — Ingen avhengighet har øvre grense · label `backend`

Alle linjer i `backend/requirements.txt` er `>=` uten tak, og både CI og
`Dockerfile` installerer med en bar `pip install -r`. Hver kjøring henter derfor
det som finnes den dagen, og to kjøringer av samme commit er ikke samme miljø.

**Det har slått ut én gang allerede** (issue #18, 2026-12-30): drift-sjekken mot
`contracts/openapi.json` ble rød fordi fastapi gikk 0.141 → 0.170 og begynte å
skrive `"format": "binary"` på et felt. Ingen hadde rørt backend-kode. Fordi
`main` ikke hadde hatt en kjøring siden 2026-11-14, festet feilen seg til
commiten som tilfeldigvis pushet etterpå — en som bare endret `README.md` — og
en rød `main` blokkerer alle tre områdene (rot-`CLAUDE.md` §6). Regenereringen
gjorde CI grønn, men fjernet ikke mekanismen.

**To ting dette gjelder, og de har ulik alvorlighetsgrad:**

- **Drift-sjekken** skal måle at noen endret en rute uten å regenerere
  kontrakten. Så lenge versjonene flyter, måler den *også* oppstrøms-utgivelser,
  og de to utfallene ser helt like ut i loggen. En sjekk som kan bli rød uten at
  noen har gjort noe galt, blir før eller siden lest som støy — og da fanger den
  ikke den ekte driften heller. Dette er en arbeidsflytkostnad.
- **`Dockerfile` installerer samme vei** (`requirements.txt`, ingen lockfil), så
  produksjonsimaget får det som var nyest da imaget ble bygget. Det er ikke
  nødvendigvis det settet CI testet, og vi har ingen måte å si hvilket sett som
  faktisk kjører i Fly. Dette er den som kan gjøre skade; den over er bare
  irriterende.

**Vurderingen, og hvorfor den ikke ble satt i verk i samme runde:** en lockfil
for CI *og* image treffer begge punktene, mens øvre grenser i
`requirements.txt` bare demper det første og må flyttes for hånd ved hver
oppgradering. Lockfil er derfor retningen. Men valget har en kostnad som må
tas med vilje: sikkerhetsoppdateringer slutter å komme av seg selv, og det må
finnes en rutine som løfter låsen — ellers bytter vi en synlig irritasjon mot
en usynlig etterslep. Verktøyet er heller ikke gitt (`pip freeze`,
`pip-compile`, `uv lock`), og `psycopg[binary]`/`cryptography` er
plattformavhengige hjul: en lockfil laget på Windows er ikke uten videre
installerbar på `python:3.12-slim`. Den må derfor lages i Linux-miljøet, ikke i
utviklerens venv.

Åpent: om vi vil ha låsen, og i så fall hvem som løfter den og hvor ofte.
Mellomløsningen hvis svaret drøyer, er å la CI kjøre drift-sjekken ukentlig på
`main` (`schedule:`), slik at en oppstrøms-endring viser seg som sin egen røde
kjøring i stedet for å feste seg til neste commit.

### ~~ÅP-U12 — Klienten bygges ikke av noen automatikk~~ · **LUKKET 2026-08-08**

Android-jobben kjører nå. `if: false` er fjernet, SDK-nedlastingen er kablet
inn, og jobben bygger `assembleDebug` med wrapperen.

**Valget som ble tatt:** last ned OpenCV-SDK-en i jobben og buffer den, framfor
en forhåndsbygget container. Bufferen er ikke en optimalisering — en jobb som er
treig nok blir slått av, og en avslått jobb var tilstanden punktet handlet om.
Tre ting bufres: OpenCV-SDK-en (nøkkel på versjonsnummeret, så en bump ikke
leverer feil versjon i stillhet), NDK og CMake under SDK-roten (den posten som
avgjør om jobben tar tre eller femten minutter), og Gradle-cachen via
`gradle/actions/setup-gradle`.

**Kun debug.** Release krever signeringsnøkkelen, som ligger utenfor repoet og
ikke hører hjemme i CI.

**Jobben er verifisert som en ekte port**, ikke bare grønn: `assembleDebug` ble
kjørt lokalt med en innført Kotlin-feil og med en innført C++-feil, og feilet
begge ganger. I tillegg sjekker jobben utfallet — at APK-en finnes og at
`lib/arm64-v8a/libbestefar_jni.so` ligger i den. Faller `add_subdirectory` av
`core/` ut av byggingen, fanges det der og ikke av exit-koden alene.

**Første kjøring ble rød på riktig måte.** SDK-en ble pakket ut i workspace, og
`setup-gradle` sin wrapper-validering fant `samples/gradle/wrapper/gradle-wrapper.jar`
inne i den. Valideringen har rett — en fremmed wrapper-JAR i kildetreet er
nøyaktig det den skal fange — så løsningen var å pakke SDK-en ut i
`~/opencv-android-sdk`, utenfor treet, ikke å slå av sjekken.

**Målt kjøretid:** 17m39s kald buffer (`31265758984`), **2m31s varm**
(`31295862290`). Kald buffer inntreffer bare når SDK- eller NDK-versjonen
bumpes, så 2m31s er tallet som gjelder i praksis — og det er lavt nok til at
ingen får noen grunn til å slå jobben av igjen. Det var hele risikoen ved å
åpne dette punktet.

`android/gradlew` er sjekket inn med modus `100644`, og `./gradlew` feiler med
«Permission denied» på Linux. Jobben gjør derfor `chmod +x` selv. Å sette
kjørbar-biten i git ble prøvd og forkastet: utvikleren jobber på Windows, der
git ikke fanger den biten, så den ville falt av igjen ved neste endring uten at
noen kunne se det. Ett steg i workflowen er billigere enn en regel ingen merker
at de bryter.

Se `docs/ARCHITECTURE.md`, «Bygg/CI», og `android/CLAUDE.md`.

### ÅP-U13 — `device_id` på backupen er alltid tom · label `ui`
Serveren tar imot `device_id` på `PUT /v1/backup` og eksponerer den både i
`GET /v1/backup/meta` og i `X-Backup-Device-Id`. Klienten sender den ikke, så
feltet er alltid `""` (`contracts/openapi.json`, `Backup.kt`).

Ingenting er ødelagt — 409-vernet hviler bare på `client_ts`. Men feltet later
som om det bærer informasjon, og «hvilken telefon lastet opp dette?» er
nøyaktig spørsmålet man stiller den dagen to enheter har overskrevet hverandre.

Åpent: **hva ID-en skal være.** En installasjons-UUID identifiserer
installasjonen og overlever ikke reinstall — som kanskje er riktig, siden det
er nettopp den nye installasjonen som skal gjenkjennes som «en annen enhet». Et
modellnavn er ikke unikt. En Android-ID er enhetsbundet og mer personidentifi-
serende enn resten av det vi sender. Valget er ikke tatt, og det er et
personvernvalg like mye som et teknisk et.

*Delvis avklart 2026-08-08 (v0.20):* `app_version` ble droppet — serveren tar
ikke imot den — og `schema_version` sendes nå fra `Backup.SNAPSHOT_VERSION`.
Se `android/KONTRAKT.md` §3 og §9.

### ÅP-B8 — Manuell moderasjonskø for visningsnavn mangler flate · label `backend`
> «Den manuelle køen krever en admin-flate som ikke finnes ennå; navn som passerer
> regelsettet **godkjennes derfor direkte**.»
> — backend_spec §3, linje 199–201

Speccen forutsetter «regelsett + evt. manuell kø». Bare halvparten finnes.

**Og halvparten som finnes har en rest som ser ut som mer enn den er**
(oppdaget 2026-08-11): `routers/profile.py` legger et `advarsel`-felt på svaret
fra `PUT /v1/profile` — «Navnet vises for andre når moderasjonen har godkjent
det». Feltet settes bare når `moderation.review` returnerer `pending`, og
**den returnerer aldri `pending`**: den gir `approved` eller `rejected`, og
ingenting annet. Grenen er død kode.

Det betyr at en klient som bygger mot svaret, kan komme til å implementere en
«navnet ditt er til vurdering»-tilstand som aldri inntreffer. Feltet fjernes
ikke nå — det er riktig den dagen køen finnes — men det skal ikke leses som en
fungerende mekanisme før den gjør det.

**Falske positiver har ingen brukervei** (2026-08-12): ordlista er ikke lenger
tom (B-43), og en delstrengsmatch på foldet form kan ramme et ekte navn — særlig
på tvers av fornavn og etternavn, der mellomrommet er borte. Veien ut er
`DISPLAY_NAME_ALLOWLIST`, som krever at en operatør setter en miljøvariabel.
Brukeren får bare «velg et annet navn», og har ingen måte å si fra på. Det er
den samme manglende flaten som over.

### ÅP-K3 — Konfidensmålet er en interim-heuristikk · label `kjerne`
> «Kvalitetsmålet skal være at beregnede poeng ikke matcher maskinens score, men
> **OCR er ikke implementert enda**. Det skal ikke prioriteres akkurat nå.»
> — kjerne-spec §3, linje 67

`confidence` er i dag en heuristikk over ringpasning og treffskår
(`docs/ARCHITECTURE.md:79`). Det egentlige kriteriet krever OCR i kjernen —
backend_spec §8 spør om skjerm-OCR bør flyttes fra ML Kit i klienten til kjernen,
og det spørsmålet er ikke besvart.

### ÅP-K4 — MPI-firkanten (cluster-senter-ikonet) · label `kjerne`
> «Ikke ferdig testet, men prioriteres ikke nå på grunn av lav marginal verdi og
> tidspress.»
> — kjerne-spec §3, linje 54

Målt til ~0 marginalverdi på tilgjengelig data (`docs/ARCHITECTURE.md:87`).
Resultat-skjemaet har et `aux`-utvidelsespunkt så den kan legges til uten
ABI-brudd. Åpent: om den noen gang skal wires inn.

### ÅP-K5 — Andre skive- og apparatoppsett enn DFS 100 m · label `kjerne`
> «**Skive:** Kongsberg elektronisk skive, fast skala. Ingen skivevalg i v1.»
> — UI-spec §3, linje 77

*Opprettet 2026-12-31 på eiers instruks. Dette hadde ikke punkt-ID fra før —
begrensningen sto bare som en setning i UI-speccen, og feltobservasjonen under
hadde dermed ikke noe sted å høre hjemme.*

Kjernen er bygget og verifisert mot **DFS 100 m**-skiva. Hva den gjør med andre
oppsett er udokumentert, og den har ingen måte å oppdage at den ser et annet
oppsett på.

**Første observasjon, felttesten 2026-12-29 kl. 15:09:32** (bildet ligger i
`Felttest\2026-12-29\`, rapportens §2.4). Fire ting er annerledes samtidig:

* **DFS 15 m** innendørs — annen ringgeometri enn 100 m-skiva
* **salong** — annen treffmarkør enn grovkaliber
* **mye overlapp i sentrum** — 25 skudd i ett utskutt hull
* annet lys enn resten av økten

Appen rapporterte 7 treff og 16 poeng, med status OK og konfidens 0,674 — altså
uten noe signal om at motivet var utenfor det kjernen kan lese. Skjermen viste
S-10 50 og SUM 248 for 25 skudd.

**Summen kan ikke verifiseres mot fotoet,** og bildet er derfor holdt utenfor
fasiten i rapporten: skjermen sto i «Alle skudd» og viste bare de **5 siste**
skuddene (21–25). Det er altså bekreftet at svaret er feil i størrelsesorden,
men ikke nøyaktig hvor feil.

**Det finnes tre ulike skjermsystemer i bruk i Norge (eier, 2026-12-31).**
Hvilke, og hvor utbredt hvert av dem er, **er ikke undersøkt** — det er ikke
gjort noen kartlegging, og tallet er eierens kjennskap til banene, ikke et
researchresultat. Konsekvensen er likevel klar: kjernen er bygget mot ett av
tre, og «Kongsberg elektronisk skive» i UI-speccen beskriver dagens
begrensning, ikke markedet. Før noe besluttes må det vites hvilke tre, om de
viser skiva vesentlig forskjellig, og hvor mange brukere som møter hvilket.

**Kongsberg-skjermen har selv tre zoomnivåer, og de viser treffene annerledes
enn standardvisningen (eier, 2026-12-31).** Dette er altså ikke bare et
spørsmål om andre *apparater*: samme apparat kan vise samme serie på fire
måter. Felttesten traff det uten å lete etter det — tre bilder (14:27:55,
14:28:30, 14:37:19) er zoomvisninger, og alle tre ble avvist av analysen. Det
er riktig oppførsel i dag, men det er ikke verifisert at *alle* zoomnivåer
avvises, og en bruker som har zoomet får ingen forklaring på hvorfor scannen
ikke virker. Zoomvisningene i materialet viser dessuten mørk skive på lys
bakgrunn — motsatt polaritet av standardvisningen.

Åpent: om andre oppsett skal **oppdages og avvises** (med en forklarende
melding til brukeren) eller **læres**. Ett bilde avgjør ikke det. Det som
mangler før det kan avgjøres er materiale: flere bilder fra 15 m, minst ett per
zoomnivå, en kartlegging av de tre systemene, og en avklaring av hvilke
baneoppsett appen faktisk skal dekke.

Merk at dette ikke er samme sak som ÅP-U14 (over-deteksjon på skiva kjernen
*kan* lese) og heller ikke ÅP-K1 (tersklene i auto-capture). Gatingen slapp
15 m-bildet gjennom med gode måltall, og det var riktig — motivet *er* en
opplyst skjerm med konsentriske ringer. Feilen oppstår i analysen etterpå.

### ÅP-K6 — Avstandskravet i auto-capture må følges med på i utrullingen · label `kjerne`

*Opprettet 2026-12-31 på eiers instruks. Selve tersklene hører i ÅP-K1; dette
punktet er oppfølgingen i drift, som er en annen oppgave med en annen
datakilde.*

`min_screen_width_frac` (0,55) og `min_bull_width_frac` (0,07) avgjør hvor
langt unna skiva kan stå. Begge ble rekalibrert 2026-11-11 mot `Testsett/` og
**løsnet** — 0,90 → 0,55 og 0,10 → 0,07 — fordi de avviste bilder som
analyserer feilfritt.

**Felttesten 2026-12-29 viser at de to nå er løse nok til at avstanden ikke
lenger er den bindende begrensningen, og at riktigheten faller før porten gjør
det.** Eier testet skiva bevisst langt unna. Utfallet på de fire mest fjerne
bildene var alle fire mulige: riktig sum (14:01:07 → 25), feil sum
(13:59:54 → 50 mot fasit 25), avvist med kode 2 (14:01:27) og avvist med kode 3
(14:02:11). Portene skilte ikke mellom dem — i replay er verken `skjerm` eller
`bull` den bindende porten i det øyeblikket kjernen knipser, uansett hvilken
verdi de settes til i det prøvde spennet (0,40–0,55 og 0,05–0,10).

Det betyr at avstandsgrensen i dag ligger i **analysen**, ikke i gatingen, og
at den er uskrevet. En bruker som står for langt unna får enten riktig svar,
feil svar eller en avvisning, uten at noe forteller hvilket.

**Dette kan ikke lukkes med én måleøkt, og skal ikke prøves.** Det som trengs
er oppfølging over tid i utrullingen:

* Donasjonene bærer `capture_trigger`, og probe-verdiene for `screen_width_frac`
  og `bull_width_frac` finnes per frame. Spørsmålet som skal kunne besvares er:
  **ved hvilken målt skjerm-/bullbredde begynner summene å bli feil?**
* Grensen skal leses av data, ikke settes på forhånd. Settes den for stramt nå,
  gjentas feilen fra 0,90-verdien som avviste 7 av 10 fasitbilder.
* Når grensen er kjent, er spørsmålet om den skal håndheves i gatingen (ikke
  knips) eller i analysen (knips, men si at det var for langt unna). De to gir
  svært ulik brukeropplevelse, og valget er ikke tatt.

**Forutsetning som må være på plass før målingen betyr noe:** se **ÅP-K8** —
23 av 34 feltbilder gir mer enn ett svar under ±1 LSB støy. De fjerne bildene
er i den ustabile klassen. En avstandsgrense kalibrert mot dem kalibreres mot
støy, ikke mot avstand.

### ÅP-K7 — Gjenskinn: detektoren virker, men verdien svinger rundt terskelen · label `kjerne`

*Opprettet 2026-12-31 på eiers instruks. Terskelverdien hører i ÅP-K1; dette
punktet er mekanismen, som ikke lar seg løse ved å flytte tallet.*

Gjenskinnsmålet (`glare_frac`, største sammenhengende mettede flekk / blob-
areal, terskel `max_glare_frac` = 0,05) ble innført uten feltmåling. **Det
virker: detektoren ser gjenskinnet.** Men felttesten 2026-12-29 viser at
*verdien svinger over og under terskelen fra ramme til ramme i samme scan*, og
at capturen derfor utløses på hvilken som helst ramme som tilfeldigvis dypper
under.

Målt per scan (andel rammer over 0,05, og hva den utløsende rammen målte):

| kl. | median | maks | > 0,05 | kryssinger | ved trigger | resultat |
|---|---|---|---|---|---|---|
| 14:02:43 | **0,0498** | 0,0568 | 50 % | 4 | 0,0469 | sum 33 mot fasit 25 |
| 14:02:20 | 0,0318 | 0,0919 | 15 % | **10** | 0,0493 | sum 29 mot fasit 25 |
| 13:38:34 | 0,0296 | 0,0615 | 17 % | 6 | 0,0245 | avvist |
| 13:57:46 | 0,0412 | 0,0546 | 23 % | 4 | 0,0479 | avvist |

«Kryssinger» er antall ganger målet går fram og tilbake over 0,05 i løpet av
scannen. 14:02:43 er det reneste tilfellet: medianen ligger **på** terskelen,
scannen tilbringer halve tiden på hver side, og bildet som ble tatt var et av
dem under.

**Det interessante er at holdevinduet ikke fanger dette, selv om det burde.**
`glare_ok` inngår i `quality`, og `should_capture` krever at hele
`stability_frames`-vinduet er godkjent — altså 6 sammenhengende rammer under
terskelen. Ved ~30 fps er det **0,2 sekund**. Et mål som krysser terskelen ti
ganger i løpet av en scan har rikelig med 0,2-sekunders vinduer under den.
Vinduet ble kortet fra 24 til 6 rammer av UX-hensyn (capture-first, se
`config.h`), og den avveiningen ble gjort før noen visste at dette målet
oscillerer.

Åpent, og eid av kjernen:

1. **Er svingningen i lyset eller i målet?** Taklampas refleks flytter seg når
   telefonen beveger seg minimalt, men `measure_glare_frac` er også i seg selv
   ustabil nær en terskel: den teller største sammenhengende mettede komponent
   etter morfologisk åpning, og en flekk som så vidt deler seg i to halverer
   verdien. De to krever ulike tiltak.
2. **Hysterese eller lengre vindu for akkurat dette kriteriet?** Å kreve at
   `maks` over de siste N rammene er under terskelen, i stedet for hver enkelt
   ramme, ville gjort gaten ufølsom for dypp. N kan være større enn
   `stability_frames` uten å koste UX, siden det ikke er et holdekrav.
3. **Terskelverdien.** ÅP-K1 foreslår 0,05 → 0,02 på grunnlag av denne økten.
   Det hjelper på *disse* bildene, men fjerner ikke mekanismen: et mål som
   oscillerer rundt 0,02 vil gjøre nøyaktig det samme. **Eier har satt
   endringen på vent (2026-12-31)** til robusthetseksperimentet er ferdig —
   se ÅP-K1. Rekkefølgen er riktig vei: dette punktet sier at tallet ikke er
   knotten, så å flytte det først ville vært å låse feil skrue.

**Sammenhengen med over-deteksjonen er direkte:** fem av de sju
over-deteksjonsbildene i ÅP-U14 har målbart gjenskinn, og kjernen leser
lysstripa som skuddmerker. Gaten er derfor ikke en komfortfunksjon — den er
det eneste som står mellom taklampa og en oppdiktet poengsum.

### ÅP-K8 — Svaret er ikke reproduserbart på marginale bilder · label `kjerne`

*Opprettet 2026-12-31 på eiers instruks. Sto først som et avsnitt i ÅP-K1;
flyttet hit fordi det ikke er en terskelsak — det er en forutsetning for alle
terskelsaker, og ville blitt lest som en fotnote der.*

**Eiers beslutning 2027-01-02 — dette er en metodefeil, ikke en terskel.**

> «En liten endring i bildet skal gi en liten endring i svaret. Avhengighet av
> enkeltpiksler er en feil i metoden, ikke noe som skal kalibreres bort.»

Det avgjør spørsmålet punktet har stått åpent med siden det ble skrevet: om
ustabiliteten er en terskel som står feil, eller om den er noe annet. Den er
noe annet. Veien ut er derfor **ikke** å finne en bedre terskelverdi — det er å
fjerne avhengigheten. Dette er rammen alt senere arbeid på punktet skal leses
i; uten den vil neste leser forsøke å kalibrere.

**Funnet.** 23 av de 34 feltbildene fra 2026-12-29 gir **mer enn ett svar** når
bildet forstyrres med ±1 LSB tilfeldig støy. ±1 LSB er mindre enn forskjellen
mellom to JPEG-dekodere.

```
140042   uforstyrret: OK 4/33   med støy: OK 3/25 x3, OK 4/33 x1   (fasit 25)
140311   uforstyrret: REJECTED_NO_RINGS
                      med støy: OK 10/77, OK 10/70, NO_RINGS, INVALID_TARGET
134339   uforstyrret: OK 3/21   med støy: OK 3/21 x4     <- stabil
```

Uavhengig bekreftelse fra en annen vinkel: **telefonen og desktop-CLI-en er
uenige om 18 av 34 bilder med samme kjerneversjon 1.1.0**, og 12 av
uenighetene betyr noe for brukeren (godkjent mot avvist, eller ulik sum). De
to pikselveiene skiller seg bare ved JPEG-dekoder og fargekonvertering.

**En tredje observasjon, fra telefonen i sanntid (2027-01-02).** Under eiers
telefontest av v0.38 flakket `ring_evidence` av og på på gate-skjermen — en
verdi som svinger rundt terskelen fra ramme til ramme mens telefonen peker på
samme motiv. Det er **samme mønster** som dette punktet måler i stillbilder: et
svar som skifter uten at inngangen endrer seg meningsfullt. Formen er den
samme som ÅP-K7 beskriver for `glare_frac`.

**Det er et mønster, ikke en påvist felles årsak.** De to kan ha ulik mekanisme:
sanntidsflimringen kan komme av at motivet faktisk endrer seg mellom rammene
(håndholdt kamera, autoeksponering, refleks som flytter seg), mens
±1 LSB-testen holder inngangen fast og likevel får ulike svar. Et arbeid som
skal lukke dette punktet må **ikke** anta at de er samme sak — viser det seg at
de er det, er det et funn og ikke en forutsetning.

Verdien hører i auto-capture-porten (ÅP-K1), ikke i analysekjeden dette punktet
ellers handler om, og terskelen er ikke rørt. Observasjonen er likevel verdt å
ha her: den er den første av ustabiliteten som ikke krever et eksperiment for
å se — den er synlig på skjermen mens brukeren står der.

**Mønsteret er rent.** De 11 stabile bildene er i all hovedsak de samme som
telefon og desktop er enige om, og de samme som ga riktig sum. De ustabile er
de marginale: langt unna, gjenskinn, skråstilt. På juli-settet: 2 av 9
ustabile, og de to er nøyaktig de to der app og CLI er uenige.

**Hvorfor dette er et eget punkt og ikke en detalj:**

1. **Det setter et tak på terskelkalibrering.** En terskel flytter grensen
   mellom «slipper gjennom» og «stoppes»; den fjerner ikke at bildet rett
   innenfor grensen kan gi to ulike svar. ÅP-K1 kan derfor ikke lukkes
   grundigere enn dette punktet tillater.
2. **Det ugyldiggjør målinger som ser gyldige ut.** Re-evalueringen av
   belysningsflaggene (`core/ARCHITECTURE.md`, 2026-12-31) ga `stretch` 49/84
   mot baseline 43/84 — en tilsynelatende klar gevinst, som forsvant da den
   ble sett på de stabile bildene alene (30/36 mot 29/36). Verre: `stretch`
   ga 4/4, **0/4** og 4/4 på tre foto av samme uendrede serie.
3. **Oraklene kan ikke se det.** Alle ti C-bildene ligger i den stabile
   klassen, så `verify_cset_cpp.py` er 10/10 uansett. Det er ikke en feil ved
   oraklet — det er at oraklet aldri har inneholdt et marginalt bilde.
4. **Konfidensmålet fanger det ikke** (ÅP-K3). 140042 hadde konfidens 0,804 og
   lå ett LSB fra et annet svar.

**Åpent, og eid av kjernen:**

* **Hvor i kjeden ligger knivseggen?** Ikke undersøkt. Kandidatene er ytre
  sirkel, ringkalibreringen og treffdeteksjonen, og metoden som virker står i
  `core/ARCHITECTURE.md` («dump C++-cropen, kjør Python-stadiene på den,
  binærsøk i stadiekjeden»). Uten dette vet vi at det svinger, ikke hva som
  svinger.
* **Skal ustabiliteten måles og rapporteres, eller dempes?** De to er ulike
  prosjekter. Et stabilitetsmål (kjør N ganger med støy, rapporter antall
  distinkte svar) er ~30 linjer rundt CLI-en og ville gjort «hvor nær kanten
  ligger dette bildet» til et tall som i dag ikke finnes noe sted. Å *dempe*
  den er et numerikkprosjekt uten kjent omfang.
* **Bør et ustabilt svar nå brukeren i det hele tatt?** Hvis kjernen kunne
  vite at et bilde er marginalt, er det et bedre signal enn konfidens. Det
  krever at målet over finnes først.

**Eiers svar på de to første kulepunktene, 2027-01-02 — og en sperre.**
*Hvor i kjeden* er bestilt som måleoppgave (**issue #32**), med klarering for
stderr-instrumentering i hele kjeden fra skjermutklippet og ned — ytre sirkel
og stemmetrekningen inkludert, fordi de fire stadiene som først ble mistenkt
alle ligger nedstrøms for dem. *Måles eller dempes* er besvart med måles først:

> **Mål og rapporter. Analysen skal ikke endres før eier har sett rapporten.**

Det er en sperre, ikke en rekkefølgeanbefaling. Det tredje kulepunktet — om et
ustabilt svar bør nå brukeren — står fortsatt åpent, og avhenger fortsatt av at
målet finnes først.

**Kandidater eier har nevnt for når mekanismen er bekreftet. Eiers forslag,
ikke besluttet arbeid, og ingen av dem påbegynnes før rapporten er lest:**

1. Fjern trekning som avhenger av indekser i en punktliste med varierende
   lengde.
2. Trekk flere punkter.
3. Robust sirkeltilpasning over alle kantpunkter, med avvisning av punkter som
   ligger feil.

Nr. 1 peker rett på `intersection_vote` (`core/src/outer_circle.cpp:99-110`),
som trekker 1 000 000 par som *indekser* i et punktsett hvis lengde varierer
med støyen — mistenkt, men ikke målt. Nr. 3 er i slekt med det bevisste
avviket som alt står i `core/ARCHITECTURE.md`: alle kantpunkter i stedet for
Pythons subsampling. Det avviket fjernet lotteriet for senterestimatet **ved
fast input**; at det også fjernet følsomheten for **perturbert** input er ikke
vist, og nr. 3 er nøyaktig den forskjellen.

**Forslag S2 er besvart (issue #33).** Marginale bilder skal inn som et *eget*
sett på 5–10 originalfoto fra 2026-12-29, målt som **andel riktige over mange
kjøringer med støy** og ikke som bestått/strøket. C1–C10 beholdes som
regresjonsvern for grunnfunksjonen. Begrunnelsen er at et orakel med 10/10 som
krav ikke *kan* beskrive et marginalt bilde: 7 av 10 riktige er verken bestått
eller strøket, og et binært krav tvinger det til å bli det ene.

**Det materialet trenger for å kunne lukkes:** flere bilder i den *stabile*
klassen. 9 stabile feltbilder gir en oppløsning på ~1/36 per konfigurasjon, og
forskjellene robusthetsarbeidet leter etter er mindre enn det. Dette punktet
er derfor flaskehalsen for ÅP-K1, ÅP-K6 og alt videre robusthetsarbeid på
feltmateriale — ikke bare et eget problem.

**Materialbestillingen står fortsatt ubesvart hos eier (per 2027-01-02):** to
økter à ~50 bilder — den ene med «nær, rett på, ingen refleks» for å bygge den
stabile klassen, den andre fri for å holde den marginale representert — begge
med minst tre foto per uendret serie og avlest panelfasit per bilde. Issue #33
erstatter den ikke: det gir et *mål* på den marginale klassen, mens
bestillingen gir *oppløsning* i den stabile.

**Målingen er gjort 2027-01-02 (#32). Omslaget sitter i ringkalibreringen.**
34 feltbilder, 6 kjøringer hver. 10 stabile, 24 ustabile. Av de 24 skiller 14
lag ved at `calibrate_and_refine` returnerer ingenting i noen kjøringer og en
kalibrering i andre, 1 ved at `validate_calibration` slår om, og 8 når slutten
i alle kjøringer med omslaget nedstrøms. Overlappsøket og porten for antall
treff — de to opprinnelig mistenkte — står for 2 bilder til sammen. Utfallene
fordeler seg på 16 «godkjent mot avvist» og 8 «ulikt treffantall»; ingen bilder
har *bare* sum-avvik, men fire har det inne i antallsklassen (133843 gir ved 12
treff summene 59, 65 og 69 — hele poeng, ikke desimalstøy). Rapport og forslag:
`til_utvikler_v09.md`. Rådata: `_lsb_stages_raw.json`.

*Forbehold som hører til tallet:* målingen sammenligner status, antall og
**heltallssum**. To kjøringer like der, men ulike i desimalene, telles som samme
svar. De 10 stabile er derfor stabile på heltallssummen — desimalklassen er
ikke utelukket, bare ikke målt.

*Hypotesen om ytre sirkel er prøvd og holdt ikke.* Radius spenner 25–1158 px
mellom kjøringer av samme bilde, men skiller godkjent fra avvist fullstendig i
bare 4 av 15 bilder — og **stabile bilder har også voldsom radiusustabilitet**:
134508 spenner 122 % av radien sin og gir samme svar alle seks gangene. En
variabel som svinger voldsomt på et stabilt bilde kan ikke være det som gjør
ustabile bilder ustabile. Kalibreringen absorberer den normalt.

**Et eget funn fra samme måling: én støyvariant henger i over fire minutter.**
På 124949 bruker én av seks varianter >240 s (første måling: >600 s) der de fem
andre bruker 1,2–1,7 s. Verifisert at det ikke er instrumenteringen — identisk
tid med og uten debug-flagg. Lokalisert til ringkalibreringen, og årsaken er
kjedet over den:

1. `select_accepted_peaks` aksepterer **null** ringbånd — skiva ble ikke funnet.
2. Fallbacken i `outer_circle.cpp:314` behandler det fraværet som «bruk
   histogrammets sterkeste bin». Her er argmax bin 0, som gir
   `r_peak = 0,5 · r_bin_px = 0,5`, altså en degenerert sirkel.
3. `find_outer_circle` returnerer **suksess** med r = 1,70 px i helbilderammen
   (0,5 delt på skala 0,29412) i stedet for `nullopt`.
4. `calibrate_and_refine` får den degenererte radien og terminerer ikke i
   brukbar tid.

Dette er §7.3-regelen om at en fallback-kjede som behandler en feil som et
fravær skjuler feilen — her gjør den en deteksjonsfeil om til en henging.
**Auto-capture har et 8-sekundersvindu**, så dette rammer appen hardere enn et
feil svar: et feil svar kan brukeren se og forkaste, en app som henger kan hun
ikke gjøre noe med. **Avgjørelsen som må tas av eier:** skal `find_outer_circle`
feile når ingen bånd aksepteres? Det endrer oppførsel på andre bilder enn dette,
og kan ikke besluttes i koden alene. Kan fortjene et eget punkt-ID — ikke
opprettet her for å unngå ID-kollisjon med en parallell instans.

**Hvor ofte fallbacken redder noe: målt 2027-01-02, og svaret er null.**
`aksepterte=%zu` logges på `outer_circle.cpp:297`, altså *før* sjekken på 314,
så `n_band == 0` i `_lsb_stages_raw.json` identifiserer nøyaktig de kjøringene
som gikk inn i grenen. Ingen ny kjøring trengtes.

| Materiale | Kjøringer | Inn i fallbacken | Reddet noe |
|---|---|---|---|
| 34 feltbilder × 6 støyvarianter | 204 | **2** | **0** |
| C1–C10 (oraklet) | 10 | 0 (9–13 bånd hver) | — |
| T1–T8 | 8 | 0 (8–21 bånd hver) | — |

Begge de to treffene kommer fra **samme bilde**, 124949. Det ene ga en
plausibel radius (`r_final = 98,5`) og svarte likevel `REJECTED_NO_RINGS`; det
andre ga den degenererte radien og hang i over fire minutter. Ingen av dem
produserte et svar som stemmer med fasit.

To ting følger av tabellen. **Oraklet gir null regresjonsvern for grenen** —
10/10 på `verify_cset_cpp.py` sier ingenting om den, fordi C-settet aldri går
inn i den. Og på alt materiale som finnes i repoet i dag har fallbacken
**reddet ingenting**, mens den har kostet én henging. Det er ikke bevis for at
den aldri redder noe — 204 kjøringer på 34 bilder er et avgrenset utvalg, og
grenen ble sannsynligvis skrevet mot et bilde som ikke finnes i noen av
settene. Men bevisbyrden ligger nå hos den som vil beholde den.

*Båndet fallbacken konstruerer er dessuten `[r_peak − 5, r_peak + 5]`, altså
`[−4,5, 5,5]` når `r_peak = 0,5`: en negativ nedre radiusgrense, som ikke kan
beskrive noe fysisk. Degenerasjonen er lettere å kjenne igjen på det enn på
radien alene.*

**Eiers beslutning 2027-01-02: la den feile.** `find_outer_circle` returnerer
nå «fant ingenting» når ingen bånd aksepteres. Bildet avvises ærlig i stedet for
å henge. Forbeholdet over står som kodekommentar på stedet, ikke bare her.

**Verifisert mot feltmaterialet, ikke mot oraklet** — og det skillet er
poenget: C-settet går aldri inn i grenen, så 10/10 sier ingenting om endringen.
Hele serien på 34 bilder × 6 støyvarianter ble kjørt om og sammenlignet kjøring
for kjøring mot målingen før endringen:

* **Étt bilde av 34 endret svar: 124949**, og bare den ene kjøringen som før
  gikk i tidsgrense. Den svarer nå `REJECTED_NO_RINGS`. Bildet gikk fra 3 til 2
  ulike svar — altså marginalt *mer* reproduserbart.
* **De 33 andre bildene: identiske svar, kjøring for kjøring.**
* Fordelingen stabil/ustabil er uendret: 10 stabile, 24 ustabile.
* **Kjøretid: 204 kjøringer, median 1,6 s, tregeste 4,9 s.** Ingen kjøring over
  5 sekunder. Før endringen var den tregeste >240 s (>600 s i første måling).

Hengingen er altså borte, og ingenting annet flyttet seg. Merk at dette
*ikke* gjør tidsvakten (#34) unødvendig: fjerningen tar den **kjente** årsaken
til denne ene hengingen, tidsvakten er vernet mot de ukjente. Eier har bestilt
begge, og «hengingen er borte» er nøyaktig resonnementet som ville latt den
neste stå uoppdaget.

**Datapunkt 2027-01-02: to av tre tomme skiver finner ingen ringer.** Fasiten
har tre bilder med 0 treff / SUM 0 (`hits_truth_felt.txt`, 133843/133904/133938).
To av dem — 133904 og 133938 — svarer `REJECTED_NO_RINGS`, altså samme stadium
som de 14 omslagene over. **Det er ikke vist at det er samme underliggende
sak**, og står her som et datapunkt til et stadium som alt er identifisert, ikke
som en egen diagnose. Det tredje bildet er verre og har eget punkt: ÅP-K9.

### ÅP-K9 — Treff uten opphav på tom skive · label `kjerne`

*Opprettet 2027-01-02. ID tildelt av koordinator. Oppdaget mens kjernens
halvdel av #27 ble verifisert — ikke av #27-arbeidet, men av fasitsjekken etter
det.*

**Kjernen finner treff som ikke finnes, og melder dem som et gyldig svar.**

| Bilde | Fasit (eier, panelavlest) | Kjernen gir |
|---|---|---|
| `bestefar_20261229_133843` | 0 treff, SUM 0, tom skuddtabell | **`BF_OK`, 12 treff, sum 59, konfidens 0,672** |

Det er ikke en avvisning brukeren kan se bort fra: hun får **59 poeng på en tom
skive**, uten noe signal om at noe er galt. Et feil svar som ser vellykket ut for
begge parter er den klassen rot-`CLAUDE.md` §7.3 ber oss mistenke mest.

**To observasjoner, samme klasse.** Dette er ikke første gang:

* 2026-12-29 kl. **13:39:04** ble en tom skive rapportert som «6 treff, 52
  poeng» av app 0.37 — sitert som verste tilfelle under ÅP-K1. Det er **samme
  bilde** som fasitraden `133904` (filnavnet er `133904_6treff_sum52`).
* 2027-01-02 gir `133843` 12 treff og sum 59 mot fasit 0/0, målt mot oraklet og
  reproduserbart.

Den første ble observert i felt og kunne ikke kjøres om; den andre kan kjøres når
som helst. **Forskjellen er at klassen nå er målbar**, ikke at den er ny.

**Avgrensning mot ÅP-U14, som den ikke skal slås sammen med:** ÅP-U14 er
dubletter av *ekte* treff som ikke dedupliseres. Her er det treff uten opphav —
det finnes ingen markør å duplisere. Samme symptom (for mange treff), ulik
årsak, og en dedupliseringsfiks ville ikke rørt dette.

**Konfidensmålet fanget det ikke.** 0,672 på tolv oppdiktede treff sier at
interim-heuristikken i ÅP-K3 ikke skiller dette fra et ekte resultat. Det er en
observasjon om heuristikken, ikke et forslag om å justere den — en terskel lagt
oppå et mål som ikke måler dette, ville bare flyttet problemet.

**Forholdet til #27:** ingen. Porten `gate_require_hits` var aldri den bindende
begrensningen her — bildet når *gjennom* analysen og gir et svar. At #27 ble
gjennomført endrer ingenting for dette bildet, og dette punktet løses ikke av
noen portinnstilling.

**Ikke besluttet, og kan ikke besluttes i kode:** hva som er riktig oppførsel når
analysen finner markører på en skive der det ikke er noen. Å avvise er ikke
åpenbart bedre enn å svare 0 — begge er gjetninger så lenge deteksjonen tror den
ser tolv treff. Det som mangler først er en diagnose av *hva* de tolv er.

### ÅP-U14 — Over-deteksjon dedupliseres ikke i kjernen · label `kjerne` + `ui`
> «Doble merker ved multieksponering, mistenkt kamerabevegelse.»
> — `backend_spec.md` §8

Klienten håndhever fra v0.27 at en serie er 0–10 skudd, og bruker OCR-poengene
til å luke ut overtallige treff (`android/CHANGELOG.md` v0.27). Det er en
kontroll, ikke en løsning: klienten kan bare *forkaste* et treff den vet er
feil, og uten OCR-fasit må hele serien forkastes.

Den riktige fiksen ligger i kjernen, som er den eneste som ser hullene og kan
slå sammen to merker som er samme skudd. Den krever testbilder av faktisk
over-deteksjon, og de finnes ikke i `Testsett/` i dag.

**Den groveste klassen er stengt i kjernen 2026-11-11 (kjerne 1.1.0):** et
stemmekart uten ekte markører gir ikke sterke enkelttopper men et *kandidat-
antall* som eksploderer (målt: gyldige bilder 3–10 kandidater, motion-blurret
`T9.jpg` 200 — og 140 «treff» med sum 900 rapportert som OK). Analysen avviser
nå > `hit_max_candidates` (40) kandidater eller > `hit_max_hits` (24) treff som
`REJECTED_INVALID_TARGET`. Det er fantomklassen; 9 ikke-skive-testbilder
(beskåret bakgrunn + syntetisk vitrineskap/sofa-tekstur) gir alle 0 fantomtreff.
Selve sofafotoet med 17 treff finnes ikke i `Testsett/` og kan ikke etterprøves —
17 ligger under 24-taket, så om akkurat det bildet nå stoppes, avgjøres av
kandidattaket, og det er ikke målt. **Dedupliseringen av to merker for samme
skudd er fortsatt åpen** — den krever materialet under.

**Materialet er nå på vei inn:** donasjonene med tagg `rejected` +
`status_code = 0`, og `ocr_mismatch` der `len(detected) > len(ocr)`, er begge
over-deteksjon med bilde (`android/KONTRAKT.md` §2). Åpent: hvor mange bilder
som trengs før terskelen kan kalibreres, og om dedupliseringen skal skje i
`hits`-modulen eller som et etterfilter.

**Materialet finnes nå faktisk — med eier-verifisert fasit per skudd
(2026-12-31).** Feltrunden 2026-12-29 ga **sju** bilder med over-deteksjon, alle
med skjermens egen poengliste lest av og verifisert. Bildene ligger i
`Felttest\` og er **ikke i repoet** (`.gitignore`, `dbbc7e1`); full tabell i
`Felttest\2026-12-29\RAPPORT.md` §2.

Tre ting materialet avklarer som `Testsett/` ikke kunne:

1. **Over-deteksjonen i felt kommer i hovedsak fra gjenskinn, ikke fra doble
   merker.** Fem av de sju har målbart gjenskinn (andel rammer over
   `max_glare_frac`: 94 %, 50 %, 28 %, 23 %, 15 %) — en lysstripe fra taklampa
   over skiva, som kjernen leser som treff. Verst: tre ekte skudd
   (8,4 / 9,1 / 8,7, sum 25) ble til ti treff og 77 poeng, der de tre ekte var
   scoret **helt riktig** og de sju andre lå langs stripa. Den klassen er et
   *lys*-problem, og gjenskinnsporten (ÅP-K1, forslaget om 0,05 → 0,02 — på
   vent til robusthetseksperimentet er ferdig) tar to av dem før analysen i
   det hele tatt kjører.
2. **To av de sju har ikke gjenskinn i det hele tatt (0 % av rammene), og de er
   de interessante for dedupliseringen.** Det ene er den rene saken: to skudd
   tett sammen (8,4 / 9,1, sum 17) lest som tre treff og 26 poeng, på en gatet
   capture uten gjenskinn. Det andre er en skive langt unna (3 skudd → 6
   treff), der årsaken er oppløsning og ikke overlapp.
3. **Under-deteksjon ved skjult markør er *ikke* en feil, og må ikke telles som
   det.** 9-skuddsskiva (8,4 / 9,1 / 8,7 / 9,2 / 8,2 / 7,6 / 8,5 / 8,9 / 8,8,
   heltallssum 73, desimalsum 77,4) har én markør skjult bak en annen.
   Detekterbart mål er derfor **8 treff**, nøyaktig som T4 i novemberrunden, og
   kjernen traff 8/65 = 73 − 8, altså riktig. Juli-settet har det motsatte
   tilfellet på samme type motiv: en tett 5-skuddsgruppe (sum 49) ble lest som
   6 treff av juli-kjernen og som 4 av 1.1.0 — begge feil, og 1.1.0s svar er
   *stabilt* feil, altså en ekte deteksjonssvakhet og ikke numerisk støy.

**Advarsel før dette brukes til kalibrering:** 23 av de 34 desemberbildene gir
mer enn ett svar under ±1 LSB pikselstøy (**ÅP-K8**). Et
treffantall målt på et marginalt bilde er ikke en reproduserbar observasjon, og
et dedupliseringsmål kalibrert mot slike bilder kalibreres mot støy. De fem
gjenskinnsbildene i punkt 1 er alle i den ustabile klassen og duger ikke til
dette. Bildene som duger er de to i punkt 3 (9-skuddsskiva og juli-gruppa,
begge stabile) og den rene saken i punkt 2 — med ett forbehold: det andre
bildet i punkt 2 er stabilt under støy, men telefonen og desktop-CLI-en gir
likevel ulikt svar på det, så stabilitet under støy er et nødvendig og ikke et
tilstrekkelig krav.

**Én type falsk positiv er observert i felt, og den skjer før kjernen ser noe
som helst:** auto-capture utløste på et vitrineskap 2026-08-21. Den hører til
tersklene i ÅP-K1, der observasjonen står — nevnt her fordi materialet fra en
slik utløsning havner i den samme donasjonsstrømmen, og «kjernen fant merker
som ikke er skudd» ser likt ut i basen enten motivet var en skive eller ikke.

**Fra v0.29 kommer det en ny sort donasjon inn i samme strøm, og den må kunne
skilles ut.** Tidsgrensen på auto-capture (ÅP-K1) gjør at bilder gatingen aldri
ville sluppet gjennom, nå analyseres og kan bli donasjoner. Det er med hensikt —
de er det eneste materialet som finnes om falske negative — men de er *ikke*
representative for hva kjernen ser i drift, og et treningssett som blander dem
inn ukjent er verre enn ett uten dem. Klienten skriver `capture_trigger` i
sidecaren, men **feltet krysser ikke ledningen ennå** (issue #11). Inntil det
gjør det, kan donasjoner fra tidsgrensen ikke filtreres bort server-side.

**Bildene er treningsdata, og fra v0.28 er de førstegenerasjons.** Til og med
v0.27 ble køfila skrevet med `bmp.compress(JPEG, 92)`, altså en omkoding av de
pikslene kjernen fikk — en detektor finstilt på dem ville vært finstilt mot
artefakter den aldri møter i drift. Nå køes kameraets originalbytes. **Det
skiller de sju bildene som allerede ligger i R2 fra alle senere**, og
forskjellen må være kjent når settet brukes. Se ÅP-U16 for prisen (filstørrelse)
og ÅP-U15 for personopplysninger i stevnebilder.

### ÅP-U15 — Skivebilder fra stevne kan inneholde navn og medlemsnummer · label `ui` + `backend`

Donasjonene til `/v1/failed-analyses` er fotografier av apparatskjermen. På
øvingsskiver viser skjermen poeng og lite annet, og **det tilfellet er avklart:
de sju bildene som ligger i R2 i dag inneholder ingen personopplysninger.**

I stevnesammenheng er det ikke gitt. Skiven kan logges inn på med personlig
konto via QR, og squadding-lister inkluderer medlems-ID — altså kan skytterens
**navn og medlemsnummer** stå på skjermen og havne i et bilde brukeren donerer
for å hjelpe med å kalibrere en detektor. Samtykketeksten («Vi vil gjerne bruke
dette bildet til å forbedre appen») dekker bildet, ikke det som måtte stå på
det.

Åpent, og skal ikke løses i kode før det er avklart: om stevnebruk i det hele
tatt er et scenario appen skal støtte for donasjoner, og i så fall om svaret er
å beskjære skjermområdet, gjøre samtykket kontekstavhengig, eller å la være å
tilby donasjon når appen ikke kan vite hva som står på skjermen. Merk at dette
er en annen avveining enn resten av personvernvalgene i appen: her er
opplysningen ikke noe brukeren *oppgir*, men noe som følger med et bilde de tror
de gir bort noe annet med.

### ÅP-U16 — Originalbytene er 6–7 MB mot en grense på 8 MB · label `ui`

Fra v0.28 køes kameraets originalfil i stedet for en omkoding (ÅP-U14 krever at
treningsdataene er det kjernen faktisk så). Prisen er marginen:
`MAX_UPLOAD_BYTES` er 8 MiB, og originalene er 6–7 MB på telefonen dette er
prøvd på.

Klienten sjekker grensa før den køer, så en for stor fil gir ingen 413 — den
gir en `Log.w` og ingen donasjon. Det er riktig oppførsel (en 413 er ikke
`retryable` og ville uansett kastet elementet), men det betyr at en telefon med
større sensor kan slutte å bidra helt stille.

**Regnes ikke som løst før det er målt på flere telefoner.** Det som må vites:
hvor stor originalfila faktisk er på et utvalg kameraer, og om 8 MiB da er nok.
Blir svaret nei, er valget mellom å heve serverens grense (backend eier tallet)
og å gå tilbake til omkoding for de telefonene det gjelder — og det siste
gjeninnfører nettopp problemet ÅP-U14 trenger at vi unngår.

### ÅP-U11 — Speccen sier pinnet submodule, repoet er monorepo · label `ui` + `kjerne`
> «UI-prosjektet skal **ikke forke** OpenCV/C++-kjernen. Konsumer den som
> **pinnet avhengighet** — eget repo, tagget versjon, hentet via submodule eller
> pakket artefakt.»
> — UI-spec §11, linje 142

Faktisk struktur er ett monorepo der `android/` bygger `core/` direkte via
CMake/NDK (`docs/ARCHITECTURE.md`, «Repo-layout»). Intensjonen bak kravet —
ingen divergerende kopi, versjonert endring med bump — er ivaretatt av
`BESTEFAR_CORE_VERSION` i `core/include/bestefar/version.h`. Åpent: om speccen
skal rettes til å beskrive monorepoet, eller om oppdelingen fortsatt er målet.

---

## F. Utestående fra feltrunden på v0.28 (musingsUI «v022»)

**Denne seksjonen er av en annen art enn A–E.** Punktene over står her fordi de
*ikke kan besluttes i kode* — en terskel som må måles, et feltinnhold eieren må
definere. Punktene under **kan** besluttes i kode; de er ikke gjort. De ble
flyttet hit fra `musingsUI.txt` 2026-08-22 for at de skulle ha en ID og et sted
å bli lukket fra, i stedet for å ligge som løpende tekst i eierens fil.

Kilden er eierens gjennomkjøring av v0.28. Ingen UI-runde har rørt dem siden:
v0.29 og v0.30 gjaldt scan-vinduet og skivevisningen. Der noe er verifisert mot
koden, står det ved punktet — resten er rapportert, ikke ettergått.

### ÅP-U17 — Statuslinja er fortsatt lys i lys visning · label `ui`

Rapportert av eier på v0.28: «Statuslinjen øverst på telefonen er fremdeles lys
i lys visning. Der feilet forsøket på å gjøre den mørk.»

**Implementasjonen finnes.** `Ui.paintSystemBars` (runde 12) legger en svart
flate bak hver systemlinje og setter `isAppearanceLightStatusBars = false`, og
den kalles for *alle* aktiviteter via `ActivityLifecycleCallbacks` i
`BestefarApp.kt:28`. `values/themes.xml:21-25` setter i tillegg
`windowOptOutEdgeToEdgeEnforcement`, svart `statusBarColor` og
`windowLightStatusBar=false`.

Dette er altså **ikke en manglende funksjon, men en virkningsløs**, og det er
tredje forsøk på samme sak (runde 10, runde 12, og nå). Åpent: hvorfor flaten
ikke slår ut på eierens enhet. Merk `Ui.kt:135-137` — høyden settes fra
innsettene, og er innsettene 0 fordi opt-out-en *fortsatt* virker på den
enheten, blir flaten 0 px høy og hele mekanismen en no-op. Det er den første
hypotesen å måle.

Relatert: `TODO`-en om `windowOptOutEdgeToEdgeEnforcement` nederst i
`musingsUI.txt` — flagget er Googles midlertidige opt-out og forsvinner.

### ÅP-U18 — «Slett alle data»: ikon, plassering og knapperekkefølge · label `ui`

Tre ting i samme dialog, fra eier:

- STOP-ikonet skal være **større** og stå **over** overskriften, ikke ved siden.
- «Avbryt» og «Slett alle data» skal **bytte plass**. Begrunnelsen eieren gir er
  den som betyr noe: *det kritiske valget skal aldri være den naturlige
  knappen.*
- Varseltrekanten som brukes ved sletting **andre steder** i appen skal være
  **gul med sort kontur** (i dag rød, `Ui.warningDialog`).

Merk at `Ui.kt:164-169` allerede sier at trekanten kun skal brukes på
destruktive valg, «ellers slites ikonet ut og slutter å bety noe» — fargeskiftet
skal ikke undergrave den regelen.

### ÅP-U19 — Innloggingsflaten: fire punkter · label `ui`

- **Google-'G' bak «Fortsett med Google».** Verifisert mangler: knappen settes
  med ren tekst (`LoggInnActivity.kt:102,126`), og det finnes ingen
  `ic_google`-drawable i `res/`.
- **Tilbake-knapp nederst til høyre** — både på innloggingsskjermen og på den
  innloggede visningen. Samme krav er meldt for «Legg til lag»-dialogen.
- **Kontoen som vises må være permanent**, basert på e-post eller Google-konto,
  ikke visningsnavnet brukeren kan endre. Merk at `Store.neverBackedUp`
  (`Store.kt:666-671`) allerede holder `accountEmail`/`accountProvider` utenfor
  sikkerhetskopien nettopp fordi de hører til *denne* telefonens innlogging —
  feltet finnes altså, det er visningen som er feil.
- **Er QR-koden for å legge til venner aktiv?** Eierens spørsmål, ikke ettergått.

### ÅP-U20 — Gjenoppretting henter ikke tilbake tre profilfelter · label `ui`

Eier rapporterer at **fødselsår**, **jaktlag** og **«la venner finne meg»** ikke
kom tilbake etter gjenoppretting, mens «Mitt jaktmål» gjorde det.

**Delvis ettergått, og de tre har trolig ikke samme årsak:**

- `birthYear` (`Store.kt:143`) og `findable` (`Store.kt:255`) ligger i prefs, og
  `exportPrefs` er **generisk over hele prefs-fila** med bare fem unntak
  (`neverBackedUp`). De *skal* altså være med i bloben. Hvorfor de likevel ikke
  kom tilbake, er ikke funnet. Kandidater: kopien ble tatt før feltene var satt,
  eller det ble testet mot en eldre APK.
- **Jaktlag er noe annet.** Det finnes ikke i `Store`-prefsene i det hele tatt —
  lagmedlemskap er serverside. En gjenoppretting av en lokal blob kan derfor
  *ikke* gjenopprette laget, og det er ikke en feil i backupen, men et hull i
  flyten: etter innlogging må klienten hente medlemskapet fra serveren.

Skal lukkes med en faktisk observasjon, ikke med en kodelesing.

### ÅP-U21 — Dialoger uten OK-knapp, og manglende tilbake-knapper · label `ui`

«Ønsker du at …»-dialogen ved første dummy-scan har **ingen OK-knapp**. Eier
skriver: «Det tyder på at denne mangler et annet sted i flyten også» — så
oppgaven er å finne mønsteret, ikke bare det ene tilfellet.

Samme familie: «Legg til lag»-dialogen mangler tilbake-knapp nederst til høyre
(se også ÅP-U19).

### ÅP-U22 — Dialoger kan avbrytes ved trykk utenfor · label `ui`

To krav fra eier:

1. **«Lagre nøkkel»-dialogen skal ikke kunne avbrytes** ved trykk utenfor —
   brukeren må ta et aktivt valg.
2. **Lag en liste** over alle dialoger som i dag kan avbrytes slik.

**Verifisert at dette er reelt:** `setCancelable(false)` forekommer bare **7
ganger** i hele klienten (`Dialogs.kt` 3, `ResultActivity.kt` 4). Alle øvrige
dialoger er avbrytbare med et trykk utenfor.

Dette henger sammen med en observasjon som allerede har kostet noe: et trykk
utenfor deponeringsdialogen sendte `DELETE /v1/backup/key-escrow`
(produksjonslogg 2026-08-15 10:51:25, fikk 401), stikk i strid med at v0.26 sier
at en avbrutt dialog skal la bryteren stå urørt og ikke sende noe. **En avbrutt
dialog som utfører en handling er den farlige varianten**, og den skal
kartlegges først.

### ÅP-U23 — Startmeldingene kommer alle på én gang etter «slett alle data» · label `ui`

Eier: «Etter at alle data er slettet, popper alle startmeldingene våre opp på en
gang.» Hypotesen eieren selv foreslår — at alle har nådd triggerne sine, men
ikke er flagget som vist — er ikke ettergått.

I samme åndedrag: **det bør finnes et oppstartsvalg `<Start>` /
`<Fortell meg om appen>`**, som er en egen liten flate og ikke bare en fiks på
utløsningen.

### ÅP-U24 — Seriegrafens førsteakse skal være tid · label `ui`

Førsteaksen skal vise **datoer (dd.mm.åå) kun der det er registrert skudd**, men
plassert med **riktig innbyrdes avstand** i tid — ikke jevnt fordelt. To års
tidsrom er ~730 mulige punkter, og bare de med data får etikett.

Dekker data mindre enn to år, skal aksen **strekkes ut** så punktene blir
lesbare; skaleringsfaktoren er ikke bestemt og overlates til utvikler.

Beslektet, og fortsatt åpent fra en tidligere runde: trendvisningens andreakse
(rullende snitt over 20 skudd vs. dagsgjennomsnitt når det skytes mer enn 20 på
én dag), og hva som skal gjøres med siste økt — framskrive og justere, eller
vente. Se `musingsUI.txt`, avsnittet «Trendvisning», som står igjen der.

### ÅP-U25 — Visningsnavn: lagring ved tilbake, og moderasjonsforsinkelsen · label `ui`

- **Navnet forsvinner om tilbake-knappen trykkes.** Det skal lagres ved tilbake,
  eventuelt fortløpende per tegn.
- **Moderasjonen slår inn for sent.** Eier skrev «Fuck» uten at noe skjedde før
  hen gikk ut av profilsiden og inn igjen — da var navnet endret til «Mr».
  Neste forsøk ble avvist umiddelbart med varsel, som er riktig oppførsel.
  Åpent: om dette bare er forsinkelse, eller om koden må endres.

**«Mr» er trolig samme sak som ÅP-U26** — se der.

### ÅP-U26 — Innloggingsnavnet blir «Mr» · label `ui`

Ved innlogging uten gjenoppretting ble visningsnavnet bare «Mr». Eier spør om
det ikke burde vært Google-kontoens visningsnavn.

Verdt å merke seg at dette har vært oppe før fra motsatt kant: **issue #7**
(`backend`, lukket) het «Google-innlogging bruker e-postens lokaldel som
visningsnavn; name-kravet forkastes». «Mr» ser ut som lokaldelen av eierens
e-postadresse, så symptomet kan ha overlevd lukkingen — eller ha kommet tilbake
på klientsiden. Sjekk hva `/v1/auth`-svaret faktisk inneholder før det rettes i
klienten.

### ÅP-U27 — Småting med tekst og tid · label `ui`

- **«Mitt jaktmål»-dialogen etter første serie skal hete «Velg ditt jaktmål».**
  Verifisert ikke gjort: `strings.xml:358` `jaktmaal_title` er fortsatt «Mitt
  jaktmål». Merk at samme streng brukes som overskrift i profilen
  (`ProfilActivity.kt:259`), der «Mitt jaktmål» er riktig — så dette krever to
  strenger, ikke en endring av den ene.
- **Toasten ved innsending av avvist scan vises for kort** til å rekke å leses,
  og kommer sent. Tidsvinduet må økes.
- **Gjenopprettingskoden:** vis `######` i tekstfeltet, og oppgi tidsgrensen som
  «15 min».

### ÅP-U28 — Gjenopprettingstilbudet tar ikke hensyn til lokal tilstand · label `ui`

Det største punktet i runden, og eierens egen instruks i sin helhet.

Ved `is_new = false` og en kopi på serveren tilbys gjenoppretting umiddelbart
etter innlogging, **uten å se på om brukeren har data lokalt**. Situasjonen som
avdekket det: en bruker med lokale serier logger inn og får tilbud om å erstatte
dem med en eldre kopi. Det riktige der er å tilby en **ny kopi**, ikke en
gjenoppretting.

**Undersøk først:**

- Hva skjer faktisk ved avbryt? v0.25 la inn at en kopi ikke får erstatte data
  uten bekreftelse, med avbryt som standardvalg — **men den koden er aldri
  kjørt.** Verifiser at lokale data står urørt etter avbrutt gjenoppretting.
- Sammenlignes kopiens `client_ts` mot lokal tilstand i det hele tatt, eller er
  det bare 200/404 fra `/meta` som styrer?

**Implementer så en avgjørelse basert på begge sider:**

| Lokalt | Kopi | Tilbud |
|---|---|---|
| ingen data | finnes | gjenoppretting (dagens oppførsel, riktig) |
| data finnes | eldre | tilby **ny kopi**; gjenoppretting mulig, men ikke foreslått |
| data finnes | nyere | vis begge sider og la brukeren velge, **avbryt som standard** |

«Eldre/nyere» er ikke hele bildet — en nyere kopi kan inneholde *mindre* enn det
lokale hvis den ble tatt fra en annen telefon. **Tallene fra `Backup.les`
(N serier, M jaktposter) er det som faktisk sier hva som står på spill, og de
bør vises før noe overskrives.**

Dette er samme lærdom som allerede står i rot-`CLAUDE.md` §7.3 — «en destruktiv
operasjon skal lese ferdig før den skriver» — og punktet er ikke lukket før
beslutningen ligger *mellom* lesing og skriving.

**Teksten skal også være en annen når tilbudet utløses av innlogging:**
«Eksisterende konto funnet! Gjenopprett?» og «Kontoen ble lagret (fortsetter som
før)».

Se ÅP-U22 for deponeringsdialogen, som hører til samme flate.

### ÅP-U29 — Lagene finnes bare lokalt, så ingen lag-rute kan kalles · label `ui`

**Dette blokkerer hele lag- og venneflaten, og ble oppdaget da punkt 4
(«Overfør laget») skulle kobles 2026-08-22.**

Backend har 22 ruter under `/v1/teams/*` og `/v1/friends/*`. Klienten kaller
**ingen** av dem — verifisert ved å liste hvert `Api.*`-kall i klienten:
19 kall totalt, og det eneste i denne familien er `/v1/messages`.

Årsaken er ikke at kallene mangler, men at **identitetene mangler**:

- `Team.id` er en lokal UUID fra `Store.newId()`. Klienten har aldri kalt
  `POST /v1/teams`, så laget finnes ikke på serveren og ID-en betyr ingenting
  der.
- `Team` har `memberCount: Int` — et *tall*, ikke en medlemsliste. Det finnes
  ingen medlems-ID-er å sende som `{member_id}`.
- «Medlemmer» utledes lokalt av `store.friends().filter { t.id in it.teamIds }`,
  og `Friend.id` er også lokal.
- Ingen rolle lagres per medlem; `Team.hasLeader: Boolean` er alt.

**Konsekvensen for rekkefølgen:** ruter som tar `{team_id}` eller `{member_id}`
— overføring, fjern medlem, invitasjon, avstemning, inaktiv-leder — kan ikke
kobles før laget er opprettet på serveren og medlemslisten hentes derfra.
`POST /v1/teams` og `GET /v1/teams/{id}` er altså ikke ett punkt blant flere;
de er forutsetningen for resten.

Åpent: om lokale lag skal migreres opp ved første innlogging, eller om de skal
regnes som noe annet enn serverlag. Det er en eierbeslutning — en stille
opprettelse av alle lokale lag på serveren ved innlogging er ikke åpenbart
riktig, og en bruker som har laget «Test» tre ganger vil ikke ha tre lag.

### ÅP-U30 — Delingsmodellen: hvem ser hva · label `ui` + `backend`

**Eierbeslutning 2026-08-22. Besluttet, ikke bygget — hører til steg (4).**

- **Venner ser resultater.**
- **Lagmedlemmer ser navn og medlemskap, ikke resultater.**
- **Ingen bryter og ingen nivåer.** Vil du dele med noen i laget, blir dere
  venner. Det er hele mekanismen.
- **Lagleder ser ikke mer enn andre medlemmer.** §11 gir *administrative*
  fullmakter — invitere, endre navn, fjerne medlem, overføre lederskap — og
  ikke innsyn.

**Ett unntak, og det følger av inaktiv-leder-utfordringen:** laget kan se om
lederen er inaktiv, som **ja/nei**. Ikke når hen sist var pålogget, ikke noe
tall — bare den ene boolske opplysningen utfordringen trenger for å kunne
avvises («Lagleder er ikke inaktiv. Ta kontakt.»).

**Dette skal inn i personvernerklæringen.** `personvernerklaring.txt` er ikke
UI-eid, så den er ikke rørt herfra; punktet er at et lagmedlems
aktivitetsstatus blir synlig for laget, og at det er en ny opplysningstype å
beskrive.

Merk hva beslutningen rydder bort: den fjerner behovet for delingsnivåer per
lag, per venn eller per felt. Det er også grunnen til at den er verdt å skrive
ned — «ingen bryter» er et valg, og uten begrunnelsen ved siden av vil noen før
eller siden foreslå en bryter igjen.

### ÅP-U31 — Venner er serverbaserte og unike per `public_id` · label `ui` + `backend`

**Eierbeslutning 2026-08-22. Hører til steg (4).**

- Vennskap ligger på **serveren**, ikke lokalt, og er **unikt per `public_id`**.
- **Vennskap og lagmedlemskap er uavhengige relasjoner.** Man kan være det ene
  uten det andre, i begge retninger.
- **E-postadresser deles ALDRI automatisk** — verken med lag eller med venner.

Konsekvens for dagens kode, som må ryddes i steg (4): `Friend` er i dag en rent
lokal post med lokal `id`, og `VennerActivity` grupperer venner etter
`Friend.teamIds`. Begge deler forutsetter at vennskap og medlemskap er samme
sak, som beslutningen sier at de ikke er. `DevTools` fabrikkerer også venner
direkte inn i et lokalt lag.

Se ÅP-U29: så lenge medlemslista kommer fra serveren og vennelista er lokal, er
det to ulike mengder som ikke kan sammenlignes. De kan ikke slås sammen før
venner faktisk er serverbaserte.

### ÅP-U32 — Medlemsprofil i lagvisningen · label `ui`

**Eierbeslutning 2026-08-22. Hører til steg (4).**

Klikk på et lagmedlem **som ikke er venn** åpner en profil med:

- visningsnavn
- bruker-ID
- mulighet til å sette et **lokalt kallenavn** (se ÅP-U33)
- en **«Legg til som venn»**-knapp

Medlemmer som **allerede er venner** vises i lagvisningen med **antall
øvelsesskudd** ved siden av navnet — som er delingsmodellen i ÅP-U30 gjort
synlig: resultater følger vennskapet, ikke medlemskapet.

Avhenger av ÅP-U29 (medlemslista må komme fra serveren) og av **issue #14** —
uten å vite hvem *jeg* er i `members[]` kan visningen ikke skille «meg» fra «et
medlem jeg kan legge til som venn», og ville tilbudt brukeren å bli venn med seg
selv.

### ÅP-U33 — Identitet og gjenkjennelse ved navnebytte · label `ui`

**Eierbeslutning 2026-08-22, delvis. Hører til steg (4).**

- **Lokalt kallenavn per person**, lagret på egen enhet, **deles med ingen**.
  Dette er **hovedløsningen** på at folk skal kjenne igjen hverandre når
  visningsnavn endres.

Feltet finnes allerede i klienten som `Friend.nickAlias`, men bare for venner og
bare lokalt i dagens lokale vennemodell. I steg (4) må det gjelde enhver person
man møter i appen — også et lagmedlem som ikke er venn (ÅP-U32).

- **`public_id` vises diskret i medlemslista som fasit** — under visningsnavnet.
  Formålet er at to personer med samme navn kan skilles, og at en navneendring
  ikke skjuler hvem det er.

Rollefordelingen mellom de to: **kallenavnet er hovedløsningen**, `public_id` er
**oppslagsverket når kallenavnet ikke er satt**. Den skal derfor være lesbar,
ikke fremtredende.

**Konsekvensen er vurdert og akseptert, ikke oversett:** `public_id` er også det
man oppgir for å legge til en venn. Å vise den i medlemslista betyr at **alle i
laget kan sende meg en venneforespørsel**. Det er greit — vi er i samme lag — men
det er et valg, og det skal stå som et valg. Den som senere vurderer å vise
`public_id` et sted *utenfor* laget, må ta stilling til det samme på nytt, og
der er svaret ikke gitt.

Merk sammenhengen med ÅP-U30: laget ser navn og medlemskap, ikke resultater. En
venneforespørsel fra et lagmedlem er derfor veien fra det ene til det andre, og
`public_id` i medlemslista er det som gjør den veien farbar uten at noen må
utveksle noe utenfor appen.

### ÅP-E12 — Skal appen be om innlogging når sesong 2 starter? · krever eier

UI-speccen slår fast: «En jeger som bare vil scanne skiver skal ikke føle at hen
har hoppet over noe. **Ingenting i appen ber om innlogging uoppfordret.**»

Eier stiller spørsmålet selv: sikkerhetskopi av resultater er viktig, og det
krever konto. Skal appen da gi et prompt når sesong 2 starter?

Det er en reell motsetning mellom invariant 1 i `android/CLAUDE.md`
(offline-først, ingen funksjon krever innlogging som ikke *er* om noen andre) og
det å verne data brukeren har samlet i et helt år. **Kan ikke avgjøres i kode**
— det er et produktvalg om hvor påtrengende appen har lov til å være, og det er
eierens.

### ÅP-U34 — Den ytre tidsvakten på analysen: tråden og grensen · label `ui` · krever eier

Eiers bestilling 2027-01-02: «vis det som feilet analyse, og legg inn en ytre
tidsvakt som reserve», etter kjernens funn at ett bilde brukte over fire
minutter der fem andre brukte 1,2–1,7 sekunder. Issue **#35**. To ting i den kan
ikke avgjøres i kode.

**1. Hva som skal skje med køen bak en hengende analyse.**
`BestefarCore.analyze` er et blokkerende JNI-kall og kan ikke avbrytes utenfra —
vakten gir opp å *vente*, den stopper ikke arbeidet. `analysisExecutor`
(`CaptureActivity.kt:67`) er **én tråd**, så den hengende analysen blokkerer alle
senere. Viser appen «feilet analyse» og brukeren scanner på ny, står det neste
kallet i kø bak det første og henger også — brukeren får da en feilmelding, prøver
igjen, og henger igjen, uten noe som forklarer hvorfor. **Vakten ville i det
tilfellet gjort appen mindre brukbar enn uten den.**

De to opplagte utveiene har hver sin pris: én tråd per analyse (flere
samtidige 50 MB-bitmaps i minnet), eller forkast og gjenopprett executoren (det
hengende arbeidet fortsetter usett til det er ferdig). Ingen av dem er gratis, og
valget avgjør hva brukeren faktisk opplever når det skjer igjen.

**2. Grensen.** 15 sekunder er foreslått — nær to ganger auto-capture-vinduet på
8 s, og ti ganger den målte normaltiden med margin. **Tallet er ukalibrert og er
en terskel**, altså eiers. Det bør ligge på terskelflaten i testmodus
(`Tuning.kt`, v0.37) så det kan prøves på banen uten nytt bygg, på samme måte som
ÅP-U2. Grensen må dessuten ligge *utenfor* kjernens egen indre tidsgrense, som
ikke er bygget ennå — så den kan ikke tallfestes endelig før den finnes.

Det som **ikke** er åpent: at vakten ikke kan avbryte kallet, og at et sent svar
må dø stille uten å tegne seg oppå en skjerm som ikke finnes lenger (samme klasse
som issue #24). Begge er håndverk, og de bygges når 1 og 2 er avklart.

---

## Avklart

Punkter som er lukket. Beholdes med dato så de ikke tas opp igjen.

| Punkt | Avklart | Utfall |
|---|---|---|
| `bf_version()` over FFI | 2026-08-06 | Løst: `BESTEFAR_CORE_VERSION` i `core/include/bestefar/version.h`, uavhengig av appens `versionName`. backend_spec §8. |
| `kills[]` som liste i venne-modellen | 2026-08-05 | Kan ikke leveres. Løst som flyktig push-kunngjøring (`POST /v1/hunts/announce`); ingenting om art eller sted lagres. backend_spec §3. |
| Definisjonen av `trend` | 2026-08-05 | Siste ~20 skudd minus de ~20 foregående, talt i skudd. Se ÅP-B3 for det som fortsatt er åpent. |
| Skadedata i forskningsdata | 2026-08-06 | Skal kunne lagres, bak egen bryter, av som standard. Se ÅP-B2 for navn/feltliste. |
| Utskiftning av `BACKUP_ESCROW_SECRET` | 2026-08-06 | `_OLD`-fallback med omkryptering ved lesing + nøkkel-ID i `/health`. Siste del lukket som ÅP-E6. |
| ÅP-E3 — `FCM_SERVICE_ACCOUNT_JSON` | 2026-08-10 | **Satt i produksjon.** Verifisert ved at `GET /health` svarer `"push":"fcm"` og ikke `"push":"log"` — `push.backend_name()` gir `fcm` bare når tjenestekonto-JSON-en lot seg lese. `FCM_PROJECT_ID` ble aldri nødvendig; `push.project_id()` leser den fra JSON-en. Merk hva testen *ikke* dekker: at nøkkelen er lesbar er ikke det samme som at FCM godtar den. Det viser seg først når et varsel faktisk sendes. |
| ÅP-E4 — `GOOGLE_CLIENT_IDS` | 2026-08-10 | **Satt i produksjon.** Verifisert ved at `POST /v1/auth/google` med et ugyldig `id_token` svarer **401 «Ugyldig Google-token»** og ikke 503 — altså at `aud`-sjekken faktisk kjører i stedet for å bli hoppet over som ukonfigurert. Testen sier at secreten er lest; den sier ikke at *verdien* er riktig web-klient-ID. Det viser seg først ved en ekte innlogging fra klienten. **Den innloggingen er gjort 2026-08-15:** bruker logget inn med Google fra v0.27 og gjenopprettet en kopi tatt med v0.25 — en gjennomført gjenoppretting krever gyldig tokenpar, så verdien er riktig. Dermed er også ÅP-E4 helt lukket, ikke bare delvis. Se `android/ARCHITECTURE.md`. |
| ÅP-B5 — Cloudflare R2 er betalt for og ubrukt | 2026-08-15 | **Koblet inn.** Speccen avgjorde valget: §6 og §0.1 sier begge at bildene ligger i objektlagring, så «avvikle oppsettet» ville krevd en spec-endring og ikke en kodebeslutning. `POST /v1/failed-analyses` laster opp via `app/services/objstore.py` (SigV4 uten boto3) og lagrer bare `object_key`. Backend B-44/B-45/B-46. Gamle `image_legacy`-rader er ikke flyttet — se ÅP-B11. |
| ÅP-D1 — CI-actionene kjørte på avviklet Node | 2026-08-16 | **Bumpet, alle tre områdene i én commit etter avtale med eier** (`a020dc3`) — den ene endringen eierskapsmodellen ikke dekker, notert i commit-meldingen og i toppen av `ci.yml` så de to andre instansene ikke lurer. `checkout` v4→v7, `setup-python` v5→v7, `setup-java` v4→v5, `cache` v4→v6, `setup-gradle` v4→v6, `setup-flyctl` `@master`→`@1.6`. **Runtime ble lest fra `runs.using` i hver actions `action.yml` på den taggen vi peker på**, ikke antatt: `setup-flyctl@1.5`, som GitHub melder som «latest release», kjører node20 — å pinne til den ville låst oss på runtimen som avvikles, og `@master` var allerede node24. Verifisert på to måter, siden grønn kjøring og fravær av advarsel er to ulike påstander: alle fem jobbene `success` (CI 31940266418, Deploy backend 31940266433), **og** null node20-annotasjoner mot fire i kjøringen før (31879818643). Pinningen av `setup-flyctl` var eget avsnitt i punktet og er lukket samtidig. |
| ÅP-B11 — gamle bilder i `image_legacy` | 2026-08-15 | **Flyttet til R2, ikke kastet** (eieravklaring: de er materialet ÅP-U14 mangler). Kjørt med `tools/migrate_legacy_images.py --utfoer` på Fly-maskinen: fem rader, 13 byte til 3 844 036 byte, 10 509 298 byte til sammen, alle JPEG, alle med innsendingsdatoen i nøkkelen. Hver rad ble lest tilbake og sammenlignet byte for byte før `image_legacy` ble tømt (B-48). Verifisert ved at `GET /health` gikk fra `"bilder": "r2 (5 gamle rader i basen)"` til `"bilder": "r2"`. Merk to ting for ettertiden: «11 MB-raden» fantes ikke — det var totalen, og ingen rad var over 8 MB-grensen — og rad 2 er 13 byte, altså en avkortet innsending uten bildeinnhold. Fire av de fem er `ocr_mismatch`. |
| ÅP-E10 — R2-secretene og signeringen | 2026-08-15 | **Virker mot ekte R2.** Secretene sto i Fly fra før (punktet påstod først det motsatte, og ble rettet). Verifisert ved å kjøre `tools/r2_check.py` **inne på Fly-maskinen**, der secretene faktisk er: `flyctl ssh console -a bestefar-api -C "python tools/r2_check.py"` svarte `PUT: ok` / `GET: ok (64 byte, identisk)` / `DELETE: ok` mot bucketen `bestefar-scan-failures`. Det er hele rundturen, ikke bare at verdiene lot seg lese — `/health` sier `"bilder": "r2"` uansett om Cloudflare avviser signaturen. Verktøyet ligger i imaget nettopp derfor (B-47). Merk hva testen *ikke* dekker: at en ekte donasjon fra klienten går gjennom hele veien; det viser seg først når `POST /v1/failed-analyses` svarer 201 med en `object_key`. |
| ÅP-E11 — R2-secretene måtte byttes til den EU-bundne bucketen | 2026-08-20 | **Gammel bucket tømt og slettet; all lagring går til `bestefar-scan-failures-eur` (jurisdiksjon `eu`).** Steg 1–3 ble gjort 2026-08-18: secretene byttet, sju objekter (16 096 622 byte) kopiert med uendret nøkkel og lest tilbake byte for byte, og en ekte donasjon fra appen verifisert i den nye bucketen med **0 byte i den gamle** — altså at også skrivingen, ikke bare kopieringen, går dit. **Merk hva tallene her teller:** «sju objekter» er objekter i R2, ikke rader i basen (en donasjon der opplastingen feilet har ingen objekt), og «rad 11» er en rad-**ID**, ikke et antall. Databasen hadde 9 rader da den ble talt 2026-08-21 — se ÅP-B13, som forklarer hvorfor de tre tallene ikke skal stemme overens. Steg 4 er gjort 2026-08-20: `bestefar-scan-failures` er ikke bare tømt, den er slettet, så det finnes ikke lenger en bucket uten jurisdiksjonsbinding å komme i skade for å skrive til. Fire feilkonfigurasjoner måtte rettes underveis uten at noe hos oss fanget dem — det ga ÅP-B12/B-51. Detaljene: `backend/BESLUTNINGER.md` B-50, `backend/CHANGELOG.md` 2026-08-16. |
| ÅP-E6 — kopi av `BACKUP_ESCROW_SECRET` utenfor Fly | 2026-08-10 | **Utført av eier.** Verdien finnes nå lagret et annet sted enn i Fly secrets, så den kan gjenopprettes hvis Fly mister den eller den overskrives ved et uhell. Hvor kopien ligger, står ikke her og skal ikke stå her. Dermed er alle tre tiltakene i backend_spec §2.1 på plass. |
