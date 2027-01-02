# Til utvikler — v0.28

---

# UI — v0.38: bestillingen 2026-12-31, punkt 1–5

APK-en ligger i `dist\Bestefar-0.38.apk`, signert med samme sertifikat som v0.36
og v0.37 (SHA-256 `1e8a8c26…5615`), `versionCode` 38 > 37. Den oppdaterer rent
over den du har på telefonen.

**Ingenting er committet.** Du ba om å teste først.

## 1. Teksten på scan-skjermen

Tre regler, som bestilt: ingen tekst de første 2 sekundene, «La skjermen fylle
rammen, og hold stille.» som fast tekst, gjenskinnsteksten som eneste
alternativ, og minst 1 sekund før en tekst byttes. Edge_cut-hintet fra `49e3941`
er tatt ut igjen — den faste teksten dekker avkuttet skive.

Gjenskinnsteksten vises når **mer enn halvparten** av framene i siste sekund ble
stoppet av gjenskinnsporten. Jeg teller frames og ikke millisekunder; framene
kommer jevnt (~30/s), og en telling antar ingen bildefrekvens.

### De 32 loggene gjennom regelen

| | v0.37-regelen | ny regel |
|---|---|---|
| tekstbytter, alle 32 scan (5132 frames) | **233** | **12** |
| scan med bare én tekst hele veien | 4 | **22** |
| scan som aldri rakk å vise noe | 0 | 2 |
| scan med minst ett bytte | 28 | 8 |

Det er hele poenget med bestillingen i ett tall: 233 → 12.

**Gjenskinnsteksten ville vist seg i 9 av 32 scan**, og den sto så lenge:

| logg | tekstforløp | hvor lenge gjenskinn sto |
|---|---|---|
| 133834 | KOMPONER → GJENSKINN → KOMPONER | 1,0 s |
| 133855 | GJENSKINN → KOMPONER → GJENSKINN | 1,0 s + 1,0 s |
| 135746 | KOMPONER → GJENSKINN | 0,4 s (scanen tok slutt) |
| 135802 | GJENSKINN → KOMPONER | 1,3 s |
| 135836 | GJENSKINN → KOMPONER | 2,2 s |
| 140137 | GJENSKINN | 6,0 s — hele scanen |
| 140220 | KOMPONER → GJENSKINN → KOMPONER | 1,0 s |
| 140243 | KOMPONER → GJENSKINN | 2,7 s |
| 140302 | GJENSKINN → KOMPONER | 1,7 s |

De fire scanene ÅP-K7 peker ut som gjenskinnstilfeller (13:38:34, 13:57:46,
14:02:20, 14:02:43) er alle med i lista. Teksten treffer altså de rammene punktet
handler om — uten å flimre i dem.

To scan rakk aldri å vise noe: kurvstolen (0,6 s før gatingen utløste) og
14:01:52 (1,9 s). Det er riktig oppførsel — begge fikk bildet sitt før to
sekunder var gått.

**Forbehold om nullpunktet:** loggen starter ved første gatede frame, mens appen
teller fra skjermen åpnes. Replayen er derfor litt *konservativ* — i appen har
kameraets oppstartstid allerede spist av de to sekundene når første rad skrives.

## 2. «Kontroll av treffene nødvendig» (T1a)

Vises for **tidsgrense-capturer og OCR-avvik**, uavhengig av hverandre. At OCR
tilfeldigvis er enig endrer ikke hvordan bildet ble til, så en timeout går hit
uansett.

Fotoet med treffene tegnet oppå, appens poeng og skjermens ved siden av
hverandre, avkryssing for å sende bildet til feilanalyse, og **[Forkast]** /
**[Bruk treffene]**.

**To ting du bør vite om denne, fordi de er valg og ikke detaljer:**

1. **OCR-presedensen ved uenighet er borte.** «Lagre leste poeng» fantes fra
   v0.27 og lot OCR overstyre kjernen når de to spriket. Med [Forkast] /
   [Bruk treffene] er det ikke lenger et valg — skjermens poeng *vises*, men det
   er treffene som lagres hvis du bruker dem. Ved enighet (≤ 0,2) oppdaterer OCR
   fortsatt sømløst, som før. Si fra hvis du vil ha en tredje knapp («Bruk
   skjermens poeng»), så er det en liten endring.
2. **Taggen `user_confirmed` sendes ikke ennå.** Backend eier enumet, en ukjent
   verdi gir 422, og 422 er ikke `retryable` — den ville kastet nøyaktig de
   donasjonene taggen finnes for. Issue **#19** er meldt. Fram til den er rullet
   ut blir slike køelementer **stående i køen**: de telles i «venter på å bli
   sendt», og «Send nå» svarer «N venter på en oppdatering av tjeneren». Ingenting
   går tapt, men ingenting kommer fram heller.

## 3. Feilet analyse

[Forkast] / [Send til feilanalyse], og skjermen går til hovedsiden når bildet er
sendt. Samme to knapper på «for mange treff»-skjermen.

**«Scan på ny»-knappen er borte** fra begge — du ba om to valg. Veien tilbake til
en ny scan er Scan-knappen på hovedsiden, altså ett trykk ekstra. Si fra hvis det
er feil avveining på standplass.

## 4. De tre funnene fra banen

- **Kø-meldingen.** `Sync` følger nå det ene elementet du sendte og melder hva
  som faktisk skjedde: «Sendt til feilanalyse. Takk!», «Lagt i kø. Sendes når du
  er på nett.» eller «Bildet kunne ikke sendes.» Den gamle teksten var skrevet
  før sendingen var forsøkt og kunne bare gjette — på wifi gjettet den feil hver
  gang.
- **Menyen.** Sending går til hovedskjermen.
- **OCR.** Lesingen er avgrenset til poenglista: tabellen med løpenummer 1, 2,
  3 … uten hull. Snittraden rett under lista (`8.8 ↑`) var den konkrete falske
  kilden — den har ikke noe løpenummer og faller ut. `SUM` og antall skudd leses
  separat, og summen av heltallsdelene må stemme med `SUM`; gjør den ikke det,
  forkastes avlesningen. **Terskelen 0,2 er urørt.**

  Modellen er relativ og ikke koordinater, så den skal overleve zoomvisninger og
  skråstilte foto. 15 m-bildet (15:09:32) vil nå falle på SUM-kontrollen — lista
  viste 5 av 25 skudd mens SUM gjaldt alle 25 — og det er riktig: der *kan* vi
  ikke ha noen mening.

## 5. `gate_summary` (issue #20)

Sendes med alle innsendinger til feilanalyse. B-57 er bekreftet i produksjon
(issue #20, `Deploy backend` 52996617355 grønn), så feltet finnes på serveren før
klienten begynner å sende det.

**Bare de ti portnavnene i #20 sendes** — jeg har sammenlignet enumet i
`Gates.kt` mot lista i issuet, navn for navn. De sammensatte dommene
(`quality_ok`, `should_capture`, `roi_found`, og radtelleren fra testmodus) er
utelatt, slik #20 ber om: de er avledet av de ti, og en frame felt av `glare`
ville blitt talt to ganger. Ingen ellevte port er funnet på, så ingen ny
backend-bestilling trengs denne runden.

Tellingen går fra scan-skjermen åpnes til bildet tas, som bestilt. Tre ting om
konvensjonen, som står i `android/KONTRAKT.md` §2 fordi backend leser tallene:
`frames` teller alle frames matet til kjernen (også de uten ROI), `blocked`
teller bare frames **med** ROI, og en frame felt av flere porter telles i hver av
dem. En avslått port utelates helt — `0` ville sagt «porten stoppet ingenting».

Sammendraget telles **alltid**, ikke bare i testmodus. Den som donerer et
mislykket scan er sjelden den samme som har skrudd på utviklerverktøy.

### Hvordan det ser ut på ekte data

Jeg kjørte konvensjonen over de 32 feltloggene. Dette er 14:02:20, den største
av dem:

```json
{"frames":224,"duration_ms":7414,"blocked":{"sharpness":0,"clip_lo":0,
 "clip_hi":0,"coverage":0,"screen_width":116,"bull_width":112,"glare":35,
 "ring_evidence":108,"edge_cut":24,"stable":145}}
```

**190 byte** — grensen er 2048, så den er ikke i nærheten av å være et problem.
Summen av `blocked` (540) er større enn `frames` (224), akkurat som konvensjonen
sier den kan være: de fleste frames felles av flere porter samtidig.

To ting dette bekrefter, som ikke er selvsagte: de fire inerte portene fra
feltrapportens §4.1 (`sharpness`, begge klippene, `coverage`) står på **0 i alle
32 loggene**, altså regner klienten dem likt som replay-modellen din. Og den
bindende porten varierer mellom scanene — `screen_width`, `stable` og
`ring_evidence` bytter på å være størst — som er nøyaktig den fordelingen ÅP-K1
trenger fra flere telefoner enn din.

## Verifisert

- `assembleDebug` og `assembleRelease` grønne (inkl. `lintVitalRelease`).
- Tekstregelen kjørt mot alle 32 probeloggene fra 2026-12-29 — tallene over.
- APK-en signert med samme sertifikat som v0.37, `versionCode` 38.

## Ikke verifisert — dette må testes på telefon

Fem ting, og alle fem kan feile stille:

1. **At OCR fortsatt finner poenglista.** Den nye avgrensningen kan svare «ingen
   mening» der den før svarte feil — det er en forbedring. Men svarer den «ingen
   mening» *alltid*, er finpussingen i praksis skrudd av uten at noe sier fra.
   Testen: scan en serie der appen leser riktig, og se at poengene fortsatt
   oppdateres sømløst (ingen bekreftelsesskjerm).
2. **At treffene havner riktig oppå fotoet** på bekreftelsesskjermen. Skalering
   og rotasjon er regnet ut, ikke sett.
3. **At tidsgrensen faktisk gir bekreftelsesskjermen.** Pek på noe som ikke er en
   skive i åtte sekunder.
4. **At `gate_summary` tas imot med 201** og ikke 422. Send ett bilde til
   feilanalyse og se at køen går til null.
5. **At kø-meldingen sier «Sendt»** på wifi — det var punkt 4 i bestillingen.

## En merknad om ÅP-U1-teksten

**Den er allerede på `main`, i en annen instans' commit.** Jeg oppdaterte ÅP-U1 i
`AAPNE_PUNKTER.md` som en del av denne runden; backend-instansen committet
`AAPNE_PUNKTER.md` med eksplisitt sti i `b2d7a21` («Dropp metadata_json … B-58»,
2026-12-31 17:46) mens min endring
lå ucommittet i arbeidstreet, og `git commit <sti>` tar arbeidstreets innhold.
Commiten er pushet, så den kan ikke skrives om.

Ingen skade skjedd — teksten er riktig, og den er dokumentasjon, ikke kode, så
treet er fortsatt byggbart. Men den står nå under en commit-melding som ikke
nevner den, og **min v0.38-commit vil derfor ikke inneholde ÅP-U1-endringen**.
Jeg skriver det her så historikken kan leses riktig etterpå.

Det er fella i rot-`CLAUDE.md` §7.1 sett fra den andre siden: eksplisitte stier
verner den som committer mot å få med for mye *av sitt eget*, men ikke mot å dra
med en annen instans' ucommittede arbeid i samme fil. Den eneste virkelige
beskyttelsen er å committe små endringer i delte filer med én gang — noe som
kolliderer med at du vil teste før commit. Derfor tok jeg det ikke videre.

## Ett spørsmål

Tidsgrensen står fortsatt på 8 sekunder. Feltrapportens T2 sier at den **ikke bør
senkes** (de tjue vellykkede gatingene lå på 1,9–7,4 s), og jeg har ikke rørt
den. Men nå som et tidsgrense-bilde krever bekreftelse, er spørsmålet om den
heller bør være *lengre* — den koster nå brukeren en skjerm, og gevinsten er
fortsatt måledata. Jeg har ikke gjort noe med det uten at du sier fra.
