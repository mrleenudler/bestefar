# Til utvikler — musingsUI runde 7 (v0.9)

Kopi av tilbakemeldingene fra `musingsUI.txt` og hvordan de er løst. Flere punkter
var «ikke implementert i forrige runde» — årsaken er notert der den er funnet.

## Globalt
- **Topplinje 5 % ned.** Årsak funnet: `column.addView(view, MATCH_PARENT, WRAP_CONTENT)`
  lagde nye `LayoutParams` og nullet `topMargin`. Nå 1-args `addView(view)`, så
  marginen (`heightPixels * 0.05`) faktisk beholdes.
- **Forskningsdialog.** Vises to steder: (a) Ja/Ikke nå/Aldri-popup etter N serier
  (fra resultatflyten), (b) delings-checkbokser fra jaktloggen. (b) er nå
  **auto-krysset** første gang. Teksten var allerede oppdatert i runde 6.
- **Oppstartsmelding av/på.** «Vil du dele bilder …»-vinduet kan slås av i Avanserte
  innstillinger (`Store.startupDonateAsk`, default på).
- **Popup-modell.** Liste-popuper som manglet Avbryt fikk `setNegativeButton(Avbryt)`
  som «Rediger lag».

## Innsikt (ombygd)
- **(i)** er nå eksplisitt 36 dp, tema-tintet, t.h. for tittelen.
- **Silhuetter/piktogrammer:** valgt = sort (lys) / tekstfarge (mørk); uvalgt = grå.
  Presentasjonssilhuetten er tekstfarget (grå kun når data mangler). Viltnavnet har
  default tekstfarge.
- **«To loddrette striper over jeger-ikoner»:** kom av at hele ImageButton (med
  bakgrunn/ramme) ble skalert 1,8× (sittende). Nå ligger rammen på en FrameLayout av
  fast størrelse, og bare det indre bildet skaleres.
- **Størrelser:** FIT_CENTER i cellen normaliserer allerede SVG-ene, så de store
  enum-skalaene doblet opp. Innsikt bruker egne skalaer (liggende 1,0; sittende 0,75;
  knestående 0,8; stående 1,0). De opprinnelige −65 %/+80 %-forslagene gjelder
  **stillingsvelgeren etter scan** — der er ikonene nå homogenisert (fast iconSize).
- **Ramme rundt matrisen:** jeger-stilling høyrejustert (stående over hold-kolonnen),
  hold-kolonne like bred som stående-cellen og høy nok til å ramme matrisen (6 celler
  ≈ 5 rader), dyr-vinkling venstrejustert nederst (til venstre for 200 m). Hold-
  knappene viser tresifret tall **og** «m» (redusert inset så «100 m» ikke kuttes).
- JJJJ/A/VT/DDD-arrangementet og «Grønn/rød i fet» var merket `<ignore>`.

## Poeng-visning + karusell
- **«Poeng:»** står nå foran totalen (`Poeng: 72,5 (70)`). «Poeng:»-overskriften over
  poenglista var allerede der.
- **«… med anlegg/reim»** vises (var allerede kodet; verifisert — krever at man
  faktisk valgte hjelpemiddel i stillingsvelgeren).
- **Dato** «8. mars 2026    08:38» (fire mellomrom for luft) vises nå på resultatkortet.
- **«Mitt gjennomsnitt for denne stillingen»** (uten «for sittende», uten KI).
- **Skive:** fjernet ekstra hvit ytre halvring (maxR 10,5 → 10).
- **Karusell** i Serielogg: rik visning (skive + «Poeng:»-liste + total + snitt) med
  piler i endene + OK. Datoen animeres når **dagen** bytter: starter ~3× og ~20 % ned
  til høyre, zoomer til default på 1 s, ikke-blokkerende, avbrytes ved nytt piltrykk.
- **Dummy-scan:** 10 skudd.

## Profil / Venner / Jaktlag
- **Profil:** «+ legg til nytt lag» er outlined (ikke uthevet). Lag-rekkefølgen følger
  `sortOrder` (samme som Venner).
- **Profil-lag-medlemskap:** «Slett lag» håndterer: eneste medlem → slett stille;
  flere medlemmer → forlat; eneste leder → oppløs for alle / overfør + forlat.
- **Jaktlag:** medlemmer er klikkbare → karusell der pilene går **helt rundt** + OK.
  Lagleder(e) merkes «(Lagleder)» øverst, ellers alfabetisk. «Slett lag» er lagt til
  i Rediger lag.
- **Venner:** dobbelt innrykk for medlemmer i lag.
- **Utvikler → «Legg til venn»:** navn + velg lag, genererer en venn med 5 serier á
  10 skudd (50 øvelsesskudd) for å teste venne-/lag-UI.

## Logg jaktskudd
- **Felling-checkbox** vises nå også i den forenklede (forsknings-av) flyten, med
  samme bekreftelsesdialog ved uavkrysset.
- **Posisjon logges også** når forskningsdeling er av.
- **Skuddlogg:** «Utfall: Dødelig» + «Felling vellykket» var redundant — ved dødelig
  vises kun felling-status, i samme font som resten.
- **Rediger:** etikett foran hvert felt; eksisterende tekst forhåndsutfylt og
  redigerbar; **dato redigerbar**; utfallsknappene stablet loddrett; «Skade» vist som
  «Ettersøk»; «Dyret ble ikke funnet» kun når Ettersøk er valgt.
- **Mørk modus:** stilling-silhuettene i jaktloggen tintes til tekstfarge.

## Fremdeles backend-avhengig (skjelett på enheten)
Lagleder-avstemning (7-dagers nedtelling, push, enstemmig-avslutt), «Fjern inaktiv
lagleder», invitasjoner og kryssbruker-varsler ved navnebytte/fjerning. Se
`backend_spec.md` §4/§11.

## Kjerne — reproduserbarheten (ÅP-K8): måling og forslag

Oppdraget var å finne hvilket steg som slår om først under ±1 LSB, klassifisere
utfallene, og rapportere med forslag **før** kodeendringer. Ingen endring er
gjort i analysen. Det eneste som er committet er stadielogging bak miljøflagg
(`4e3992b`), og `verify_cset_cpp.py` gir fortsatt 10/10 etter den.

**Oppsett.** 34 feltbilder fra 2026-12-29, 6 kjøringer hver: k=0 er bildet lagret
om til PNG uten endring, k=1..5 legger uniform støy {−1,0,+1} per piksel og kanal,
fast frø 20261229. PNG er tapsfritt, så støyen er det eneste som skiller
kjøringene. Rådata per kjøring ligger i `_lsb_stages_raw.json`.

### 1. Hvilket steg slår om først

**Ringkalibreringen, med god margin.** Av de 24 ustabile bildene:

| Hvor kjøringene skiller lag | Antall |
|---|---|
| `calibrate_and_refine` returnerer ingenting i noen kjøringer, en kalibrering i andre | 14 |
| `validate_calibration` slår om mellom OK og AVVIST | 1 |
| Nådde slutten i alle kjøringer — omslaget er nedstrøms (treffantall) | 8 |
| Tidsgrense, ingen data (se punkt 4) | 1 |

Det var **ikke** overlappsøket og **ikke** porten for antall treff, som var de to
mistenkte. De står for til sammen 2 bilder.

### 2. Klassifisering av utfallene

| Klasse | Antall | Hva brukeren ser |
|---|---|---|
| **Godkjent mot avvist** | 16 | Samme bilde gir analyse én gang og feilmelding neste |
| **Ulikt treffantall** | 8 | Alle godkjent, men f.eks. 3 mot 4 treff |
| **Bare sum, samme antall** | 0 | — |
| Stabile | 10 | Samme svar hver gang |

«Sum mot sum» finnes altså ikke som egen klasse, men **opptrer inne i 4 av
antallsbildene**: ved samme treffantall spriker summen likevel, fordi treff
flytter seg over en ringgrense. 133843 gir ved 12 treff summene 59, 65 og 69.
Det er ikke desimalstøy — det er hele poeng.

**Forbehold om «bare desimaler»:** målingen sammenligner status, antall og
heltallssum. To kjøringer som er like der, men ulike i desimalene, telles som
samme svar. De 10 stabile er derfor stabile *på heltallssummen* — desimalavvik
er usynlige for denne målingen, og den klassen er ikke utelukket, bare ikke målt.

### 3. Ytre sirkel: forsterker, men ikke årsak

Dette er rundens viktigste negative resultat, og det omgjør min egen hypotese.

Radiusestimatet fra `find_outer_circle` er voldsomt ustabilt — på 124949 spenner
det fra 25 til 1158 piksler mellom kjøringer av samme bilde. Men **det avgjør
ikke utfallet**:

- Radius skiller godkjent fra avvist fullstendig i bare **4 av 15** bilder.
- **Stabile bilder har også voldsom radiusustabilitet.** 134508 spenner 122 % av
  radien sin og gir likevel samme svar alle 6 gangene. Median relativ spredning
  er 68 % blant ustabile, men 17 % blant stabile — forskjell i grad, med stor
  overlapp.
- Kalibreringen absorberer det normalt: på 140042 svinger radius 454 px mens
  `delta` rører seg 0,16 px av 75,6.

Ytre sirkel er altså upålitelig i begge klasser, og kjeden henter seg vanligvis
inn. Jeg trodde den var årsaken; det er ikke vist.

### 4. En kjøring henger i over fire minutter

På 124949 bruker én av seks støyvarianter **over 240 sekunder** der de fem andre
bruker 1,2–1,7 s. Første måling lot den gå i over 600 s. Verifisert at det ikke
er instrumenteringen: **samme tid med og uten debug-flagg.**

Dette er samme klasse som reproduserbarhetsproblemet — ±1 LSB flytter kjøretiden
to størrelsesordener — men alvorligere i appen, der auto-capture har et
8-sekundersvindu. Jeg har ikke lokalisert hvor den henger: stderr er blokkbuffret
når den går til fil, og bufferet går tapt når prosessen drepes (kontrollmålt:
normal kjøring skriver 1215 tegn, drept etter 1 s skriver 0). Å lokalisere den
krever ubuffret stderr eller en tidtaker per stadium.

### Forslag, i prioritert rekkefølge

1. **`extract_edge_points`: terskelen er en persentil over en støyavhengig
   populasjon.** Antall piksler over `mag_floor` varierer med hundrevis mellom
   kjøringer, så persentilen lander et annet sted, og punktmengden blir en annen.
   Dette er det øverste leddet i kjeden. Forslag: la terskelen bygge på en
   støyuavhengig størrelse (absolutt gradientterskel, eller persentil over et
   fast rutenett) i stedet for over en populasjon som selv flytter seg.

2. **`intersection_vote` trekker par som *indekser* i en punktmengde hvis lengde
   varierer.** Frøet er fast (42), men `rng() % n` med ulik `n` gir en helt annen
   utvalgsmengde. Determinismen er altså betinget av `n`, og `n` er støyavhengig.
   Dette er en reell determinismefeil, ikke bare støyfølsomhet. Forslag: gjør
   utvalget uavhengig av `n` — fast skritt gjennom en kanonisk sortert punktliste,
   eller trekk fra et fast antall bøtter.

3. **Ringkalibreringen trenger et utfall mellom «ingenting» og «kalibrering».**
   14 bilder veksler mellom REJECTED_NO_RINGS og et svar. Slik den står nå,
   returnerer den `nullopt` uten å si hvor nær den var. Forslag: la den
   rapportere et kvalitetsmål, så det blir mulig å se om de avviste kjøringene
   ligger rett under en terskel (da er det terskelen som skal kalibreres) eller
   langt unna (da er det en annen feil). Det er også forutsetningen for å kunne
   besvare ÅP-K7, som er samme mønster rundt en terskel.

4. **Tidsgrensen bør undersøkes for seg.** Den er et driftsproblem, ikke et
   presisjonsproblem, og den rammer appen hardere enn et feil svar.

**Jeg har ikke rørt noe av dette.** Punkt 1 og 2 er begge i `outer_circle.cpp`,
som målingen akkurat viste *ikke* er den avgjørende faktoren for utfallet — de
vil gjøre kjeden mer deterministisk, men det er ikke vist at de gjør den mer
riktig. Punkt 3 er der omslagene faktisk skjer. Rekkefølgen over er etter hvor
langt opp i kjeden årsaken ligger, ikke etter forventet effekt, og det er verdt
en beslutning før noen begynner.
