package no.bestefar.app

import android.graphics.Bitmap
import android.graphics.Rect
import android.util.Log
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.Text
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.latin.TextRecognizerOptions
import kotlin.math.abs

/**
 * OCR-finpussing av poeng (musingsUI runde 4): leser poengtallene som den
 * elektroniske skiva skriver på skjermen, og kontrollerer de CV-detekterte
 * treffene mot dem.
 *
 * ## Fra v0.38: poenglista leses der den står, ikke der det står tall (ÅP-U1)
 *
 * Fram til v0.37 plukket heuristikken **alle** desimaltall i [0, 10.9] fra hele
 * bildet. Det er for grovt, og ÅP-U1 har sagt siden 2026-08 hva svaret er når
 * varselet blir falskt: modellér hvor på skjermen lista står — ikke hev
 * terskelen. Feltrunden 2026-12-29 ga det siste dyttet: snittraden rett under
 * lista (`8.8 ↑` på Kongsberg MPX) ligger i [0, 10.9] og ble lest som et skudd,
 * så en korrekt ni-skuddsserie kunne melde «skjulte treff».
 *
 * **Modellen er relativ, ikke koordinater.** Apparatet tegner poenglista som en
 * tabell: hver rad har et LØPENUMMER til venstre og poenget til høyre, og
 * numrene går 1, 2, 3 … uten hull. Det er den strukturen vi leter etter — ikke
 * et bestemt hjørne av bildet. En avlesning som bygger på faste koordinater
 * ville brutt sammen på første zoomvisning eller skråstilte foto; denne
 * overlever begge, og finner den ikke strukturen, svarer den
 * [Result.Inconclusive] i stedet for å gjette.
 *
 * Snittraden faller fordi den **ikke har et løpenummer**. `S-S = 69.8`,
 * `Xm -14.4` og `Ym 70.7` faller fordi de ligger utenfor [0, 10.9].
 *
 * ## To kontroller på siden av lista
 *
 * `SUM`-feltet og antall skudd leses hver for seg og brukes som kontroll:
 * summen av heltallsdelene må stemme med `SUM`. Gjør den ikke det, har vi lest
 * feil tabell eller feil rader — og da er riktig svar å ikke ha noen mening.
 *
 * HEURISTIKK / UKALIBRERT: terskelen 0,2 er fra spec og er **uendret**.
 */
object OcrVerifier {

    private const val TAG = "BestefarOcr"

    const val THRESHOLD = 0.2

    sealed class Result {
        /**
         * OCR bekrefter (maks avvik <= 0.2). `scores` er OCR-poengene å vise, i
         * SKJERMREKKEFØLGE — altså slik de står i poenglista på apparatet, ikke
         * sortert på verdi (musingsUI runde 10).
         */
        data class Match(val scores: List<Double>, val maxDiff: Double) : Result()
        /** OCR er uenig (> 0.2). `scores` er OCR-poengene i skjermrekkefølge. */
        data class Mismatch(val scores: List<Double>) : Result()
        /**
         * OCR leste et annet ANTALL poeng enn kjernen fant treff. Dette er ogsaa
         * `ocr_mismatch`, men retningen er to helt ulike feil:
         *
         * - **Faerre detekterte enn OCR-poeng** ([overDetected] = false): skjulte
         *   treff - to skudd i samme hull. OCR-presedens loeser det: poengene og
         *   summen blir riktige, det skjulte treffet mangler bare et merke.
         * - **Flere detekterte enn OCR-poeng** ([overDetected] = true):
         *   over-deteksjon. Her kan OCR-presedens ikke redde noe, fordi det
         *   overtallige treffet ikke eksisterer - det maa ut av serien.
         *
         * `scores` er OCR-poengene i skjermrekkefoelge.
         */
        data class CountMismatch(
            val scores: List<Double>, val detectedCount: Int,
        ) : Result() {
            val overDetected get() = detectedCount > scores.size
        }
        /** Fant ikke et sammenlignbart sett — la de detekterte stå urørt. */
        object Inconclusive : Result()
    }

    /**
     * Hva avlesningen FAKTISK så, og hvor den eventuelt stoppet (issue #25).
     *
     * **Hvorfor den finnes:** `Inconclusive` er ett svar på seks ulike grunner —
     * ingen tekst, ingen nummererte rader, kjede uten 1-er, for mange rader,
     * tall som ikke står i kolonne, eller SUM-kontroll som ikke stemmer. Fra
     * utsiden er de seks umulige å skille, og eier meldte 2027-01-02 at OCR ikke
     * så ut til å lese poenglista i det hele tatt. Uten dette målepunktet er
     * neste runde også gjetting.
     *
     * Fylles ved hver avlesning og leses av testmodus. [stop] er null når
     * avlesningen gikk igjennom.
     */
    class Diagnostics(
        val elements: List<String>,
        val rowCount: Int,
        val numbered: List<Pair<Int, Double>>,
        val chain: List<Double>,
        val sum: Int?,
        val stop: String?,
    ) {
        /** Én blokk for testmodus. Bevisst kort — den skal leses på standplass. */
        fun describe(): String = buildString {
            append("OCR: ${elements.size} ord, $rowCount rader\n")
            append("Nummererte par: ")
            append(if (numbered.isEmpty()) "ingen"
                   else numbered.joinToString(" ") { "${it.first}:${it.second}" })
            append("\nKjede: ")
            append(if (chain.isEmpty()) "ingen" else chain.joinToString(" "))
            append("\nSUM: ${sum ?: "ikke funnet"}")
            append("\nStoppet: ${stop ?: "nei - avlesningen gikk igjennom"}")
            if (elements.isNotEmpty()) {
                append("\n\nAlle ord:\n")
                append(elements.joinToString(" | "))
            }
        }
    }

    /** Siste avlesning. Se [Diagnostics]. */
    @Volatile
    var last: Diagnostics? = null
        private set

    /** Samles under avlesningen og fryses til en [Diagnostics] til slutt. */
    private class Diag {
        var elements: List<String> = emptyList()
        var rowCount = 0
        var numbered: List<Pair<Int, Double>> = emptyList()
        var chain: List<Double> = emptyList()
        var sum: Int? = null
        var stop: String? = null

        fun freeze() = Diagnostics(elements, rowCount, numbered, chain, sum, stop)
    }

    private val recognizer = TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS)

    /** Løpenummeret i venstre kolonne: «1», «12». */
    private val indexRe = Regex("""^\d{1,2}$""")

    /** Poenget: «8.4» / «8,4». */
    private val scoreRe = Regex("""^\d{1,2}[.,]\d$""")

    /** Hele raden lest som ett element: «1 8.4». */
    private val pairRe = Regex("""^(\d{1,2})\s+(\d{1,2}[.,]\d)$""")

    /** SUM-verdien: heltall, inntil tre sifre. */
    private val totalRe = Regex("""^\d{1,3}$""")

    /**
     * Kjør OCR og sammenlign. `onDone` kalles på hovedtråden.
     *
     * [rotationDegrees] (0/90/180/270) er rotasjonen som gjør [bitmap] opprett.
     * Bitmapen dekodes fra kameraets originalfil og er derfor i
     * sensororientering; ML Kit roterer selv når den får tallet. Sendes 0 for
     * et sideveis bilde, finner den ingen poengliste og svarer `Inconclusive` —
     * altså «fant ikke noe å sammenligne med», ikke «noe gikk galt».
     */
    fun verify(bitmap: Bitmap, rotationDegrees: Int, detected: List<Double>,
               onDone: (Result) -> Unit) {
        // OCR KJOERES UANSETT ANTALL TREFF, ogsaa paa null (eiers beslutning
        // 2027-01-02, issue #27). Fram til da returnerte denne metoden
        // `Inconclusive` med én gang naar `detected` var tom, og det var halve
        // den gjensidige sperren: kjernen kunne ikke godta 0 treff fordi
        // klienten ikke hadde noen bekreftelse aa gi, og klienten kunne ikke gi
        // en bekreftelse fordi den aldri ble spurt. Begge halvdelene aapnes i
        // samme runde. Kjernen godtar 0 treff NAAR RINGENE ER FUNNET - er de
        // ikke det, er det fortsatt en avvisning, og vi kommer aldri hit.
        recognizer.process(InputImage.fromBitmap(bitmap, rotationDegrees))
            .addOnSuccessListener { text -> onDone(evaluate(text, detected)) }
            .addOnFailureListener { e ->
                Log.w(TAG, "ML Kit feilet", e)
                last = Diag().apply { stop = "ML Kit feilet: ${e.javaClass.simpleName}" }
                    .freeze()
                onDone(Result.Inconclusive)
            }
    }

    /** Ett element i teksten: ordet og boksen det ble lest i. */
    private class El(val text: String, val box: Rect)

    /**
     * Det vi faktisk fikk lest av tabellen. [sum] er `SUM`-feltet når det ble
     * funnet, ellers null — zoomvisningene har ikke alltid tabellen med.
     */
    private class Reading(val scores: List<Double>, val sum: Int?)

    private fun evaluate(text: Text, detected: List<Double>): Result {
        val d = Diag()
        val reading = readScoreList(text, d)
        if (reading == null) {
            Log.i(TAG, "fant ingen poengliste: ${d.stop}")
            last = d.freeze()
            return Result.Inconclusive
        }
        // KONTROLLEN: summen av heltallsdelene mot apparatets eget SUM-felt.
        // Stemmer den ikke, er det lest feil rader - og en liste vi vet er feil
        // skal ikke faa korrigere kjernen.
        val sum = reading.sum
        if (sum != null) {
            val fromList = reading.scores.sumOf { it.toInt() }
            if (fromList != sum) {
                Log.i(TAG, "SUM-kontroll feilet: lista gir $fromList, skjermen " +
                    "sier $sum - forkaster avlesningen")
                d.stop = "SUM-kontrollen: lista gir $fromList, skjermen sier $sum"
                last = d.freeze()
                return Result.Inconclusive
            }
        }
        // TOM SKIVE, bekreftet av apparatet selv (#27). Den avgjoeres HER og
        // ikke i [compare], fordi det bare er her `reading.sum` finnes: en tom
        // poengliste betyr «SUM 0 og ingen rader», ikke «fant ingenting».
        // Skilles de to ikke, ville enhver framtidig tom avlesning blitt til en
        // bekreftet bomserie.
        if (reading.scores.isEmpty()) {
            last = d.freeze()
            // Er kjernen enig i at skiva er tom, er bomserien bekreftet. Fant
            // den treff likevel, er det et antallsavvik med retning - noeyaktig
            // over-deteksjonen T1a ble bygget for aa fange, og den verste
            // varianten: 6 treff og 52 poeng paa en skive apparatet selv viste
            // som tom (feltrapporten 2026-12-29).
            return if (detected.isEmpty()) Result.Match(emptyList(), 0.0)
                   else Result.CountMismatch(emptyList(), detected.size)
        }
        last = d.freeze()
        return compare(detected, reading.scores)
    }

    /**
     * Finn poenglista: radene med løpenummer 1, 2, 3 … og ett poeng hver.
     *
     * Returnerer null når strukturen ikke finnes — da er det ingen poengliste i
     * bildet, uansett hvor mange tall det måtte inneholde.
     *
     * **Ett unntak: en tom liste er også et svar.** Viser apparatet «SUM 0» og
     * ikke én nummerert rad, er skiva tom, og det er en avlesning — ikke et
     * fravær av en. Se grenen på `run.isEmpty()` (issue #27).
     */
    private fun readScoreList(text: Text, d: Diag): Reading? {
        val els = ArrayList<El>()
        for (block in text.textBlocks)
            for (line in block.lines)
                for (e in line.elements) {
                    val box = e.boundingBox ?: continue
                    val t = e.text.trim()
                    if (t.isNotEmpty()) els.add(El(t, box))
                }
        d.elements = els.map { it.text }
        if (els.isEmpty()) { d.stop = "ML Kit fant ingen tekst i bildet"; return null }

        val rows = groupIntoRows(els)
        d.rowCount = rows.size

        // Løpenummer + poeng, i radrekkefølge ovenfra og ned.
        val numbered = ArrayList<Pair<Int, Pair<Double, Rect>>>()
        for (row in rows) {
            for (i in row.indices) {
                val el = row[i]
                // Raden kan vaere lest som ett element («1 8.4») eller som to.
                val merged = pairRe.find(el.text)
                if (merged != null) {
                    val v = num(merged.groupValues[2])
                    if (v in 0.0..10.9)
                        numbered.add(merged.groupValues[1].toInt() to (v to el.box))
                    continue
                }
                if (!indexRe.matches(el.text)) continue
                val next = row.getOrNull(i + 1) ?: continue
                if (!scoreRe.matches(next.text)) continue
                val v = num(next.text)
                if (v !in 0.0..10.9) continue
                numbered.add(el.text.toInt() to (v to next.box))
            }
        }

        // Kjeden må begynne på 1 og gå uten hull. Det er dét som gjør lista til
        // en liste, og det er dét snittraden og streiftallene ikke har.
        d.numbered = numbered.map { it.first to it.second.first }
        val run = ArrayList<Pair<Double, Rect>>()
        for ((idx, value) in numbered) {
            if (idx == run.size + 1) run.add(value) else if (idx == 1) {
                run.clear(); run.add(value)
            }
        }
        d.chain = run.map { it.first }
        if (run.isEmpty()) {
            // TOM SKIVE (issue #27). «SUM 0» uten én eneste nummerert rad er
            // ikke en mislykket avlesning - det er apparatets eget svar paa at
            // det ikke ligger skudd i skiva, og den ENESTE avlesningen som kan
            // bekrefte en bomserie.
            //
            // Kravet er at det ikke ble funnet noen nummerert rad i det hele
            // tatt. Fant vi nummererte par uten kjede fra 1, er det en
            // feillesning, og en feillesning skal ikke kunne bli til «tom
            // skive» bare fordi SUM-feltet tilfeldigvis leste 0.
            val sumHere = readSum(rows)
            if (numbered.isEmpty() && sumHere == 0) {
                d.sum = 0
                return Reading(emptyList(), 0)
            }
            d.stop = if (numbered.isEmpty())
                "ingen rader med loepenummer + poeng" +
                    (if (sumHere == null) ", og ingen SUM-verdi" else " (SUM=$sumHere)")
            else "fant nummererte par, men ingen kjede som begynner paa 1"
            return null
        }
        if (run.size > SeriesRecord.MAX_SHOTS) {
            Log.i(TAG, "leste ${run.size} nummererte poeng, over MAX_SHOTS")
            d.stop = "kjeden er ${run.size} lang, over MAX_SHOTS (${SeriesRecord.MAX_SHOTS})"
            return null
        }
        // Poengene skal stå i én kolonne. Uten denne sjekken kunne et nummerert
        // oppsett andre steder i bildet (en meny, en prisliste) blitt lest som
        // en serie.
        if (!sameColumn(run.map { it.second })) {
            Log.i(TAG, "de nummererte tallene staar ikke i én kolonne")
            d.stop = "de ${run.size} tallene staar ikke i én loddrett kolonne"
            return null
        }
        val sum = readSum(rows)
        d.sum = sum
        return Reading(run.map { it.first }, sum)
    }

    /**
     * Grupper elementene i rader. To elementer hører til samme rad når
     * midtlinjene deres ligger nærmere hverandre enn en halv tegnhøyde —
     * tabellen har god luft mellom radene, og det er derfor et romslig mål.
     */
    private fun groupIntoRows(els: List<El>): List<List<El>> {
        val medianHeight = els.map { it.box.height() }.sorted()[els.size / 2]
        val tol = (medianHeight * 0.6).toInt().coerceAtLeast(1)
        val sorted = els.sortedBy { it.box.centerY() }
        val rows = ArrayList<MutableList<El>>()
        for (el in sorted) {
            val row = rows.lastOrNull()
            if (row != null && abs(el.box.centerY() - row.last().box.centerY()) <= tol)
                row.add(el)
            else rows.add(mutableListOf(el))
        }
        return rows.map { it.sortedBy { e -> e.box.left } }
    }

    /** Ligger boksene i samme loddrette kolonne? */
    private fun sameColumn(boxes: List<Rect>): Boolean {
        if (boxes.size < 2) return true
        val centers = boxes.map { it.centerX() }
        val median = centers.sorted()[centers.size / 2]
        val width = boxes.map { it.width() }.sorted()[boxes.size / 2]
        return centers.all { abs(it - median) <= width }
    }

    /** `SUM`-feltet: ordet «SUM» og tallet til høyre for det på samme rad. */
    private fun readSum(rows: List<List<El>>): Int? {
        for (row in rows) {
            for ((i, el) in row.withIndex()) {
                if (!el.text.equals("SUM", ignoreCase = true)) continue
                val v = row.getOrNull(i + 1)?.text ?: continue
                if (totalRe.matches(v)) return v.toInt()
            }
        }
        return null
    }

    private fun num(s: String) = s.replace(',', '.').toDouble()

    private fun compare(detected: List<Double>, ocr: List<Double>): Result {
        // VAKT, ikke en gren med et formaal: den tomme avlesningen avgjoeres i
        // [evaluate], som er det eneste stedet `SUM` finnes og dermed det eneste
        // stedet «skiva er tom» kan skilles fra «fant ingenting». Kommer en ny
        // kaller hit med en tom liste, har den ikke gjort det skillet.
        if (ocr.isEmpty()) return Result.Inconclusive
        // Ulikt antall er ikke "kunne ikke sammenlignes": det ER et avvik, og
        // retningen forteller hvilken av de to feilene det er. Antallet er fra
        // v0.38 lest som en egen opplysning - loepenumrene i tabellen - og ikke
        // utledet av hvor mange tall som tilfeldigvis ble funnet.
        if (ocr.size != detected.size) return Result.CountMismatch(ocr, detected.size)
        // SAMMENLIGNINGEN sorterer (settene skal matche uansett rekkefølge), men
        // `ocr` returneres UROERT — visningen skal vise skjermrekkefølgen.
        val d = detected.sorted()
        val o = ocr.sorted()
        val maxDiff = d.indices.maxOf { abs(d[it] - o[it]) }
        return if (maxDiff <= THRESHOLD) Result.Match(ocr, maxDiff)
        else Result.Mismatch(ocr)
    }
}
