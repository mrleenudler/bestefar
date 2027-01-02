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
        if (detected.isEmpty()) { onDone(Result.Inconclusive); return }
        recognizer.process(InputImage.fromBitmap(bitmap, rotationDegrees))
            .addOnSuccessListener { text -> onDone(evaluate(text, detected)) }
            .addOnFailureListener { onDone(Result.Inconclusive) }
    }

    /** Ett element i teksten: ordet og boksen det ble lest i. */
    private class El(val text: String, val box: Rect)

    /**
     * Det vi faktisk fikk lest av tabellen. [sum] er `SUM`-feltet når det ble
     * funnet, ellers null — zoomvisningene har ikke alltid tabellen med.
     */
    private class Reading(val scores: List<Double>, val sum: Int?)

    private fun evaluate(text: Text, detected: List<Double>): Result {
        val reading = readScoreList(text)
        if (reading == null) {
            Log.i(TAG, "fant ingen poengliste med loepenummer - ingen mening")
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
                return Result.Inconclusive
            }
        }
        return compare(detected, reading.scores)
    }

    /**
     * Finn poenglista: radene med løpenummer 1, 2, 3 … og ett poeng hver.
     *
     * Returnerer null når strukturen ikke finnes — da er det ingen poengliste i
     * bildet, uansett hvor mange tall det måtte inneholde.
     */
    private fun readScoreList(text: Text): Reading? {
        val els = ArrayList<El>()
        for (block in text.textBlocks)
            for (line in block.lines)
                for (e in line.elements) {
                    val box = e.boundingBox ?: continue
                    val t = e.text.trim()
                    if (t.isNotEmpty()) els.add(El(t, box))
                }
        if (els.isEmpty()) return null

        val rows = groupIntoRows(els)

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
        val run = ArrayList<Pair<Double, Rect>>()
        for ((idx, value) in numbered) {
            if (idx == run.size + 1) run.add(value) else if (idx == 1) {
                run.clear(); run.add(value)
            }
        }
        if (run.isEmpty()) return null
        if (run.size > SeriesRecord.MAX_SHOTS) {
            Log.i(TAG, "leste ${run.size} nummererte poeng, over MAX_SHOTS")
            return null
        }
        // Poengene skal stå i én kolonne. Uten denne sjekken kunne et nummerert
        // oppsett andre steder i bildet (en meny, en prisliste) blitt lest som
        // en serie.
        if (!sameColumn(run.map { it.second })) {
            Log.i(TAG, "de nummererte tallene staar ikke i én kolonne")
            return null
        }
        return Reading(run.map { it.first }, readSum(rows))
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
        // Fant vi ingen tall, har vi ingen fasit i det hele tatt.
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
