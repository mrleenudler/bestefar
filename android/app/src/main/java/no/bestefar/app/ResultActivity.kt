package no.bestefar.app

import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Bundle
import android.view.Gravity
import android.view.ViewGroup
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import com.google.android.material.button.MaterialButton
import java.io.File
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Resultatkort (musingsUI): skive med treffene markert, poenglista til høyre og
 * «Ikke lagre» / «OK» under. Runde 4: OCR-finpussing av poeng, innskytingssjekk
 * på sesongens første serie, varsel om identiske serier. Runde 10: blyanten er
 * fjernet — OCR har overtatt korreksjonsrollen, og feiler analysen ber vi heller
 * om et nytt bilde.
 */
class ResultActivity : AppCompatActivity() {

    companion object {
        const val EXTRA_STATUS = "status"
        const val EXTRA_SUM_DEC = "sum_dec"
        const val EXTRA_SUM_INT = "sum_int"
        const val EXTRA_N_HITS = "n_hits"
        const val EXTRA_CONFIDENCE = "confidence"
        const val EXTRA_DECIMALS = "decimals"
        const val EXTRA_INTEGERS = "integers"
        const val EXTRA_RREL = "r_rel"
        const val EXTRA_THETA = "theta"
        /**
         * Treffpunktene i piksler, i det ROTERTE bildets koordinatsystem — de
         * samme pikslene kjernen analyserte. [EXTRA_IMG_W]/[EXTRA_IMG_H] er
         * maalene de gjelder for; bekreftelsesskjermen dekoder fotoet
         * nedskalert og maa skalere dem ned i samme forhold.
         */
        const val EXTRA_XPX = "x_px"
        const val EXTRA_YPX = "y_px"
        const val EXTRA_IMG_W = "img_w"
        const val EXTRA_IMG_H = "img_h"
        /**
         * Port-sammendraget for scanen som ledet hit (`gate_summary`,
         * `backend/KONTRAKT.md` §3). Foelger donasjonen; vises aldri.
         */
        const val EXTRA_GATE_SUMMARY = "gate_summary"
        const val EXTRA_IMAGE_PATH = "image_path"
        /**
         * Rotasjonen (0/90/180/270) som goer [EXTRA_IMAGE_PATH] opprett. Fila
         * er kameraets originalbytes, altsaa i sensororientering — kjernen fikk
         * de samme pikslene rotert. Se `CaptureActivity`.
         */
        const val EXTRA_ROTATION = "rotation"
        /**
         * Bildet ble tatt fordi auto-capture-tidsgrensen loep ut, ikke fordi
         * gatingen slapp det gjennom (`CaptureActivity.CAPTURE_TIMEOUT_MS`).
         * Endrer ingenting i visningen — brukeren skal ikke se forskjell — men
         * merker donasjonen, se [queueDevImage].
         */
        const val EXTRA_TIMED_OUT = "timed_out"
        const val EXTRA_GALLERY_URI = "gallery_uri"
        /** «8. mars 2026    08:38» — god luft mellom dato og tid (musingsUI r7). */
        val DATE_TIME_FMT: java.time.format.DateTimeFormatter =
            java.time.format.DateTimeFormatter.ofPattern("d. MMMM yyyy    HH:mm",
                java.util.Locale("no"))
        /**
         * Maks avstand mellom to treffpunkter for at de skal regnes som «samme
         * treff» ved duplikatsjekk (musingsUI runde 10). rRel er oppgitt i
         * RINGSTEG, og ett ringsteg = ett poeng, så 0,1 her = 0,1 poeng.
         */
        const val SAME_HIT_POINTS = 0.1

        /**
         * Lengste side paa fotoet i bekreftelsesskjermen. Originalen er
         * 4080x3060; en full ARGB-bitmap av den er ~50 MB, og skjermen er
         * mindre enn 1200 px uansett.
         */
        private const val MAX_PHOTO_PX = 1200

        /**
         * Markoerens radius i RINGSTEG (issue #23). Et skuddhull paa 6,5 mm har
         * radius 0,325 cm, og ett ringsteg er `Stats.RING_STEP_CM` = 2,5 cm:
         * 0,325 / 2,5 = 0,13.
         *
         * **Arver AAP-U2.** `RING_STEP_CM` er plassholder, og dette er foerste
         * gang den verdien slaar ut i noe brukeren SER. Er ringsteget feil, blir
         * markoeren feil i samme forhold — men fortsatt i riktig
         * stoerrelsesorden, og uansett langt naermere apparatet enn de 1,8 % av
         * bildebredden som sto her foer.
         */
        private const val MARK_RING_STEPS = 0.13

        /**
         * Minste avstand i ringsteg mellom to treff paa én akse foer forholdet
         * deres brukes som maalestokk. To treff rett over hverandre sier
         * ingenting om x-skalaen, og en nevner nær null gir et vilt utslag.
         */
        private const val MIN_UNIT_SEPARATION = 0.2
    }

    private lateinit var store: Store
    private lateinit var content: LinearLayout
    private var record: SeriesRecord? = null
    private var saved = false
    private var imagePath: String? = null
    /** Rotasjon som goer [imagePath] opprett; se [EXTRA_ROTATION]. */
    private var imageRotation = 0
    /** Se [EXTRA_TIMED_OUT]. Kun til donasjonen, aldri til visningen. */
    private var timedOut = false
    private var galleryUri: Uri? = null
    /** Kjernens interim-konfidens; følger med opplastingen (backend_spec §6). */
    private var confidence = 0.0
    /**
     * Poengene CV-KJERNEN leverte, tatt vare på før OCR eventuelt overskriver
     * dem i `record.shots`. Uten dette ville en donasjon merket «ocr_match»
     * inneholde OCR-poengene i begge felt — altså null informasjon om hva
     * kjernen faktisk så.
     */
    private var detectedScores: List<Double> = emptyList()
    /** OCR-poeng i SKJERMREKKEFØLGE (musingsUI runde 10). Null = ingen OCR. */
    private var ocrScores: List<Double>? = null
    /** Falsk når OCR og de detekterte treffene er uenige (> 0.2). */
    private var ocrAgrees = true
    /**
     * Retningen paa et ANTALLS-avvik, eller null naar antallene stemmer (og ved
     * et rent verdiavvik). True = flere detekterte treff enn poeng paa skjermen
     * (over-deteksjon), false = faerre (skjulte treff). Se
     * [OcrVerifier.Result.CountMismatch].
     */
    private var overDetected: Boolean? = null

    /** Treffpunktene i bildepiksler + maalene de gjelder for. Se [EXTRA_XPX]. */
    private var hitsPx: List<Pair<Double, Double>> = emptyList()
    private var imgW = 0
    private var imgH = 0
    /**
     * Treffenes polarkoordinater slik kjernen ga dem, i samme rekkefoelge som
     * [hitsPx]. Brukes bare til aa regne ut hvor mange piksler ett ringsteg er
     * paa fotoet (issue #23) — ikke til visning.
     */
    /**
     * Ble OCR kjoert for DENNE serien? [OcrVerifier.last] overlever fra forrige
     * avlesning, og en diagnoseblokk fra et tidligere bilde ville vaert verre
     * enn ingen (issue #25).
     */
    private var ocrRan = false
    private var hitRRel: DoubleArray = DoubleArray(0)
    private var hitTheta: DoubleArray = DoubleArray(0)
    /** Se [EXTRA_GATE_SUMMARY]. Kun til donasjonen. */
    private var gateSummary: String? = null
    /**
     * Brukerens valg paa bekreftelsesskjermen. Starter paa det brukeren
     * allerede har sagt om bildedeling — er delingen av, er den av her ogsaa,
     * og da er dette et eksplisitt ja for akkurat dette bildet.
     */
    private var sendToFail = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        store = Store.get(this)
        content = Ui.col(this)
        val scroller = Ui.scroll(this, content)
        Ui.applyInsets(scroller)
        setContentView(scroller)
        imagePath = intent.getStringExtra(EXTRA_IMAGE_PATH)
        imageRotation = intent.getIntExtra(EXTRA_ROTATION, 0)
        timedOut = intent.getBooleanExtra(EXTRA_TIMED_OUT, false)
        galleryUri = intent.getStringExtra(EXTRA_GALLERY_URI)?.let { Uri.parse(it) }
        confidence = intent.getDoubleExtra(EXTRA_CONFIDENCE, 0.0)
        gateSummary = intent.getStringExtra(EXTRA_GATE_SUMMARY)
        imgW = intent.getIntExtra(EXTRA_IMG_W, 0)
        imgH = intent.getIntExtra(EXTRA_IMG_H, 0)
        val xs = intent.getDoubleArrayExtra(EXTRA_XPX)
        val ys = intent.getDoubleArrayExtra(EXTRA_YPX)
        if (xs != null && ys != null && xs.size == ys.size)
            hitsPx = xs.indices.map { xs[it] to ys[it] }
        sendToFail = store.shareDevImagesActive

        val status = intent.getIntExtra(EXTRA_STATUS, BestefarCore.ERROR_INTERNAL)
        if (status != BestefarCore.OK) {
            renderRejected(status)
            return
        }

        savedInstanceState?.getString("recordId")?.let { id ->
            record = store.allSeries().firstOrNull { it.id == id }
            if (record != null) { saved = true; render(); return }
        }

        val decimals = intent.getDoubleArrayExtra(EXTRA_DECIMALS) ?: doubleArrayOf()
        val integers = intent.getIntArrayExtra(EXTRA_INTEGERS)
            ?: decimals.map { it.toInt() }.toIntArray()
        val rrel = intent.getDoubleArrayExtra(EXTRA_RREL) ?: DoubleArray(decimals.size)
        val theta = intent.getDoubleArrayExtra(EXTRA_THETA) ?: DoubleArray(decimals.size)
        // Tas vare på slik kjernen ga dem, i samme rekkefølge som [hitsPx].
        // `record.shots` sorteres og kan byttes ut av OCR, så den kan ikke
        // brukes som målestokk for tegningen (issue #23).
        hitRRel = rrel; hitTheta = theta
        val shots = decimals.indices.map {
            Shot(decimals[it], integers[it], rrel[it], theta[it])
        }
        detectedScores = decimals.toList()

        // «Vil du lagre skjermbildet i bildearkivet?» etter FØRSTE (vellykkede)
        // scan (musingsUI runde 10) — før stillingsvalget, så spørsmålet ikke
        // kommer midt i lagringsflyten.
        askGallerySave {
            resolvePosition { pos, mod ->
                val w = store.selectedWeapon()
                record = SeriesRecord(
                    id = Store.newId(),
                    ts = System.currentTimeMillis(),
                    weaponId = w?.id,
                    ammoName = w?.ammoName ?: "",
                    distanceM = store.distanceM,
                    position = pos,
                    modifier = mod,
                    shots = shots,
                )
                // Innskytingssjekk før OCR/visning (kan forkaste serien)
                sightInCheck { runOcrThenRender() }
            }
        }
    }

    // ---------- Lagring av scan i bildearkivet (musingsUI runde 10) ----------

    /**
     * Spør én gang — etter første scan — om skjermbildet skal ligge i brukerens
     * bildearkiv, og forklar hvor valget kan endres. Svarer man «Nei» slettes
     * også bildet fra denne scanen, siden CaptureActivity lagrer først og spør
     * etterpå (bildet er det mest verdifulle vi har hvis analysen bommer).
     */
    private fun askGallerySave(onDone: () -> Unit) {
        if (store.saveScansAsked) { onDone(); return }
        store.saveScansAsked = true
        // Tre valg (musingsUI runde 12) i en liste framfor tre knapperader:
        // knapperekkefølgen i AlertDialog er nøytral–negativ–positiv, som ikke
        // er lesbar når valgene er likestilte.
        val labels = arrayOf<CharSequence>(
            getString(R.string.gallery_save_never),
            getString(R.string.gallery_save_all),
            getString(R.string.gallery_save_best))
        AlertDialog.Builder(this)
            .setMessage(R.string.gallery_save_ask)
            .setItems(labels) { _, which ->
                store.saveScansMode = when (which) {
                    0 -> Store.GallerySave.ALDRI
                    1 -> Store.GallerySave.ALLE
                    else -> Store.GallerySave.BESTE
                }
                // «Nei» skal også fjerne bildet fra DENNE scanen —
                // CaptureActivity lagrer først og spør etterpå.
                if (store.saveScansMode == Store.GallerySave.ALDRI) deleteGalleryImage()
                galleryInfo(onDone)
            }
            .setCancelable(false)
            .show()
    }

    /**
     * «De beste» kan først avgjøres her: poengene finnes ikke ved fangst.
     * Kvalifiserer serien ikke, fjernes bildet igjen fra bildearkivet.
     */
    private fun pruneGalleryImage(r: SeriesRecord) {
        if (store.saveScansMode != Store.GallerySave.BESTE) return
        if (!store.isTopSeries(r)) deleteGalleryImage()
    }

    /**
     * «Du kan endre dette valget i Avanserte innstillinger» — med equalizer-
     * ikonet ved siden av (musingsUI runde 12), og ikonet tar deg dit. En
     * beskjed om hvor et valg bor, uten en vei dit, er bare en oppfordring til
     * å lete selv.
     */
    private fun galleryInfo(onDone: () -> Unit) {
        val row = Ui.row(this).apply {
            val p = Ui.dp(this@ResultActivity, 24)
            setPadding(p, p, p, 0)
        }
        row.addView(Ui.advancedIcon(this))
        row.addView(TextView(this).apply {
            text = getString(R.string.gallery_save_info)
            textSize = 16f
            layoutParams = LinearLayout.LayoutParams(0,
                ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                marginStart = Ui.dp(this@ResultActivity, 12)
            }
        })
        AlertDialog.Builder(this)
            .setView(row)
            .setPositiveButton(R.string.ok) { _, _ -> onDone() }
            .setOnCancelListener { onDone() }
            .show()
    }

    private fun deleteGalleryImage() {
        val uri = galleryUri ?: return
        try { contentResolver.delete(uri, null, null) } catch (_: Exception) { }
        galleryUri = null
    }

    /** Stilling velges alltid etter scan nå (musingsUI runde 4). */
    private fun resolvePosition(onDone: (Position, PosModifier) -> Unit) {
        Dialogs.positionSheet(this, store, onDone)
    }

    // ---------- Innskyting (musingsUI runde 4) ----------

    private fun sightInCheck(proceed: () -> Unit) {
        val r = record ?: return proceed()
        val shots = r.shots
        if (!Stats.looksMiscalibrated(shots)) return proceed()

        val prior = store.seasonSeriesForWeapon(r.weaponId)
        val today = store.seriesToday().filter { it.weaponId == r.weaponId }

        when {
            // Sesongens (og våpenets) aller første serie
            prior.isEmpty() -> AlertDialog.Builder(this)
                .setTitle(R.string.sightin_title)
                .setMessage(R.string.sightin_body)
                .setPositiveButton(R.string.yes) { _, _ ->
                    Toast.makeText(this, R.string.sightin_registered, Toast.LENGTH_SHORT).show()
                    proceed()
                }
                .setNegativeButton(R.string.no) { _, _ ->
                    Toast.makeText(this, R.string.sightin_discarded, Toast.LENGTH_SHORT).show()
                    finish()
                }
                .setCancelable(false)
                .show()

            // Dagens to første serier med omtrent samme bias
            today.size == 1 && Stats.looksMiscalibrated(today[0].shots) &&
                Stats.similarBias(shots, today[0].shots) -> AlertDialog.Builder(this)
                .setTitle(R.string.sightin_title)
                .setMessage(R.string.sightin_body)
                .setPositiveButton(R.string.yes) { _, _ -> proceed() }
                .setNegativeButton(R.string.no) { _, _ -> askSaveLastTwo(today[0]) { proceed() } }
                .setCancelable(false)
                .show()

            else -> proceed()
        }
    }

    private fun askSaveLastTwo(firstToday: SeriesRecord, proceed: () -> Unit) {
        // Advarselsikon (musingsUI runde 12): «Ikke lagre» her sletter også
        // dagens FØRSTE serie, ikke bare denne. Runde 13: det står nå i
        // teksten også — ikonet alene fortalte ikke HVA som forsvinner.
        Ui.warningDialog(this)
            .setTitle(R.string.sightin_savetwo_title)
            .setMessage(R.string.sightin_savetwo_body)
            .setPositiveButton(R.string.sightin_save_anyway) { _, _ -> proceed() }
            .setNegativeButton(R.string.sightin_dont_save) { _, _ ->
                // Forkast begge: slett dagens første og ikke lagre denne
                store.deleteSeries(listOf(firstToday.id))
                Toast.makeText(this, R.string.sightin_discarded, Toast.LENGTH_SHORT).show()
                finish()
            }
            .setCancelable(false)
            .show()
    }

    // ---------- OCR-finpussing (musingsUI runde 4) ----------

    private fun runOcrThenRender() {
        val r = record ?: return
        val path = imagePath
        val bmp = if (path != null && File(path).exists())
            try { BitmapFactory.decodeFile(path) } catch (_: Exception) { null } else null
        if (bmp == null) { renderOrConfirm(); return }

        OcrVerifier.verify(bmp, imageRotation, r.shots.map { it.decimal }) { result ->
            ocrRan = true
            when (result) {
                is OcrVerifier.Result.Match -> {
                    // Sømløs oppdatering til OCR-poengene (sortert mapping)
                    ocrScores = result.scores; ocrAgrees = true
                    applyScores(result.scores)
                    if (store.shareDevImagesActive)
                        queueDevImage(r, Sync.TAG_OCR_MATCH)
                    renderOrConfirm()
                }
                is OcrVerifier.Result.Mismatch -> {
                    ocrScores = result.scores; ocrAgrees = false
                    renderConfirm()
                    addOcrDiagnostics()
                }
                is OcrVerifier.Result.CountMismatch -> {
                    // Ulikt antall er ogsaa uenighet: poenglista til venstre og
                    // treffene til hoeyre kan ikke begge stemme. Retningen
                    // avgjoer bare hva vi kan tilby aa gjoere med det.
                    ocrScores = result.scores; ocrAgrees = false
                    overDetected = result.overDetected
                    renderConfirm()
                    addOcrDiagnostics()
                }
                OcrVerifier.Result.Inconclusive -> renderOrConfirm()
            }
        }
    }

    /**
     * Et bilde tatt paa tidsgrensen skal ALDRI vises som en vanlig sum (T1a,
     * feltrapporten 2026-12-29 §3). Gatingen nektet aa knipse i aatte sekunder,
     * og det den nektet er nettopp «dette ser ikke ut som en skive jeg kan
     * score» — 13:39:04 ga 6 treff og 52 poeng paa en skive apparatet selv viste
     * som tom. At OCR tilfeldigvis er enig endrer ikke hvordan bildet ble til.
     */
    private fun renderOrConfirm() {
        if (timedOut) renderConfirm() else render()
        addOcrDiagnostics()
    }

    /**
     * Hva OCR faktisk leste — kun i testmodus (issue #25).
     *
     * **Hvorfor dette er et målepunkt og ikke en feilmelding:**
     * [OcrVerifier.Result.Inconclusive] er ett svar på seks ulike grunner, og
     * fra utsiden ser «fant ingen poengliste» likt ut som «fant lista, men
     * SUM stemte ikke». Eier meldte 2027-01-02 at OCR ikke så ut til å lese
     * lista i det hele tatt; uten denne blokka kan ikke årsaken skilles fra
     * symptomet, og neste runde ville vært gjetting.
     *
     * Legges nederst på skjermen som er tegnet, slik at den ikke flytter på noe
     * brukeren skal se. Den er usynlig uten både [DevTools.ENABLED] og
     * `testMode`.
     */
    private fun addOcrDiagnostics() {
        if (!DevTools.ENABLED || !store.testMode) return
        content.addView(Ui.vspace(this, 12))
        if (!ocrRan) {
            // «Ingen blokk» ville vaert tvetydig: leste OCR ingenting, eller ble
            // den aldri kjoert? Det skal staa.
            content.addView(Ui.hint(this,
                "OCR ble ikke kjoert for denne serien (ingen bildefil aa lese)."))
            return
        }
        val d = OcrVerifier.last ?: return
        content.addView(Ui.hint(this, d.describe()))
    }

    /**
     * Erstatt poengene med et nytt sett (OCR-poengene), og behold posisjonen
     * til hvert treff. Hvert poeng tar det naermeste ubrukte treffet - for like
     * lange lister er det den samme rangparingen som foer.
     *
     * ULIKT ANTALL er ikke en feil her, det er hele poenget:
     *
     * - Er det FLERE treff enn poeng, blir de overtallige treffene staaende
     *   igjen uparet, og de foelger IKKE med videre. Det er den eneste
     *   behandlingen som er aerlig: skjermen sier at skuddet ikke finnes.
     * - Er det FAERRE, er skuddet skjult i et annet hull. Poenget lagres med
     *   [Shot.NO_POSITION] - summen blir riktig, og geometrien later ikke som
     *   den vet hvor skuddet traff.
     */
    private fun applyScores(scores: List<Double>) {
        val r = record ?: return
        val free = r.shots.toMutableList()
        r.shots = scores.sorted().map { v ->
            val integer = floor(v).toInt().coerceIn(0, 10)
            val nearest = free.minByOrNull { abs(it.decimal - v) }
            if (nearest == null) Shot(v, integer, Shot.NO_POSITION, 0.0)
            else {
                free.remove(nearest)
                nearest.copy(decimal = v, integer = integer)
            }
        }
    }

    /**
     * Køer fullskala-bilde + poeng for opplasting til `/v1/failed-analyses`
     * (backend_spec §6). Selve sendingen er [Sync] sitt ansvar og skjer når
     * nettet tillater det — her skal ingenting kunne blokkere lagringsflyten.
     */
    private fun queueDevImage(r: SeriesRecord, tag: String) {
        Sync.queueAndSend(this, r.id, tag, BestefarCore.OK, confidence,
            detected = detectedScores.ifEmpty { r.shots.map { it.decimal } },
            ocr = ocrScores, imagePath = imagePath, timedOut = timedOut,
            gateSummary = gateSummary) { fate -> Sync.pendingFate = fate }
    }

    /**
     * Analysen forkastet bildet (musingsUI runde 10). Vi trenger ikke noe nytt
     * signal fra CV-kjernen: status != OK ER kvalitetsportens «dette kan jeg ikke
     * score»-svar, så her anbefaler vi rett og slett et nytt bilde.
     */
    private fun renderRejected(status: Int) {
        content.removeAllViews()
        content.addView(Ui.title(this, getString(R.string.app_name)))
        content.addView(Ui.body(this, getString(R.string.rescan_body)))
        content.addView(Ui.hint(this, getString(R.string.result_rejected, status)))
        // To valg, og bare to (eiers bestilling 2026-12-31). Et avvist bilde er
        // det mest verdifulle vi kan faa til kalibrering av kjernen (§6), saa
        // sendingen er den uthevede knappen — men den er et EKSPLISITT samtykke
        // for akkurat dette bildet, uavhengig av den generelle
        // bildedelings-innstillingen.
        val btnRow = Ui.row(this)
        btnRow.addView(MaterialButton(this, null,
            com.google.android.material.R.attr.borderlessButtonStyle).apply {
            text = getString(R.string.discard)
            setOnClickListener { finish() }
        })
        btnRow.addView(android.widget.Space(this), LinearLayout.LayoutParams(0, 1, 1f))
        if (imagePath != null) {
            btnRow.addView(MaterialButton(this).apply {
                text = getString(R.string.result_send_fail)
                setOnClickListener {
                    isEnabled = false
                    Sync.queueAndSend(this@ResultActivity, Store.newId(),
                        Sync.TAG_REJECTED, status, confidence,
                        detected = emptyList(), ocr = null, imagePath = imagePath,
                        timedOut = timedOut, gateSummary = gateSummary) { fate ->
                        Sync.pendingFate = fate
                    }
                    goHome()
                }
            })
        }
        content.addView(btnRow, Ui.matchWrap(12, this))
    }

    /**
     * Flere treff enn en serie kan ha skudd, uten OCR-fasit aa korrigere mot.
     * Over-deteksjon er meldt fra felt (backend_spec paragraf 8): doble merker
     * og mistenkt kamerabevegelse. Serien kan ikke reddes her - vi vet at minst
     * ett merke ikke er et skudd, men ikke hvilket, og en liste vi vet er feil
     * skal ikke kunne lagres som en serie. Bildet er derimot nettopp det
     * kjernen trenger for aa laere aa deduplisere, saa det tilbys sendt.
     */
    private fun renderTooManyHits(n: Int) {
        content.removeAllViews()
        content.addView(Ui.title(this, getString(R.string.app_name)))
        content.addView(Ui.body(this,
            getString(R.string.too_many_hits_body, n, SeriesRecord.MAX_SHOTS)))
        content.addView(Ui.hint(this, getString(R.string.too_many_hits_hint)))
        val r = record
        val btnRow = Ui.row(this)
        btnRow.addView(MaterialButton(this, null,
            com.google.android.material.R.attr.borderlessButtonStyle).apply {
            text = getString(R.string.discard)
            setOnClickListener { finish() }
        })
        btnRow.addView(android.widget.Space(this), LinearLayout.LayoutParams(0, 1, 1f))
        if (imagePath != null && r != null) {
            btnRow.addView(MaterialButton(this).apply {
                text = getString(R.string.result_send_fail)
                setOnClickListener {
                    isEnabled = false
                    // Taggen er `rejected` fordi serien BLE avvist, men
                    // status_code er OK: kjernen var fornoeyd, det var
                    // klienten som sa nei. De to feltene sammen skiller de to
                    // avvisningene fra hverandre (android/KONTRAKT.md par. 2).
                    queueDevImage(r, Sync.TAG_REJECTED)
                    goHome()
                }
            })
        }
        content.addView(btnRow, Ui.matchWrap(12, this))
    }

    private fun render() {
        val r = record ?: return

        // OEVRE KONTROLL uten fasit: naar OCR ikke ga oss en poengliste, finnes
        // det ingenting aa korrigere mot - da er domenegrensa det eneste vi
        // har. Flere enn MAX_SHOTS treff er ikke en serie, uansett hvor sikker
        // kjernen er, og aa vise dem stigende som foer gjoer feilen usynlig.
        // (Er OCR-lista der, er antallsavviket allerede fanget som
        // CountMismatch, og den veien kan brukeren faktisk redde serien.)
        if (ocrScores == null && r.shots.size > SeriesRecord.MAX_SHOTS) {
            renderTooManyHits(r.shots.size)
            return
        }

        content.removeAllViews()

        val mainRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        mainRow.addView(TargetView(this).apply {
            hits = r.shots
            layoutParams = LinearLayout.LayoutParams(0,
                Ui.dp(this@ResultActivity, 300), 1f)
        })
        // Poenglista: OCR-poengene tar presedens og står i SKJERMREKKEFØLGE
        // (musingsUI runde 10). Uten OCR viser vi som før de detekterte i
        // stigende rekkefølge. Blyanten er fjernet — den blokkerte plassen til
        // høyre, og OCR har overtatt rollen som korreksjon.
        val shown = ocrScores ?: r.shots.map { it.decimal }.sorted()
        mainRow.addView(pointsColumn(getString(R.string.result_points_label), shown, 19f))
        content.addView(mainRow)

        // «Poeng:» foran totalen (musingsUI runde 7). Totalen følger det som
        // faktisk vises, slik at OCR-poengene og summen ikke spriker.
        val sumDec = shown.sum()
        val sumInt = shown.sumOf { floor(it).toInt().coerceIn(0, 10) }
        content.addView(TextView(this).apply {
            text = getString(R.string.result_points_prefix, sumInt, sumDec)
            textSize = 28f
        })
        // Dato + tid med god luft mellom (musingsUI runde 7)
        content.addView(Ui.body(this,
            java.time.Instant.ofEpochMilli(r.ts).atZone(java.time.ZoneId.systemDefault())
                .format(DATE_TIME_FMT)))
        val w = store.weapons().firstOrNull { it.id == r.weaponId }
        // «Sittende med anlegg» / «... med reim» (musingsUI runde 6)
        val modText = when (r.modifier) {
            PosModifier.ANLEGG -> " med anlegg"
            PosModifier.REIM -> " med reim"
            else -> ""
        }
        content.addView(Ui.hint(this,
            "${r.position.label}$modText · ${r.distanceM} m · " + (w?.shownName ?: "—")))

        // Mitt gjennomsnitt for denne stillingen: brutt ned på stilling (ikke
        // avstand/hjelpemiddel), sesong + totalt, oppdateres løpende (runde 8).
        addAvgBlock(r)

        // Uenighet gaar ikke lenger hit: den har egen bekreftelsesskjerm
        // ([renderConfirm]), der bildet og begge poenglistene staar side om
        // side. Her er vi naar kjernen og skjermen er enige, eller naar OCR
        // ikke hadde noen mening.
        val btnRow = Ui.row(this)
        btnRow.addView(MaterialButton(this, null,
            com.google.android.material.R.attr.borderlessButtonStyle).apply {
            text = getString(R.string.result_discard)
            setOnClickListener { finish() }
        })
        btnRow.addView(android.widget.Space(this),
            LinearLayout.LayoutParams(0, 1, 1f))
        btnRow.addView(MaterialButton(this).apply {
            text = getString(R.string.ok)
            minWidth = Ui.dp(this@ResultActivity, 120)
            setOnClickListener { saveAndFinish() }
        })
        content.addView(btnRow, Ui.matchWrap(12, this))
    }

    /**
     * Poengkolonne med overskrift; verdiene vises i den rekkefølgen de kommer
     * (musingsUI runde 10 — OCR-poengene skal IKKE sorteres på verdi).
     */
    private fun pointsColumn(title: String, values: List<Double>, size: Float): LinearLayout {
        val col = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            // Både «Poeng:» og verdiene ligger inntil HØYRE skjermkant
            // (musingsUI runde 12). Midtstilling (runde 9) lot lista flyte
            // mellom skiva og kanten uten noen loddrett linje å hvile mot.
            gravity = Gravity.END
            setPadding(Ui.dp(this@ResultActivity, 8), 0, 0, 0)
        }
        col.addView(TextView(this).apply {
            text = title
            // Samme størrelse som poengene under, i fet (musingsUI runde 8)
            textSize = size
            gravity = Gravity.END
            setTypeface(typeface, android.graphics.Typeface.BOLD)
        })
        values.forEach { v ->
            col.addView(TextView(this).apply {
                text = "%.1f".format(v)
                textSize = size
                gravity = Gravity.END
                minWidth = Ui.dp(this@ResultActivity, 40)
            }, LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                topMargin = Ui.dp(this@ResultActivity, 1)
            })
        }
        return col
    }

    /**
     * Én navngitt poengliste med SIN EGEN sum, slik bekreftelsesskjermen
     * stabler dem (issue #30).
     *
     * Summen hoerer til listen over seg og regnes av de samme tallene. Det er
     * hele poenget: «totalen regnes av det som vises, saa liste og sum aldri
     * spriker» (UI-spec 108-118) holder bare saa lenge hver sum har én liste
     * aa svare for.
     */
    private fun pointsList(title: String, values: List<Double>): LinearLayout {
        val col = pointsColumn(title, values, 17f)
        col.addView(TextView(this).apply {
            text = getString(R.string.result_points_prefix,
                values.sumOf { floor(it).toInt().coerceIn(0, 10) }, values.sum())
            textSize = 19f
            gravity = Gravity.END
            setTypeface(typeface, android.graphics.Typeface.BOLD)
            setPadding(0, Ui.dp(this@ResultActivity, 4), 0, 0)
        })
        return col
    }

    /**
     * «Mitt gjennomsnitt for denne stillingen» — sesong + totalt, brutt ned kun
     * på stilling (musingsUI runde 8). Tar med gjeldende serie selv om den ennå
     * ikke er lagret, så snittet stemmer med det som vises.
     */
    private fun addAvgBlock(r: SeriesRecord) {
        val samePos = store.allSeries().filter { it.position == r.position && it.id != r.id } + r
        val seasonNow = Store.seasonKey(r.ts)
        val season = samePos.filter { Store.seasonKey(it.ts) == seasonNow }
        content.addView(TextView(this).apply {
            text = getString(R.string.result_avg_pos_title)
            textSize = 15f
            setTypeface(typeface, android.graphics.Typeface.BOLD)
            setPadding(0, Ui.dp(this@ResultActivity, 8), 0, Ui.dp(this@ResultActivity, 2))
        })
        if (season.isNotEmpty())
            content.addView(Ui.body(this, getString(R.string.result_avg_season,
                season.map { it.sumDecimal }.average())))
        content.addView(Ui.body(this, getString(R.string.result_avg_total,
            samePos.map { it.sumDecimal }.average())))
    }

    // ---------- Bekreftelsesskjermen (T1a + OCR-avvik, v0.38) ----------

    /**
     * «Kontroll av treffene nødvendig».
     *
     * **Hvorfor den finnes:** tidsgrensen fra v0.29 ble bygget som en
     * MAALEORDNING — ta bildet likevel, så vi får vite om tersklene er for
     * strenge — og den har siden skrevet summer i stillhet. Felttesten
     * 2026-12-29 målte hva det koster: av ni tidsgrense-capturer på banen ga
     * fire **feil sum vist som gyldig**, verst 6 treff og 52 poeng på en skive
     * apparatet selv viste som tom. Måleverdien beholdes; det som forsvinner er
     * at tallet ser ut som en vanlig sum.
     *
     * Skjermen viser **fotoet med treffene oppå**, ikke den abstrakte skiva.
     * Det er den eneste visningen der brukeren kan se at et merke ligger på et
     * hull som ikke finnes — en ring på en tom skive er åpenbar på fotoet og
     * usynlig i en poengliste.
     */
    private fun renderConfirm() {
        val r = record ?: return
        content.removeAllViews()
        content.addView(Ui.title(this, getString(R.string.confirm_title)))
        content.addView(Ui.body(this, confirmReason(r)))

        photoWithHits()?.let {
            content.addView(it, LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, Ui.dp(this, 260)).apply {
                topMargin = Ui.dp(this@ResultActivity, 12)
            })
        }

        // OCR OEVERST, «Identifiserte treff» NEDERST — UI-spec 108-118, som
        // aldri ble endret. v0.38 satte dem side om side med appens kolonne
        // foerst; det var et spec-BRUDD, ikke en spec-endring (issue #30).
        // Rekkefoelgen BAERER presedensen: listen oeverst er den som gjelder
        // naar de to ikke er enige.
        //
        // Hver liste har sin EGEN sum rett under seg. Den felles summen v0.38
        // viste, regnet av appens treff, hoerte til noeyaktig én av listene uten
        // aa si hvilken — samme «liste og sum spriker»-felle som speccen
        // forbyr, bare flyttet ett hakk ut.
        ocrScores?.let {
            content.addView(pointsList(getString(R.string.confirm_screen_points), it),
                Ui.matchWrap(12, this))
        }
        content.addView(pointsList(getString(R.string.confirm_detected_points),
            detectedScores.ifEmpty { r.shots.map { it.decimal } }.sorted()),
            Ui.matchWrap(12, this))

        // Valget om aa sende. Starter paa bildedelings-innstillingen: har
        // brukeren allerede sagt ja til aa dele bilder, er den huket av; ellers
        // er dette et eksplisitt ja for akkurat dette bildet.
        content.addView(android.widget.CheckBox(this).apply {
            text = getString(R.string.confirm_send_fail)
            isChecked = sendToFail
            setPadding(Ui.dp(this@ResultActivity, 4), Ui.dp(this@ResultActivity, 12),
                0, Ui.dp(this@ResultActivity, 4))
            setOnCheckedChangeListener { _, on -> sendToFail = on }
        })
        content.addView(Ui.hint(this, getString(R.string.confirm_send_fail_hint)))

        // TRE valg (eiers beslutning 2027-01-02): Forkast / Bruk treffene /
        // Lagre leste poeng, i den rekkefoelgen. De staar UNDER hverandre, ikke
        // paa rad: «Lagre leste poeng» er sytten tegn, og tre knapper paa én
        // rad er noeyaktig oppsettet som ga «Appe» der strengen sa «Appens
        // poeng» (issue #21). Full bredde hver, saa ingen tekst kan klippes.
        val btns = Ui.col(this, 0)
        btns.addView(MaterialButton(this, null,
            com.google.android.material.R.attr.borderlessButtonStyle).apply {
            text = getString(R.string.discard)
            setOnClickListener {
                isEnabled = false
                // Forkastet serie: taggen beskriver hva donasjonen VISER, og
                // det er en uenighet eller en avvisning — ikke en bekreftelse.
                finishWithOptionalSend(r,
                    if (ocrScores != null) Sync.TAG_OCR_MISMATCH else Sync.TAG_REJECTED) {
                    goHome()
                }
            }
        }, Ui.matchWrap(0, this))
        btns.addView(MaterialButton(this, null,
            com.google.android.material.R.attr.materialButtonOutlinedStyle).apply {
            text = getString(R.string.confirm_use_hits)
            setOnClickListener {
                isEnabled = false
                // Egen tagg: «et menneske saa bildet og sa at tallene stemmer».
                // Den finnes ikke paa serveren ennaa (issue #19), saa elementet
                // blir staaende i koeen til den gjoer det - se Sync.WIRE_TAGS.
                finishWithOptionalSend(r, Sync.TAG_USER_CONFIRMED) { saveAndFinish() }
            }
        }, Ui.matchWrap(8, this))
        // Fylt knapp = det speccen sier gjelder naar OCR finnes. Den vises bare
        // naar det FINNES leste poeng: paa en ren tidsgrense-capture uten OCR
        // er det ingenting aa lagre, og en knapp uten innhold er verre enn
        // ingen knapp.
        ocrScores?.let { ocr ->
            btns.addView(MaterialButton(this).apply {
                text = getString(R.string.confirm_save_read)
                setOnClickListener {
                    isEnabled = false
                    // Skjermens poeng ER serien naa. Det er noeyaktig det
                    // «korrigert» betyr i serieloggen, og flagget har ligget
                    // ubrukt siden blyanten forsvant.
                    applyScores(ocr)
                    r.corrected = true
                    finishWithOptionalSend(r, Sync.TAG_OCR_MISMATCH) { saveAndFinish() }
                }
            }, Ui.matchWrap(8, this))
        }
        content.addView(btns, Ui.matchWrap(16, this))
    }

    /** Hvorfor denne skjermen kom. To uavhengige grunner, begge kan gjelde. */
    private fun confirmReason(r: SeriesRecord): String {
        val parts = ArrayList<String>()
        if (timedOut) parts.add(getString(R.string.confirm_reason_timeout))
        val ocr = ocrScores
        if (ocr != null && !ocrAgrees) parts.add(when (overDetected) {
            null -> getString(R.string.ocr_mismatch)
            true -> getString(R.string.ocr_over_detected, r.shots.size, ocr.size)
            false -> getString(R.string.ocr_hidden_hits, ocr.size, r.shots.size)
        })
        return parts.joinToString("\n\n")
    }

    /**
     * Send bildet hvis brukeren valgte det, og gaa videre uansett.
     *
     * **Sendingen blokkerer ikke utgangen.** Koeingen er et filskriv og tar
     * ingen tid; selve opplastingen skjer i bakgrunnen, og svaret kommer som en
     * melding. Paa en skytebane med daarlig dekning ville alternativet vaert en
     * skjerm som staar laast mens noen venter paa at det blir deres tur.
     */
    private fun finishWithOptionalSend(r: SeriesRecord, tag: String, after: () -> Unit) {
        // ET NEI SENDER INGENTING. Dette er den eneste veien en korrigering kan
        // naa feilanalysekanalen (se [commitAndFinish]), saa den tidlige
        // returen ER samtykkevilkaaret, ikke en optimalisering.
        if (!sendToFail) { after(); return }
        // Valget her ER samtykket for dette bildet, uavhengig av den generelle
        // delingsinnstillingen (samme regel som paa den avviste skjermen).
        // Flagget er et REGNSKAP over hva som faktisk ble sendt for denne
        // serien; sendingen under er det som gjoer jobben.
        r.sendToFailChannel = true
        queueDevImage(r, tag)
        after()
    }

    /**
     * Tilbake til hovedskjermen. Eiers bestilling 2026-12-31: «naar brukeren
     * klikker paa send bilde, gaar vi til hovedskjermen». Skjermen har gjort
     * jobben sin i det bildet er sendt, og en skjerm som blir staaende igjen med
     * knappene sine ser ut som om ingenting skjedde.
     */
    private fun goHome() {
        startActivity(Intent(this, MainActivity::class.java).addFlags(
            Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP))
        finish()
    }

    /**
     * Fotoet med treffene tegnet oppaa, eller null naar bildet ikke finnes.
     *
     * Dekodes NEDSKALERT: originalen er 6-7 MB og 4080x3060, og en full
     * ARGB-bitmap av den er ~50 MB. Treffpunktene kommer i originalens
     * koordinater og skaleres i samme forhold.
     */
    private fun photoWithHits(): android.widget.ImageView? {
        val path = imagePath ?: return null
        val src = File(path)
        if (!src.exists() || imgW <= 0 || imgH <= 0) return null
        return try {
            val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            BitmapFactory.decodeFile(path, bounds)
            var sample = 1
            while (bounds.outWidth / sample > MAX_PHOTO_PX ||
                   bounds.outHeight / sample > MAX_PHOTO_PX) sample *= 2
            var bmp = BitmapFactory.decodeFile(path,
                BitmapFactory.Options().apply { inSampleSize = sample })
                ?: return null
            // Fila er kameraets originalbytes, altsaa i sensororientering.
            if (imageRotation != 0) {
                val m = android.graphics.Matrix().apply {
                    postRotate(imageRotation.toFloat())
                }
                bmp = Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, m, true)
            }
            bmp = bmp.copy(Bitmap.Config.ARGB_8888, true) ?: return null
            drawHits(bmp)
            android.widget.ImageView(this).apply {
                setImageBitmap(bmp)
                scaleType = android.widget.ImageView.ScaleType.FIT_CENTER
                contentDescription = getString(R.string.confirm_photo_desc)
            }
        } catch (e: Exception) {
            android.util.Log.w("BestefarResult", "kunne ikke tegne treff paa foto", e)
            null
        }
    }

    /** Ring rundt hvert treff, skalert fra analysebildets maal til [bmp]. */
    private fun drawHits(bmp: Bitmap) {
        if (hitsPx.isEmpty()) return
        // Hver akse for seg. Dekodingen skalerer med et heltall (inSampleSize),
        // saa de to forholdene er nesten like - men «nesten» i x og y er
        // nettopp det som flytter et merke bort fra hullet sitt.
        val scaleX = bmp.width.toDouble() / imgW
        val scaleY = bmp.height.toDouble() / imgH
        val canvas = android.graphics.Canvas(bmp)
        // Markoeren skal vaere like stor som paa apparatet (eiers bestilling
        // 2027-01-02, issue #23), altsaa paa stoerrelse med et hull i papiret.
        // 1,8 % av bildebredden var valgt og ikke maalt, og ga en ring som
        // dekket flere ringsteg.
        val stepPx = ringStepPx()
        val radius = if (stepPx != null)
            (stepPx * scaleX * MARK_RING_STEPS).toFloat().coerceAtLeast(2f)
        else
            // Faerre enn to treff med brukbar geometri: ingen maalestokk aa
            // regne fra. 0,4 % er den gamle verdien delt paa fire, altsaa
            // fortsatt et valgt tall - men i riktig stoerrelsesorden.
            (bmp.width * 0.004f).coerceAtLeast(2f)
        // To streker: én moerk under og én lys over. Skiva er svart og skjermen
        // rundt er lys, saa én enkelt farge ville forsvunnet paa den ene av dem.
        val under = android.graphics.Paint().apply {
            isAntiAlias = true
            style = android.graphics.Paint.Style.STROKE
            // Fast tykkelse, ikke en andel av radien: en liten markoer med
            // proporsjonal strek blir en fylt flekk, og da er det ikke lenger
            // mulig aa se hullet under den.
            strokeWidth = 2.5f
            color = 0xCC000000.toInt()
        }
        val over = android.graphics.Paint().apply {
            isAntiAlias = true
            style = android.graphics.Paint.Style.STROKE
            strokeWidth = 1.2f
            color = 0xFFFFEB3B.toInt()
        }
        hitsPx.forEach { (x, y) ->
            val cx = (x * scaleX).toFloat()
            val cy = (y * scaleY).toFloat()
            canvas.drawCircle(cx, cy, radius, under)
            canvas.drawCircle(cx, cy, radius, over)
        }
    }

    /**
     * Hvor mange piksler i ANALYSEBILDET ett ringsteg er, regnet ut av
     * treffene selv — eller null når det ikke lar seg gjøre.
     *
     * **Hvorfor den finnes:** «like stor som på skjermen» er en fysisk
     * størrelse på skiva, og fotoet har ingen kjent målestokk. Men hvert treff
     * kommer fra kjernen både i piksler ([hitsPx]) og i ringsteg
     * ([hitRRel]/[hitTheta]), og to treff gir da målestokken direkte:
     *
     *     hit_i - hit_j = ringStepPx * (rRel_i*cos t_i - rRel_j*cos t_j, …)
     *
     * Derfor trengs verken `RING_STEP_CM` eller bildets oppløsning her — bare
     * forholdet mellom de to representasjonene kjernen allerede ga oss.
     *
     * Hver akse behandles for seg, og nevnere nær null forkastes: to treff på
     * samme loddrette linje sier ingenting om x-skalaen. Medianen brukes fordi
     * ett feilplassert treff ellers ville dratt snittet.
     */
    private fun ringStepPx(): Double? {
        val n = minOf(hitsPx.size, hitRRel.size, hitTheta.size)
        if (n < 2) return null
        val est = ArrayList<Double>()
        for (i in 0 until n) for (j in i + 1 until n) {
            val dxU = hitRRel[i] * cos(hitTheta[i]) - hitRRel[j] * cos(hitTheta[j])
            val dyU = hitRRel[i] * sin(hitTheta[i]) - hitRRel[j] * sin(hitTheta[j])
            val dxP = hitsPx[i].first - hitsPx[j].first
            val dyP = hitsPx[i].second - hitsPx[j].second
            if (abs(dxU) > MIN_UNIT_SEPARATION) est.add(abs(dxP / dxU))
            if (abs(dyU) > MIN_UNIT_SEPARATION) est.add(abs(dyP / dyU))
        }
        if (est.isEmpty()) return null
        est.sort()
        return est[est.size / 2]
    }

    private fun saveAndFinish() {
        val r = record ?: return finish()
        // Varsel kun mot FORRIGE serie (musingsUI runde 5)
        val prev = store.allSeries().filter { it.id != r.id }.maxByOrNull { it.ts }
        if (prev != null && !saved && isIdentical(prev, r)) {
            AlertDialog.Builder(this)
                .setTitle(R.string.dup_title)
                .setMessage(R.string.dup_body)
                .setPositiveButton(R.string.save) { _, _ -> commitAndFinish() }
                .setNegativeButton(R.string.cancel) { _, _ -> finish() }
                .show()
        } else {
            commitAndFinish()
        }
    }

    private fun commitAndFinish() {
        val r = record ?: return finish()
        if (!saved) { store.addSeries(r); saved = true }
        // Etter lagring, så «beste noensinne» måles mot en historikk som
        // inkluderer denne serien.
        pruneGalleryImage(r)
        // DIALOGEN «Dele korrigeringen?» STO HER til 2027-01-02. Den ba om
        // samtykke og satte `sendToFailChannel` — men ingen sender leste det
        // flagget, saa et ja sendte ingenting. Den kunne staa slik i tre
        // versjoner fordi `corrected` aldri ble satt av noe: dialogen hadde
        // aldri en kaller, og dermed aldri noen som kunne se at den loey.
        //
        // Eiers vilkaar da den ble fjernet: korrigeringen deles BARE naar
        // brukeren har huket av for feilanalyse paa bekreftelsesskjermen, aldri
        // uten samtykke. Avkrysningsboksen er naa den ENESTE veien ut, via
        // [finishWithOptionalSend] -> [queueDevImage] -> [Sync.queueAndSend].
        // Legger du en ny vei, er det den invarianten du maa holde.
        consentFlow()
    }

    /**
     * Samtykke-rekkefølge (musingsUI runde 6): «Mitt jaktmål» først (etter tre
     * serier), «Bidra til forskning» tidligst to serier senere — aldri begge på
     * samme serie.
     */
    private fun consentFlow() {
        val n = store.currentSeasonSeries().size
        if (!store.jaktmaalPromptSeen && n >= 3) {
            store.jaktmaalPromptSeen = true
            store.jaktmaalPromptCount = n
            Dialogs.jaktmaalDialog(this, store) { finish() }
            return
        }
        Dialogs.maybeResearchConsent(this, store) { finish() }
    }

    /**
     * To serier er «like» bare hvis BÅDE poengene OG treffpunktene stemmer
     * (musingsUI runde 10). Like poeng alene holdt ikke: et opp-ned bilde gir
     * nøyaktig de samme poengene (radiene er uendret) men speilvendte/roterte
     * treffpunkter, og ble derfor feilaktig meldt som duplikat.
     */
    private fun isIdentical(a: SeriesRecord, b: SeriesRecord): Boolean {
        if (a.id == b.id) return false
        if (a.position != b.position || a.distanceM != b.distanceM) return false
        if (a.shots.size != b.shots.size || a.shots.isEmpty()) return false
        val sa = a.shots.map { it.decimal }.sorted()
        val sb = b.shots.map { it.decimal }.sorted()
        if (!sa.indices.all { abs(sa[it] - sb[it]) < 0.05 }) return false
        // Parer treffpunktene grådig: hvert treff i a må ha et ubrukt treff i b
        // innenfor 0,1 poeng (rRel er i ringsteg = poeng). Skjulte treff har
        // ingen posisjon aa pare paa; de er allerede sammenlignet paa poeng
        // over, og to serier maa ha like mange av dem for aa kunne vaere like.
        val pa = a.placedShots
        val pb = b.placedShots
        if (pa.size != pb.size) return false
        val free = pb.toMutableList()
        for (s in pa) {
            val match = free.minByOrNull { hitDistance(s, it) } ?: return false
            if (hitDistance(s, match) > SAME_HIT_POINTS) return false
            free.remove(match)
        }
        return true
    }

    /** Avstand mellom to treffpunkter, målt i poeng (ringsteg). */
    private fun hitDistance(p: Shot, q: Shot): Double {
        val dx = p.rRel * cos(p.theta) - q.rRel * cos(q.theta)
        val dy = p.rRel * sin(p.theta) - q.rRel * sin(q.theta)
        return sqrt(dx * dx + dy * dy)
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        if (saved) record?.let { outState.putString("recordId", it.id) }
    }
}
