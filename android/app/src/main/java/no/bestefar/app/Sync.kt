package no.bestefar.app

import android.content.Context
import android.util.Log
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Opportunistisk opplasting av køen i `filesDir/dev_uploads` til
 * `/v1/failed-analyses` (backend_spec.md §6).
 *
 * Køen er filbasert med vilje: den overlever appdrap, omstart og flymodus, og
 * krever ingen database. Hvert element er et par
 * `{seriesId}_{tag}.jpg` + `{seriesId}_{tag}.json`.
 *
 * Sending skjer ved appstart og på «Send nå» — ikke som bakgrunnsjobb. Det er
 * nok for offline-først (§0) og sparer oss for WorkManager; trenger vi sending
 * mens appen er lukket, er et periodisk WorkManager-arbeid neste steg.
 */
object Sync {

    private const val TAG = "BestefarSync"
    /**
     * Format på sidecar-JSON. 1 = før backend-kobling (kun detected + tag).
     * 3 = `gate_summary` (v0.38).
     */
    private const val SIDECAR_VERSION = 3

    const val TAG_OCR_MATCH = "ocr_match"
    const val TAG_OCR_MISMATCH = "ocr_mismatch"
    const val TAG_REJECTED = "rejected"
    /** Brukeren saa bildet og godtok treffene (T1a, v0.38). */
    const val TAG_USER_CONFIRMED = "user_confirmed"

    /**
     * Taggene serveren kjenner i dag (`backend/KONTRAKT.md` §3). **Enumet er
     * backendens**, og en ukjent verdi gir 422 — som ikke er `retryable`, så
     * køelementet ville blitt kastet. Et element med en tagg som ikke står her
     * blir derfor stående i køen til verdien er rullet ut (issue #19), i stedet
     * for å gå tapt i et forsøk på å sende den for tidlig.
     *
     * Samme rekkefølge og samme grunn som `capture_trigger` (issue #11): server
     * først, klient etterpå. Legg en ny tagg til her først når backend har
     * meldt at verdien er i produksjon — og da lest som at **begge**
     * Fly-maskinene er rullet, ikke som en `200` fra `/health`: proxyen velger
     * én maskin, så et grønt svar kan komme fra den som allerede er oppdatert.
     *
     * [TAG_USER_CONFIRMED] ble lagt til 2027-01-02 (issue #26), etter
     * `Deploy backend` 53273592318: «[1/2] Machine 0804d76be264d8 is now in a
     * good state» og «[2/2] Machine 815990c94e1e98 is now in a good state».
     */
    private val WIRE_TAGS = setOf(TAG_OCR_MATCH, TAG_OCR_MISMATCH, TAG_REJECTED,
                                  TAG_USER_CONFIRMED)
    /** Sendes når en gammel kø-fil ikke har konfidens. Backenden lagrer den rått. */
    private const val UNKNOWN_CONFIDENCE = -1.0

    /**
     * Utfallet av den siste donasjonen brukeren selv ba om å sende, som ennå
     * ikke er vist for vedkommende.
     *
     * **Hvorfor det ligger her og ikke i en toast fra skjermen som sendte**
     * (issue #24): sendingen går til hovedskjermen i det bildet er lagt i kø
     * (eiers bestilling 2026-12-31), mens svaret fra nettet kommer flere
     * sekunder senere. Skjermen som startet sendingen er da ferdig, og
     * kvitteringen «Sendt til feilanalyse. Takk!» har ingen synlig flate å
     * vises på. Eier meldte 2027-01-02 at det ikke kom noen bekreftelse i det
     * hele tatt på wifi.
     *
     * Derfor skrives utfallet hit, og skjermen som FAKTISK er framme viser det
     * og nullstiller feltet ([MainActivity.onResume]). Da er det umulig at
     * kvitteringen forsvinner med skjermen som ba om den.
     */
    @Volatile
    var pendingFate: Fate? = null

    /**
     * Serverens grense for bildet i en donasjon (`MAX_UPLOAD_BYTES`,
     * `backend/KONTRAKT.md` §3). Speilet her fordi klienten skal la vaere aa
     * koee noe den vet vil bli avvist - ikke fordi klienten eier tallet.
     */
    private const val MAX_UPLOAD_BYTES = 8L * 1024 * 1024

    private val running = AtomicBoolean(false)

    fun dir(ctx: Context): File = File(ctx.filesDir, "dev_uploads")

    /** Antall elementer som venter på å bli sendt. */
    fun pending(ctx: Context): Int =
        dir(ctx).listFiles { f -> f.name.endsWith(".json") }?.size ?: 0

    /**
     * Legg en innsending i køen. Kalles på UI-tråden — filene er små, og
     * bildet er allerede skrevet til disk av CaptureActivity.
     */
    fun queue(ctx: Context, seriesId: String, tag: String, statusCode: Int,
              confidence: Double, detected: List<Double>, ocr: List<Double>?,
              imagePath: String?, timedOut: Boolean = false,
              gateSummary: String? = null) {
        try {
            val d = dir(ctx).apply { mkdirs() }
            imagePath?.let { p ->
                val src = File(p)
                // Grensen sjekkes FOER vi koer, ikke naar vi sender. Et bilde
                // over grensa gir 413, og 413 er ikke `retryable`, saa det
                // hadde blitt kastet uansett - men da hadde vi foerst kopiert
                // 11 MB inn i appens filkatalog og latt dem ligge til neste
                // toemming. Grensen er serverens (backend/KONTRAKT.md paragraf 3,
                // MAX_UPLOAD_BYTES 8 MB).
                if (src.exists() && src.length() > MAX_UPLOAD_BYTES) {
                    Log.w(TAG, "Bildet er ${src.length()} byte, over grensa " +
                        "$MAX_UPLOAD_BYTES - koeer ikke $seriesId/$tag")
                    return
                }
                if (src.exists()) src.copyTo(File(d, "${seriesId}_$tag.jpg"), overwrite = true)
            }
            val meta = JSONObject().apply {
                put("v", SIDECAR_VERSION)
                put("series_id", seriesId)
                put("tag", tag)
                put("status_code", statusCode)
                put("confidence", confidence)
                put("core_version", BestefarCore.version)
                put("detected", JSONArray(detected))
                ocr?.let { put("ocr", JSONArray(it)) }
                // KRYSSER IKKE GRENSA ENNAA - se send() og KONTRAKT.md par. 2.
                // Skrives likevel naa, saa koeen paa disk baerer opplysningen
                // den dagen feltet er avtalt (issue #11).
                put("capture_trigger", if (timedOut) "timeout" else "auto")
                // Port-sammendraget (B-57). Sendes som TEKST over ledningen,
                // og lagres derfor som tekst her ogsaa - en JSONObject ville
                // blitt reserialisert med en annen noekkelrekkefoelge, og da
                // maaler 2 KB-grensen noe annet enn det vi faktisk sender.
                gateSummary?.let { put("gate_summary", it) }
            }
            File(d, "${seriesId}_$tag.json").writeText(meta.toString())
        } catch (e: Exception) {
            // Best effort: en tapt donasjon skal aldri velte lagringsflyten.
            Log.w(TAG, "Kunne ikke køe $seriesId/$tag", e)
        }
    }

    /**
     * `skipped` = vi prøvde ikke (offline, eller kun-wifi og vi er på mobildata).
     * `held` = elementer vi med vilje ikke sendte ennå (se [WIRE_TAGS]).
     *
     * [watched] er utfallet for ett bestemt element — se [flush]. Null når ingen
     * ble fulgt, eller når det ikke lot seg avgjøre.
     */
    class Outcome(val sent: Int, val failed: Int, val dropped: Int,
                  val skipped: Boolean, val held: Int = 0,
                  val watched: Fate? = null) {
        val tried: Int get() = sent + failed + dropped
    }

    /**
     * Hva som skjedde med ÉN innsending. Finnes fordi meldingen til brukeren
     * ellers må gjette: «Lagt i kø. Sendes når du er på nett.» ble vist på
     * wifi, rett etter en vellykket sending (felttest 2026-12-29). Meldingen
     * skal beskrive det som faktisk skjedde med akkurat dette bildet.
     */
    enum class Fate { SENT, QUEUED, FAILED }

    /**
     * Tøm køen. [force] hopper over kun-wifi-innstillingen (brukeren trykket
     * «Send nå» og vet hva de gjør) — men ikke over «er vi på nett i det hele
     * tatt», for da hadde vi bare ventet ut en timeout.
     */
    fun flush(ctx: Context, force: Boolean = false, watch: String? = null,
              onDone: ((Outcome) -> Unit)? = null) {
        val app = ctx.applicationContext
        val store = Store.get(app)
        val files = dir(app).listFiles { f -> f.name.endsWith(".json") }
        // Alle de tre tidlige utgangene betyr det samme for et element som
        // nettopp ble lagt i køen: det ligger der fortsatt.
        if (files == null || files.isEmpty()) {
            onDone?.let { Api.ui { it(Outcome(0, 0, 0, false)) } }
            return
        }
        if (!Api.online(app, wifiOnly = store.uploadWifiOnly && !force)) {
            onDone?.let { Api.ui {
                it(Outcome(0, 0, 0, true, watched = watch?.let { _ -> Fate.QUEUED })) } }
            return
        }
        if (!running.compareAndSet(false, true)) {
            // En tømming holder allerede på. Meld tilbake likevel, ellers blir
            // «Send nå»-knappen stående deaktivert i påvente av et svar som
            // aldri kommer.
            onDone?.let { Api.ui {
                it(Outcome(0, 0, 0, false, watched = watch?.let { _ -> Fate.QUEUED })) } }
            return
        }

        Api.io {
            var sent = 0; var failed = 0; var dropped = 0; var held = 0
            var watched: Fate? = null
            try {
                for (meta in files.sortedBy { it.lastModified() }) {
                    val v = send(app, meta)
                    when (v) {
                        Verdict.SENT -> sent++
                        Verdict.DROP -> dropped++
                        Verdict.KEEP -> failed++
                        Verdict.HOLD -> held++
                    }
                    if (meta.name == watch) watched = when (v) {
                        Verdict.SENT -> Fate.SENT
                        Verdict.DROP -> Fate.FAILED
                        // KEEP og HOLD er begge «ligger i køen ennå», og det er
                        // det brukeren skal få vite. Forskjellen (nett kontra
                        // serverversjon) hører i loggen, ikke i en toast.
                        else -> Fate.QUEUED
                    }
                }
                dropOrphanImages(app)
                store.lastSyncTs = System.currentTimeMillis()
            } finally {
                running.set(false)
            }
            onDone?.let { cb -> Api.ui {
                cb(Outcome(sent, failed, dropped, false, held, watched)) } }
        }
    }

    /**
     * Legg i kø OG prøv å sende med én gang, og meld hva som skjedde med
     * nettopp dette elementet. Den vanlige veien inn for en donasjon brukeren
     * selv har bedt om å sende.
     */
    fun queueAndSend(ctx: Context, seriesId: String, tag: String, statusCode: Int,
                     confidence: Double, detected: List<Double>, ocr: List<Double>?,
                     imagePath: String?, timedOut: Boolean = false,
                     gateSummary: String? = null, onDone: (Fate) -> Unit) {
        queue(ctx, seriesId, tag, statusCode, confidence, detected, ocr,
              imagePath, timedOut, gateSummary)
        val name = "${seriesId}_$tag.json"
        // Kom den ikke i kø i det hele tatt (for stort bilde, full disk), er
        // det ingenting å vente på — og «lagt i kø» ville vært usant.
        if (!File(dir(ctx), name).exists()) { onDone(Fate.FAILED); return }
        flush(ctx, watch = name) { o -> onDone(o.watched ?: Fate.QUEUED) }
    }

    private enum class Verdict { SENT, KEEP, DROP, HOLD }

    private fun send(ctx: Context, meta: File): Verdict {
        val o = try {
            JSONObject(meta.readText())
        } catch (e: Exception) {
            Log.w(TAG, "Ubrukelig kø-fil ${meta.name}, kastes", e)
            remove(meta); return Verdict.DROP
        }
        val image = File(meta.parentFile, meta.nameWithoutExtension + ".jpg")
        if (!image.exists()) {
            // Endepunktet krever bildet; uten det er metadataene verdiløse.
            remove(meta); return Verdict.DROP
        }
        if (image.length() > MAX_UPLOAD_BYTES) {
            // Koeet foer grensen ble sjekket ved koeing. Serveren ville svart
            // 413, saa utfallet er det samme - men da hadde vi lastet opp
            // 11 MB foerst for aa faa vite det.
            Log.w(TAG, "Kaster ${meta.name}: bildet er ${image.length()} byte")
            remove(meta); return Verdict.DROP
        }

        // `capture_trigger` sendes KUN naar koe-fila har den. Utelatt felt
        // lagres som NULL server-side og betyr «ikke oppgitt» - IKKE `auto`
        // (backend/KONTRAKT.md par. 3, issue #11). Koen kan inneholde filer fra
        // v0.29-v0.33, der klienten hadde timeout-capture men ikke skrev feltet
        // over ledningen; de radene skal forbli ubesvarte, ikke bli til «auto».
        // Taggen serveren ikke kjenner ennå: hold elementet i køen. Å sende det
        // ville gitt 422, og 422 er ikke `retryable` — donasjonen ville blitt
        // kastet, og det er nettopp DISSE donasjonene den nye taggen finnes for
        // (issue #19).
        val tag = o.optString("tag", TAG_REJECTED)
        if (tag !in WIRE_TAGS) {
            Log.i(TAG, "Holder ${meta.name}: taggen «$tag» er ikke rullet ut ennå")
            return Verdict.HOLD
        }

        val trigger = o.optString("capture_trigger", "")
        // Port-sammendraget sendes KUN når kø-fila har det, av samme grunn som
        // `capture_trigger`: utelatt felt lagres som NULL og betyr «ikke
        // oppgitt». Et tomt objekt ville sagt «ingen porter stoppet noe».
        val gateSummary = o.optString("gate_summary", "")
        val fields = mapOf(
            "status_code" to o.optInt("status_code", BestefarCore.OK).toString(),
            "confidence" to o.optDouble("confidence", UNKNOWN_CONFIDENCE).toString(),
            "core_version" to o.optString("core_version", "ukjent"),
            "tag" to tag,
            // Filnavnstammen er «{uuid}_{tag}» og altsaa LENGRE enn UUID-en.
            // Sendt som series_id ble den 49 tegn mot serverens VARCHAR(36),
            // og svaret var 500 - som er `retryable`, saa koeelementet ble
            // staaende og proevd i det uendelige mot en feil som aldri kunne
            // gaa bra. Vi sender UUID-en alene, og heller ingenting enn noe
            // for langt: feltet er valgfritt.
            "series_id" to seriesId(o, meta),
            "detected_scores" to (o.optJSONArray("detected") ?: JSONArray()).toString(),
            "ocr_scores" to (o.optJSONArray("ocr") ?: JSONArray()).toString(),
        ) + (if (trigger.isEmpty()) emptyMap() else mapOf("capture_trigger" to trigger)
        ) + (if (gateSummary.isEmpty()) emptyMap()
             else mapOf("gate_summary" to gateSummary))
        val resp = Api.postMultipart(ctx, "/v1/failed-analyses", fields,
            fileField = "image", file = image, mime = "image/jpeg")
        return when {
            resp.ok -> { remove(meta); Verdict.SENT }
            // 4xx som ikke er 408/429: for stort bilde, ugyldig felt, feil tag.
            // Dette blir aldri bedre av å prøve igjen — ikke la køen gro.
            !resp.retryable -> {
                Log.w(TAG, "Kø-element ${meta.name} avvist (${resp.code}): ${resp.body.take(200)}")
                remove(meta); Verdict.DROP
            }
            else -> Verdict.KEEP
        }
    }

    /** Serverens `series_id` er `VARCHAR(36)` — en UUID, ikke et filnavn. */
    private const val SERIES_ID_MAX = 36

    private fun seriesId(o: JSONObject, meta: File): String {
        val fraFil = o.optString("series_id", "")
        val kandidat = if (fraFil.isNotEmpty()) fraFil
                       else meta.nameWithoutExtension.substringBeforeLast('_')
        return if (kandidat.length <= SERIES_ID_MAX) kandidat else ""
    }

    private fun remove(meta: File) {
        File(meta.parentFile, meta.nameWithoutExtension + ".jpg").delete()
        meta.delete()
    }

    /** JPEG uten sidecar kan ikke sendes (endepunktet krever metadataene). */
    private fun dropOrphanImages(ctx: Context) {
        dir(ctx).listFiles { f -> f.name.endsWith(".jpg") }?.forEach { img ->
            if (!File(img.parentFile, img.nameWithoutExtension + ".json").exists()) img.delete()
        }
    }
}
