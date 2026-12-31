package no.bestefar.app

import android.app.Activity
import android.content.Context
import android.content.Intent
import android.util.Log
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Probe-logg per frame (issue #17, AAP-K1).
 *
 * **Hva den loeser:** en banerunde koster tid, og tersklene i auto-capture er
 * ukalibrerte. Uten loggen maa hver terskelkombinasjon proeves ved aa skyte om
 * igjen. Med den gir én oekt paa banen materiale til aa evaluere ENHVER
 * kombinasjon etterpaa — de maalte verdiene ligger i radene, og tersklene som
 * faktisk gjaldt ligger i hodet. Verdiktkolonnene (`quality_ok`, `size_ok`,
 * `content_ok`, …) er kjernens egne dommer med de tersklene; en replay regner
 * sine egne ut fra maaleverdiene.
 *
 * **ALLE tretten parametrene maa kunne replayes, ellers er loeftet over bare
 * nesten sant.** `stability_frames` og `stability_max_move_frac` regnes av
 * ROI-boksens bevegelse mellom rammer, og saa lenge boksen manglet i raden var
 * de to de eneste som krevde en ny banerunde (maalt i felt 2026-12-29: resten
 * lot seg replaye paa 5132 av 5132 rader, med stabiliteten holdt fast). Derfor
 * `roi_x,roi_y,roi_w,roi_h` i v2 — en kolonne som «kan legges til senere» er
 * en banerunde til.
 *
 * **Innholdet er maaletall, ikke bilder.** Loggen inneholder ingen piksler,
 * ingen posisjon og ingenting om brukeren — den kan deles fritt.
 *
 * Fila ligger under `getExternalFilesDir(null)/probelog/` fordi den skal kunne
 * deles fra telefonen uten PC (eiers krav 2026-12-29).
 */
class ProbeLog private constructor(private val file: File) : AutoCloseable {

    private var writer: java.io.Writer? = null
    private var rows = 0L

    /**
     * Skriving skjer paa analysetraaden og [close] paa hovedtraaden — samme
     * deling som [BestefarCore.AutoCapture], og samme loesning. Uten den kan en
     * rad skrives inn i en lukket writer naar brukeren gaar ut midt i en oekt.
     */
    @Synchronized
    fun row(p: BestefarCore.FrameProbe, frameW: Int, frameH: Int, tsMs: Long) {
        val w = writer ?: return
        try {
            w.write(buildString {
                append(tsMs); append(',')
                append(++rows); append(',')
                append(frameW); append(','); append(frameH); append(',')
                append(b(p.roiFound)); append(',')
                append(f(p.sharpness, 1)); append(',')
                append(f(p.clipLoFrac, 4)); append(',')
                append(f(p.clipHiFrac, 4)); append(',')
                append(f(p.coverage, 4)); append(',')
                append(f(p.screenWidthFrac, 4)); append(',')
                append(f(p.bullWidthFrac, 4)); append(',')
                append(f(p.glareFrac, 4)); append(',')
                append(f(p.ringEvidence, 1)); append(',')
                append(b(p.edgeCut)); append(',')
                append(b(p.stable)); append(',')
                append(b(p.qualityOk)); append(',')
                append(b(p.sizeOk)); append(',')
                append(b(p.glareOk)); append(',')
                append(b(p.contentOk)); append(',')
                append(b(p.shouldCapture)); append(',')
                // Heltall: kjernens egen historikk er en cv::Rect, saa boksen
                // ER heltallig i framekoordinater. Desimaler her ville vaert
                // en presisjon som ikke finnes.
                append(f(p.roiX, 0)); append(',')
                append(f(p.roiY, 0)); append(',')
                append(f(p.roiW, 0)); append(',')
                append(f(p.roiH, 0)); append('\n')
            })
            // Jevnlig flush. Uten den ligger de siste sekundene i buffer, og en
            // oekt som avsluttes med force-stop gir en fil som SER komplett ut
            // mens halen mangler. ~2 s tap i verste fall er greit; en tom fil
            // med riktig navn er det ikke.
            if (rows % FLUSH_EVERY == 0L) w.flush()
        } catch (e: Exception) {
            Log.e(TAG, "probe-logg: skriving feilet, stopper loggen", e)
            closeQuietly()
        }
    }

    /** Antall rader skrevet saa langt. */
    @Synchronized
    fun rowCount(): Long = rows

    @Synchronized
    override fun close() {
        closeQuietly()
        Log.i(TAG, "probe-logg lukket: ${file.name}, $rows rader")
    }

    private fun closeQuietly() {
        try { writer?.flush(); writer?.close() } catch (_: Exception) { }
        writer = null
    }

    private fun b(v: Boolean) = if (v) "1" else "0"

    private fun f(v: Double, decimals: Int) =
        String.format(Locale.US, "%.${decimals}f", v)

    companion object {
        private const val TAG = "BestefarProbeLog"

        /** Rader mellom hver flush til disk — se [row]. */
        private const val FLUSH_EVERY = 50L

        /** Kolonnenavnene. Endres de, bump versjonslinja i hodet. */
        private const val COLUMNS =
            "ts_ms,frame,frame_w,frame_h,roi_found,sharpness,clip_lo_frac," +
            "clip_hi_frac,coverage,screen_width_frac,bull_width_frac," +
            "glare_frac,ring_evidence,edge_cut,stable,quality_ok,size_ok," +
            "glare_ok,content_ok,should_capture," +
            // v2 (issue #17): ROI-boksen i framekoordinater. Staar bakerst,
            // ikke ved siden av roi_found, slik at en leser som gaar paa
            // kolonneindeks i en v1-logg fortsatt treffer riktig.
            "roi_x,roi_y,roi_w,roi_h"

        fun dir(ctx: Context): File =
            File(ctx.getExternalFilesDir(null), "probelog").apply { mkdirs() }

        fun files(ctx: Context): List<File> =
            dir(ctx).listFiles { f -> f.isFile && f.name.endsWith(".csv") }
                ?.sortedBy { it.name } ?: emptyList()

        /**
         * Aapne en ny logg. Hodet skrives med én gang: en logg uten tersklene
         * som gjaldt er ubrukelig til replay, og de maa derfor ikke kunne
         * mangle fordi oekten ble avbrutt.
         *
         * Returnerer null hvis fila ikke lot seg aapne — testmodus skal ikke
         * kunne hindre en scan.
         */
        fun open(ctx: Context, params: BestefarCore.Params): ProbeLog? {
            return try {
                val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US)
                    .format(Date(System.currentTimeMillis()))
                // Hver scan-skjerm faar sin egen fil. Tidsstempelet har
                // sekundopploesning, saa to scan innenfor samme sekund ville
                // ellers skrevet over hverandre — og den tapte fila er den som
                // ble aapnet foerst, altsaa den som faktisk rakk aa maale noe.
                var f = File(dir(ctx), "probe_$stamp.csv")
                var n = 1
                while (f.exists()) f = File(dir(ctx), "probe_${stamp}_$n.csv").also { n++ }
                val log = ProbeLog(f)
                log.writer = f.bufferedWriter()
                val v = params.toArray()
                log.writer?.write(buildString {
                    append("# bestefar probe-logg v2\n")
                    append("# app=").append(BuildConfig.VERSION_NAME)
                    append(" kjerne=").append(BestefarCore.version)
                    append(" enhet=").append(android.os.Build.MANUFACTURER)
                    append(' ').append(android.os.Build.MODEL)
                    append(" android=").append(android.os.Build.VERSION.SDK_INT)
                    append('\n')
                    append("# start=").append(
                        SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US)
                            .format(Date(System.currentTimeMillis()))).append('\n')
                    append("# tersklene som gjaldt under denne oekten:\n")
                    Tuning.KEYS.forEachIndexed { i, k ->
                        append("# param ").append(k).append('=')
                        append(Tuning.format(i, v[i])).append('\n')
                    }
                    append(COLUMNS).append('\n')
                })
                // Hodet skrives til disk med én gang: tersklene som gjaldt er
                // det loggen ikke kan rekonstrueres uten.
                log.writer?.flush()
                Log.i(TAG, "probe-logg aapnet: ${f.name}")
                log
            } catch (e: Exception) {
                Log.e(TAG, "kunne ikke aapne probe-logg", e)
                null
            }
        }

        /**
         * Del alle loggene fra telefonen. ALLE, ikke den nyeste: en oekt gir én
         * fil per scan-skjerm, og eieren skal ikke staa paa banen og gjette
         * hvilken av dem som var runden som betydde noe.
         */
        fun share(activity: Activity) {
            val list = files(activity)
            if (list.isEmpty()) { Ui.toast(activity, R.string.probelog_none); return }
            val uris = ArrayList<android.net.Uri>(list.map {
                androidx.core.content.FileProvider.getUriForFile(
                    activity, activity.packageName + ".files", it)
            })
            val subject = activity.getString(R.string.probelog_subject,
                BuildConfig.VERSION_NAME, BestefarCore.version)
            val intent = if (uris.size == 1)
                Intent(Intent.ACTION_SEND).apply {
                    putExtra(Intent.EXTRA_STREAM, uris[0])
                }
            else
                Intent(Intent.ACTION_SEND_MULTIPLE).apply {
                    putParcelableArrayListExtra(Intent.EXTRA_STREAM, uris)
                }
            intent.type = "text/csv"
            intent.putExtra(Intent.EXTRA_SUBJECT, subject)
            intent.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            activity.startActivity(Intent.createChooser(
                intent, activity.getString(R.string.probelog_share)))
        }

        /** Returnerer antall slettede filer. */
        fun deleteAll(ctx: Context): Int = files(ctx).count { it.delete() }

        /** «3 filer, 412 kB» til menyteksten. */
        fun summary(ctx: Context): String {
            val list = files(ctx)
            if (list.isEmpty()) return ctx.getString(R.string.probelog_empty)
            val kb = list.sumOf { it.length() } / 1024
            return ctx.resources.getQuantityString(
                R.plurals.probelog_files, list.size, list.size, kb)
        }
    }
}
