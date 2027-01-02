package no.bestefar.app

import android.content.Context
import android.widget.LinearLayout
import android.widget.TextView
import java.util.Locale

/**
 * Gate-merker live paa capture-skjermen (issue #17, testmodus).
 *
 * Ett merke per gate i trigger-beslutningen, med **maalt verdi, terskel og
 * verdikt**. Uten maaltallet ved siden av dommen svarer merket bare «nei» —
 * og det er avstanden til terskelen som forteller om en gate er saavidt
 * utenfor eller aldri i naerheten.
 *
 * ## Verdiktene maa stemme med kjernen, ikke ligne paa den
 *
 * `BfFrameProbe` leverer ferdige dommer for noen gates (`glare_ok`,
 * `content_ok`, `size_ok`, `stable`, `quality_ok`) men ikke for del-gatene
 * inne i `quality_ok` — skarphet, de to eksponeringsgrensene og dekning.
 * De regnes derfor her, mot **de samme tersklene kjernen fikk**
 * ([CaptureActivity.params]). Det er forutsetningen for at merkene ikke lyver,
 * og grunnen til at [KVALITET] vises som eget merke: det er kjernens egen dom
 * over nettopp de del-gatene, saa et avvik mellom den og de seks over er
 * synlig i stedet for skjult.
 *
 * ## To feller i avlesningen
 *
 * - **Uten ROI finnes ingen maalinger.** `bf_autocapture_feed` returnerer
 *   tidlig naar skjermblobben ikke ble funnet, og lar alt annet staa paa null.
 *   Null skarphet er da ikke «uskarpt bilde», det er «ikke maalt» — merkene
 *   vises graa med «-», ikke roede med «0».
 * - **`edge_cut` har motsatt fortegn.** `true` betyr at maalomraadet er kuttet,
 *   altsaa det daarlige utfallet. Merket gaar groent naar porten slipper
 *   gjennom, ikke naar feltet er sant.
 */
class GateBadges(
    private val ctx: Context,
    private val panel: LinearLayout,
    private val p: BestefarCore.Params,
) {

    private class Badge(val view: TextView)

    private enum class State { PASS, FAIL, UNKNOWN }

    private val badges = mutableListOf<Badge>()
    private val rowsView: TextView

    init {
        repeat(BADGE_COUNT) { badges.add(Badge(makeView())) }
        badges.forEach { panel.addView(it.view) }
        rowsView = makeView().apply { setBackgroundColor(COLOR_INFO) }
        panel.addView(rowsView)
    }

    private fun makeView() = TextView(ctx).apply {
        textSize = 11f
        setTextColor(0xFFFFFFFF.toInt())
        typeface = android.graphics.Typeface.MONOSPACE
        val pad = Ui.dp(ctx, 3)
        setPadding(pad * 2, pad, pad * 2, pad)
        layoutParams = LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT).apply {
            bottomMargin = Ui.dp(ctx, 2)
        }
    }

    /** Kalles per frame fra UI-traaden. */
    fun update(probe: BestefarCore.FrameProbe, rows: Long) {
        val seen = probe.roiFound
        var i = 0

        fun badge(label: String, value: String, limit: String, state: State) {
            val b = badges[i++]
            b.view.text = "$label $value $limit"
            b.view.setBackgroundColor(when (state) {
                State.PASS -> COLOR_PASS
                State.FAIL -> COLOR_FAIL
                State.UNKNOWN -> COLOR_UNKNOWN
            })
        }

        /**
         * Verdikten hentes fra [Gates], aldri regnet paa nytt her: fra v0.38
         * teller [GateSummary] de samme portene til donasjonen, og to
         * implementasjoner ville latt et merke og et tall i feilanalysen
         * fortelle ulike historier om samme frame.
         */
        fun state(g: Gates.Gate) =
            if (!seen) State.UNKNOWN
            else if (Gates.pass(g, probe, p)) State.PASS else State.FAIL

        /** Maalt verdi mot «minst»-terskel. */
        fun atLeast(label: String, g: Gates.Gate, v: Double, min: Double, dec: Int) {
            badge(label, if (seen) num(v, dec) else "-", ">=" + num(min, dec), state(g))
        }

        /** Maalt verdi mot «hoeyst»-terskel. */
        fun atMost(label: String, g: Gates.Gate, v: Double, max: Double, dec: Int) {
            badge(label, if (seen) num(v, dec) else "-", "<=" + num(max, dec), state(g))
        }

        /** Ferdig dom fra kjernen; ingen terskel aa vise. */
        fun verdict(label: String, ok: Boolean, extra: String = "") {
            badge(label, extra, if (!seen) "-" else if (ok) "OK" else "NEI",
                if (!seen) State.UNKNOWN else if (ok) State.PASS else State.FAIL)
        }

        badge(s(R.string.gate_roi), "", if (probe.roiFound) "OK" else "NEI",
            if (probe.roiFound) State.PASS else State.FAIL)
        atLeast(s(R.string.gate_sharpness), Gates.Gate.SHARPNESS,
            probe.sharpness, p.minSharpness, 0)
        atMost(s(R.string.gate_clip_lo), Gates.Gate.CLIP_LO,
            probe.clipLoFrac, p.maxClipLoFrac, 3)
        atMost(s(R.string.gate_clip_hi), Gates.Gate.CLIP_HI,
            probe.clipHiFrac, p.maxClipHiFrac, 3)
        atLeast(s(R.string.gate_coverage), Gates.Gate.COVERAGE,
            probe.coverage, p.minCoverage, 2)
        // Kutt-porten: groent naar den SLIPPER GJENNOM. Er porten slaatt av
        // (block_edge_cut = 0), staar det «av» — da kan en kuttet skive trigge,
        // og merket skal ikke se ut som om den ble kontrollert.
        if (!Gates.enabled(Gates.Gate.EDGE_CUT, p))
            badge(s(R.string.gate_edge_cut), if (seen && probe.edgeCut) "!" else "",
                s(R.string.gate_off), State.UNKNOWN)
        else
            verdict(s(R.string.gate_edge_cut), !probe.edgeCut)
        atLeast(s(R.string.gate_screen), Gates.Gate.SCREEN_WIDTH,
            probe.screenWidthFrac, p.minScreenWidthFrac, 2)
        atLeast(s(R.string.gate_bull), Gates.Gate.BULL_WIDTH,
            probe.bullWidthFrac, p.minBullWidthFrac, 3)
        atMost(s(R.string.gate_glare), Gates.Gate.GLARE,
            probe.glareFrac, p.maxGlareFrac, 3)
        // Innholdsporten (kjerne 1.1.0, issue #16). min_ring_evidence = 0 slaar
        // den av — og da er «ring 0 >= 0 OK» misvisende, saa den merkes «av».
        if (!Gates.enabled(Gates.Gate.RING_EVIDENCE, p))
            badge(s(R.string.gate_content), if (seen) num(probe.ringEvidence, 0) else "-",
                s(R.string.gate_off), State.UNKNOWN)
        else
            atLeast(s(R.string.gate_content), Gates.Gate.RING_EVIDENCE,
                probe.ringEvidence, p.minRingEvidence, 0)
        verdict(s(R.string.gate_quality), probe.qualityOk)
        verdict(s(R.string.gate_stable), probe.stable)
        verdict(s(R.string.gate_capture), probe.shouldCapture)

        rowsView.text = ctx.getString(R.string.gate_rows, rows)
    }

    private fun s(res: Int) = ctx.getString(res)

    private fun num(v: Double, dec: Int) = String.format(Locale.US, "%.${dec}f", v)

    companion object {
        /** Antall merker [update] fyller ut — hold i synk med kallene der. */
        private const val BADGE_COUNT = 13

        private val COLOR_PASS = 0xCC2E7D32.toInt()     // groenn
        private val COLOR_FAIL = 0xCCC62828.toInt()     // roed
        private val COLOR_UNKNOWN = 0xCC555555.toInt()  // graa: ikke maalt
        private val COLOR_INFO = 0xCC000000.toInt()
    }
}
