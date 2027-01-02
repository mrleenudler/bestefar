package no.bestefar.app

import org.json.JSONObject

/**
 * De ti del-portene i auto-capture-beslutningen — ett sted.
 *
 * **Hvorfor de bor her og ikke i [GateBadges]:** fra v0.38 leses de samme
 * dommene to steder, av merkene paa skjermen og av [GateSummary] som teller
 * dem til donasjonen. To implementasjoner ville drevet fra hverandre uten at
 * noe sa fra, og da ville et merke og et tall i feilanalysen fortalt ulike
 * historier om samme frame.
 *
 * **De ti er del-portene, ikke dommene.** `quality_ok` og `should_capture` er
 * sammensatte — de er avledet av disse og hoerer ikke hjemme i en telling
 * (`backend/KONTRAKT.md` par. 3: sammensatte dommer ville vaert
 * dobbelttelling).
 *
 * **Uten ROI er ingenting maalt.** `bf_autocapture_feed` returnerer tidlig naar
 * skjermblobben mangler og lar resten staa paa null. En frame uten ROI er
 * derfor ikke «alle porter feilet» — den er «ingen port ble kjoert», og
 * [blocked] svarer tom liste.
 */
object Gates {

    /**
     * [wire] er noekkelen i `gate_summary.blocked` og eies av backend
     * (`backend/KONTRAKT.md` par. 3). En ukjent noekkel gir 422, og 422 er ikke
     * `retryable` — navnene her skal derfor aldri «ryddes».
     */
    enum class Gate(val wire: String) {
        SHARPNESS("sharpness"),
        CLIP_LO("clip_lo"),
        CLIP_HI("clip_hi"),
        COVERAGE("coverage"),
        SCREEN_WIDTH("screen_width"),
        BULL_WIDTH("bull_width"),
        GLARE("glare"),
        RING_EVIDENCE("ring_evidence"),
        EDGE_CUT("edge_cut"),
        STABLE("stable"),
    }

    /**
     * Er porten slaatt av i tersklene? En avslaatt port stopper ingenting, og
     * skal ikke telles som en port som slapp alt gjennom heller — se
     * [GateSummary.toJson].
     */
    fun enabled(g: Gate, t: BestefarCore.Params): Boolean = when (g) {
        Gate.RING_EVIDENCE -> t.minRingEvidence > 0.0
        Gate.EDGE_CUT -> t.blockEdgeCut >= 0.5
        else -> true
    }

    /**
     * Slipper porten denne framen gjennom?
     *
     * Kjernen leverer ferdige dommer for noen av dem (`glare_ok`, `content_ok`,
     * `stable`) og raa maaleverdier for resten; del-portene inne i `quality_ok`
     * regnes her mot **de samme tersklene kjernen fikk**. `size_ok` er delt i
     * to, fordi skjermbredde og bullbredde er to ulike porter i tellingen.
     */
    fun pass(g: Gate, p: BestefarCore.FrameProbe, t: BestefarCore.Params): Boolean {
        if (!enabled(g, t)) return true
        return when (g) {
            Gate.SHARPNESS -> p.sharpness >= t.minSharpness
            Gate.CLIP_LO -> p.clipLoFrac <= t.maxClipLoFrac
            Gate.CLIP_HI -> p.clipHiFrac <= t.maxClipHiFrac
            Gate.COVERAGE -> p.coverage >= t.minCoverage
            Gate.SCREEN_WIDTH -> p.screenWidthFrac >= t.minScreenWidthFrac
            Gate.BULL_WIDTH -> p.bullWidthFrac >= t.minBullWidthFrac
            Gate.GLARE -> p.glareOk
            Gate.RING_EVIDENCE -> p.contentOk
            // MERK FORTEGNET: edge_cut == true er det daarlige utfallet.
            Gate.EDGE_CUT -> !p.edgeCut
            Gate.STABLE -> p.stable
        }
    }

    /** Portene som stoppet denne framen. Tom naar ROI ikke ble funnet. */
    fun blocked(p: BestefarCore.FrameProbe, t: BestefarCore.Params): List<Gate> =
        if (!p.roiFound) emptyList()
        else Gate.entries.filter { !pass(it, p, t) }
}

/**
 * Port-sammendrag for én scan-oekt — `gate_summary` i donasjonen
 * (`backend/KONTRAKT.md` par. 3, B-57).
 *
 * **Tellingen gaar fra scan-skjermen aapnes til bildet tas** (eiers bestilling
 * 2026-12-31). Det er noe annet enn tidsgrensens vindu, som armes ved foerste
 * gatede frame: her skal kameraets oppstartstid vaere med, fordi sammendraget
 * beskriver hva BRUKEREN stod og ventet paa.
 *
 * **Tellekonvensjonen maa staa skrevet** — serveren validerer form, ikke
 * sammenheng, og sier selv at tallene maa leses med forbehold om hvordan
 * klienten teller:
 *
 * - `frames` er alle frames som ble matet til kjernen, ogsaa de uten ROI.
 *   Portrett-frames droppes foer feed og telles ikke.
 * - `blocked` teller bare frames MED ROI. En frame uten ROI har ingen maalinger
 *   og kan ikke tilskrives en port.
 * - En frame som felles av flere porter telles i **hver** av dem. Summen av
 *   `blocked` kan derfor overstige `frames`.
 * - En avslaatt port utelates helt. «Porten stoppet null» og «porten var av»
 *   er to ulike opplysninger, og `0` ville sagt det foerste.
 */
class GateSummary(private val params: BestefarCore.Params, private val startMs: Long) {

    private var frames = 0
    private val counts = IntArray(Gates.Gate.entries.size)

    /** Kalles per frame paa analysetraaden; [toJson] leses paa hovedtraaden. */
    @Synchronized
    fun add(probe: BestefarCore.FrameProbe) {
        frames++
        Gates.blocked(probe, params).forEach { counts[it.ordinal]++ }
    }

    /**
     * Sammendraget som JSON-tekst, eller null naar ingen frames ble matet —
     * `frames: 0` ville vaert en maaling vi ikke har gjort.
     */
    @Synchronized
    fun toJson(nowMs: Long): String? {
        if (frames == 0) return null
        val blocked = JSONObject()
        Gates.Gate.entries.forEach { g ->
            if (Gates.enabled(g, params)) blocked.put(g.wire, counts[g.ordinal])
        }
        return JSONObject().apply {
            put("frames", frames)
            // Negative tall gir 422. Klokka kan i prinsippet gaa bakover
            // (brukeren stiller den, eller sommertid) - da er 0 riktigere enn
            // en tapt donasjon.
            put("duration_ms", (nowMs - startMs).coerceAtLeast(0L))
            put("blocked", blocked)
        }.toString()
    }
}
