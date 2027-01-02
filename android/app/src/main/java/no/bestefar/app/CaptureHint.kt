package no.bestefar.app

/**
 * Hvilken tekst scan-skjermen viser, og naar den faar lov til aa bytte
 * (eiers bestilling 2026-12-31).
 *
 * ## Hvorfor dette er en tilstandsmaskin og ikke en `when`
 *
 * Fram til v0.38 ble teksten regnet ut paa nytt for HVER frame, og den kunne
 * derfor bytte tretti ganger i sekundet. Felttesten 2026-12-29 viste hvorfor
 * det er feil: gjenskinnsmaalet svinger over og under terskelen flere ganger
 * per scan (AAP-K7, fire scan med 4-10 terskelkryssinger hver), saa teksten
 * flimret mellom to raad mens brukeren prøvde aa foelge dem. En instruks man
 * ikke rekker aa lese, er ikke en instruks.
 *
 * Tre regler, og alle tre handler om ro:
 *
 * 1. **Ingen tekst de foerste [QUIET_MS] ms.** Kameraet stiller fokus og
 *    eksponering de foerste oeyeblikkene, og maaleverdiene derfra beskriver
 *    kameraet, ikke skiva. Et raad basert paa dem ville vaert gjetning.
 * 2. **Bare to tekster finnes.** Den faste instruksen dekker ogsaa avkuttet
 *    skive og for liten skive — «la skjermen fylle rammen» er svaret paa begge.
 *    Gjenskinn er det ene unntaket, fordi raadet der er et annet (bytt vinkel)
 *    og brukeren ellers ville staatt og flyttet seg naermere mot en refleks som
 *    ikke blir borte av det.
 * 3. **En tekst staar i minst [MIN_SHOW_MS] ms** foer den kan byttes ut.
 *
 * ## Gjenskinnsteksten krever et flertall, ikke et oeyeblikk
 *
 * «Gjenskinn har stoppet bildet i det meste av siste sekund»: av framene i
 * vinduet maa mer enn halvparten vaere stoppet av gjenskinnsporten. Framene
 * kommer jevnt (~30/s), saa en telling av frames er i praksis en maaling av
 * tid — og den har den fordelen at den ikke antar en bildefrekvens.
 */
class CaptureHint(private val startMs: Long) {

    enum class Text { NONE, COMPOSE, GLARE }

    /** (tidspunkt, ble framen stoppet av gjenskinnsporten) for siste sekund. */
    private val window = ArrayDeque<Pair<Long, Boolean>>()
    private var shown = Text.NONE
    private var shownSince = 0L

    /**
     * Mat inn én frame og faa teksten som skal staa naa. [probe] er null naar
     * framen ikke ble maalt (aktiviteten rigges ned) — da teller den ikke.
     *
     * Kalles fra analysetraaden; [shown] leses derfra ogsaa, derfor synkronisert.
     */
    @Synchronized
    fun update(probe: BestefarCore.FrameProbe?, nowMs: Long): Text {
        if (probe != null) {
            // Gjenskinn «stoppet bildet» naar porten feilet paa en frame der
            // det faktisk ble maalt noe. Uten ROI er glare_frac ikke maalt, og
            // en slik frame er verken for eller imot gjenskinn.
            window.addLast(nowMs to (probe.roiFound && !probe.glareOk))
        }
        while (window.isNotEmpty() && nowMs - window.first().first > WINDOW_MS) {
            window.removeFirst()
        }

        if (nowMs - startMs < QUIET_MS) return Text.NONE

        val glareMajority = window.isNotEmpty() &&
            window.count { it.second } * 2 > window.size
        val candidate = if (glareMajority) Text.GLARE else Text.COMPOSE

        if (shown == Text.NONE) {
            // Foerste tekst: ingen minstetid aa vente paa, den har ikke staatt.
            shown = candidate
            shownSince = nowMs
        } else if (candidate != shown && nowMs - shownSince >= MIN_SHOW_MS) {
            shown = candidate
            shownSince = nowMs
        }
        return shown
    }

    companion object {
        /** Stillhet etter at skjermen aapnes. */
        const val QUIET_MS = 2_000L

        /** Hvor lenge en tekst minst skal staa foer den kan byttes. */
        const val MIN_SHOW_MS = 1_000L

        /** Vinduet gjenskinnsflertallet maales over. */
        const val WINDOW_MS = 1_000L
    }
}
