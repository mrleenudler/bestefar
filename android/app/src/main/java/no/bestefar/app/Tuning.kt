package no.bestefar.app

import android.content.Context
import org.json.JSONObject

/**
 * Tersklene i auto-capture, justerbare i appen (issue #17, AAP-K1).
 *
 * **Hvorfor dette finnes:** tersklene er UKALIBRERTE startverdier, og en
 * banerunde har reell kostnad i tid. Maatte hver terskelkombinasjon proeves med
 * et nytt bygg, ville kalibreringen krevd en PC paa banen — og den finnes ikke
 * der. Her kan verdiene endres mellom to serier.
 *
 * **Bare avvik lagres.** Kjernen eier defaultverdiene og rekalibrerer dem
 * (`min_screen_width_frac` gikk 0,90 -> 0,55 i 1.1.0). Lagret vi alle tretten,
 * ville et felt ingen har roert fryst paa gammel verdi ved neste kjerneversjon,
 * uten at noe sa fra. Et felt uten overstyring foelger kjernen.
 *
 * Verdiene er **unntatt sikkerhetskopien** ([Store.neverBackedUp]): en
 * kalibrering hoerer til telefonen den ble maalt paa, og en gjenoppretting
 * skal ikke kunne endre capture-oppfoerselen paa en annen telefon i stillhet.
 */
object Tuning {

    const val PREF_KEY = "acParamsOverride"

    /**
     * Feltnavn, i samme rekkefoelge som [BestefarCore.Params.toArray].
     *
     * Dette er **identifikatorer**, ikke brukertekst: de er noekler i lagringen,
     * kolonnenavn i probe-loggens hode, og de samme navnene som staar i
     * `bestefar_ffi.h`. En oversatt variant ville gjort loggen uleselig mot
     * kjernens egen dokumentasjon. Den norske glosen ligger i [LABELS].
     */
    val KEYS = arrayOf(
        "stability_frames", "stability_max_move_frac", "min_sharpness",
        "max_clip_lo_frac", "max_clip_hi_frac", "min_coverage",
        "min_screen_width_frac", "min_bull_width_frac", "max_glare_frac",
        "frame_margin_frac", "probe_max_side", "min_ring_evidence",
        "block_edge_cut")

    /** Kort forklaring per felt, vist under identifikatoren i dialogen. */
    val LABELS = intArrayOf(
        R.string.tune_stability_frames, R.string.tune_stability_move,
        R.string.tune_sharpness, R.string.tune_clip_lo, R.string.tune_clip_hi,
        R.string.tune_coverage, R.string.tune_screen_width,
        R.string.tune_bull_width, R.string.tune_glare, R.string.tune_margin,
        R.string.tune_probe_side, R.string.tune_ring_evidence,
        R.string.tune_block_edge_cut)

    /** Felt som er hele tall (vises uten desimaler, leses med toInt). */
    private val INTEGER = setOf(0, 10, 12)

    fun isInteger(i: Int) = i in INTEGER

    /** Kjernens egne defaults. Kastes ikke videre — kjernen eier dem. */
    fun defaults(): BestefarCore.Params = BestefarCore.defaultParams()

    /** Lagrede avvik fra kjernens defaults, noekkel -> verdi. */
    fun overrides(ctx: Context): Map<String, Double> {
        val raw = Store.get(ctx).acParamsOverride
        if (raw.isEmpty()) return emptyMap()
        return try {
            val o = JSONObject(raw)
            KEYS.filter { o.has(it) }.associateWith { o.getDouble(it) }
        } catch (_: Exception) {
            emptyMap()   // korrupt verdi -> kjernens defaults, ikke krasj
        }
    }

    /** Tersklene som faktisk gjelder: kjernens defaults med avvikene paa. */
    fun effective(ctx: Context): BestefarCore.Params {
        val over = overrides(ctx)
        if (over.isEmpty()) return defaults()
        val v = defaults().toArray()
        KEYS.forEachIndexed { i, k -> over[k]?.let { v[i] = it } }
        return BestefarCore.Params.fromArray(v)
    }

    /**
     * Lagre nye verdier. Et felt som er lik kjernens default fjernes fra
     * lagringen framfor aa skrives — se klassekommentaren.
     * Returnerer antall felter som nå avviker.
     */
    fun save(ctx: Context, values: DoubleArray): Int {
        val def = defaults().toArray()
        val o = JSONObject()
        var n = 0
        KEYS.forEachIndexed { i, k ->
            if (values[i] != def[i]) { o.put(k, values[i]); n++ }
        }
        Store.get(ctx).acParamsOverride = if (n == 0) "" else o.toString()
        return n
    }

    fun reset(ctx: Context) {
        Store.get(ctx).acParamsOverride = ""
    }

    /** «0,07» / «6» — samme formatering i dialogen og i loggens hode. */
    fun format(i: Int, value: Double): String =
        if (isInteger(i)) value.toInt().toString()
        else java.math.BigDecimal(value).setScale(4, java.math.RoundingMode.HALF_UP)
            .stripTrailingZeros().toPlainString()
}
