package no.bestefar.app

/**
 * Kotlin-side av FFI-en. Flat-array-protokollen holdes i synk med
 * jni_bridge.cpp (se serialize() der).
 */
object BestefarCore {
    init {
        System.loadLibrary("bestefar_jni")
    }

    // Statuskoder (= bestefar_ffi.h)
    const val OK = 0
    const val REJECTED_NO_SCREEN = 1
    const val REJECTED_NO_RINGS = 2
    const val REJECTED_INVALID_TARGET = 3
    const val REJECTED_NO_HITS = 4
    const val ERROR_BAD_INPUT = 100
    const val ERROR_INTERNAL = 101

    const val FMT_GRAY8 = 0
    const val FMT_BGR8 = 1
    const val FMT_RGBA8 = 2
    const val FMT_NV21 = 3

    /**
     * Kjernens EGEN versjon (semver, se core/include/bestefar/version.h) —
     * uavhengig av appens BuildConfig.VERSION_NAME. Til bruk som `core_version`
     * i §6-donasjonene (Sync.kt): en kalibreringsmaaling er verdiloes uten aa
     * vite hvilken kjerne som produserte den, og de to versjonstallene bumpes
     * IKKE i takt med hverandre.
     */
    val version: String by lazy { nativeVersion() }

    data class Hit(
        val xPx: Double, val yPx: Double,
        val rRel: Double, val theta: Double,
        val decimal: Double, val integer: Int,
        val detectScore: Double,
    )

    data class AnalyzeResult(
        val status: Int,
        val hits: List<Hit>,
        val sumDecimal: Double,
        val sumInteger: Int,
        val confidence: Double,
        val nRings: Int,
        val timestampMs: Long,
    ) {
        val isOk get() = status == OK
    }

    data class FrameProbe(
        val roiFound: Boolean,
        val sharpness: Double,
        val clipLoFrac: Double,
        val clipHiFrac: Double,
        val coverage: Double,
        val stable: Boolean,
        val qualityOk: Boolean,
        val shouldCapture: Boolean,
        val screenWidthFrac: Double,
        val sizeOk: Boolean,
        val bullWidthFrac: Double,
        val glareFrac: Double,
        val glareOk: Boolean,
        /** Antall konsentriske ring-avvik rundt bullen (kjerne 1.1.0). */
        val ringEvidence: Double,
        /** Innholdsporten: [ringEvidence] >= `min_ring_evidence` (kjerne 1.1.0). */
        val contentOk: Boolean,
        /**
         * Maalomraadet (1-ringen = 3,5 x bull-radius) gaar utenfor framen.
         *
         * MERK FORTEGNET: dette er den ENE verdien i proben der `true` er det
         * daarlige utfallet. Den inngaar i [qualityOk] som `!edge_cut`, og en
         * badge som gaar groenn paa `edge_cut == true` ville pekt paa feil gate
         * naar en capture uteblir.
         */
        val edgeCut: Boolean,
        /**
         * Apparat-ROI-ens boks i KLIENTENS framekoordinater — ikke i den
         * nedskalerte opploesningen kjernen prober paa; kjernen skalerer den
         * tilbake foer den rapporteres (`bestefar_ffi.h`, `quad`-kommentaren).
         *
         * Dette er de eneste maaleverdiene stabilitetskriteriet regnes av:
         * `stable` er «boksens TL og BR har flyttet seg mindre enn
         * `stability_max_move_frac` x framediagonalen gjennom
         * `stability_frames` rammer». Uten boksen i probeloggen er de to
         * parametrene de eneste av tretten som ikke kan replayes offline
         * (issue #17).
         *
         * Gyldig kun naar [roiFound]; ellers staar de paa det kjernen skrev,
         * og kjernen nullstiller sin egen historikk i samme tilfelle.
         */
        val roiX: Double,
        val roiY: Double,
        val roiW: Double,
        val roiH: Double,
    )

    /**
     * Tersklene i auto-capture. Alle er UKALIBRERTE startverdier eid av
     * kjernen (`bestefar_ffi.h`, AAP-K1) — verdiene hentes derfor med
     * [defaultParams] framfor aa skrives av her. En kopi i Kotlin ville drevet
     * fra kjernens egne defaults stille, og da ville badge-teksten «120 >= 40»
     * vist en terskel som ikke er den som gjelder.
     *
     * Feltrekkefoelgen i [toArray] er protokollen mot `jni_bridge.cpp` — hold
     * de to i synk.
     */
    data class Params(
        val stabilityFrames: Double,
        val stabilityMaxMoveFrac: Double,
        val minSharpness: Double,
        val maxClipLoFrac: Double,
        val maxClipHiFrac: Double,
        val minCoverage: Double,
        val minScreenWidthFrac: Double,
        val minBullWidthFrac: Double,
        val maxGlareFrac: Double,
        val frameMarginFrac: Double,
        val probeMaxSide: Double,
        val minRingEvidence: Double,
        val blockEdgeCut: Double,
    ) {
        fun toArray(): DoubleArray = doubleArrayOf(
            stabilityFrames, stabilityMaxMoveFrac, minSharpness, maxClipLoFrac,
            maxClipHiFrac, minCoverage, minScreenWidthFrac, minBullWidthFrac,
            maxGlareFrac, frameMarginFrac, probeMaxSide, minRingEvidence,
            blockEdgeCut)

        companion object {
            fun fromArray(v: DoubleArray) = Params(
                v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9],
                v[10], v[11], v[12])
        }
    }

    /** Kjernens egne defaultverdier. */
    fun defaultParams(): Params = Params.fromArray(nativeAutoCaptureDefaults())

    fun analyze(data: ByteArray, width: Int, height: Int, stride: Int,
                format: Int, timestampMs: Long): AnalyzeResult {
        val v = nativeAnalyze(data, width, height, stride, format, timestampMs)
        val nHits = v[1].toInt()
        val hits = (0 until nHits).map { i ->
            val o = 7 + i * 7
            Hit(v[o], v[o + 1], v[o + 2], v[o + 3], v[o + 4], v[o + 5].toInt(), v[o + 6])
        }
        return AnalyzeResult(
            status = v[0].toInt(),
            hits = hits,
            sumDecimal = v[2],
            sumInteger = v[3].toInt(),
            confidence = v[4],
            nRings = v[5].toInt(),
            timestampMs = v[6].toLong(),
        )
    }

    /**
     * Auto-capture-tilstandsmaskin. Kall destroy() naar ferdig.
     * feed() og close() er synkronisert: analyse-traaden kan ligge i feed()
     * naar activityen destrueres (tilbake-knapp under scan) — foer krasjet
     * det med IllegalStateException / use-after-free.
     */
    class AutoCapture(params: Params? = null) : AutoCloseable {
        private var handle: Long = nativeAutoCaptureCreate(params?.toArray())

        @Synchronized
        fun feed(yPlane: ByteArray, width: Int, height: Int, stride: Int): FrameProbe? {
            if (handle == 0L) return null
            val v = nativeAutoCaptureFeed(handle, yPlane, width, height, stride)
            return FrameProbe(
                roiFound = v[0] > 0.5,
                sharpness = v[1],
                clipLoFrac = v[2],
                clipHiFrac = v[3],
                coverage = v[4],
                stable = v[5] > 0.5,
                qualityOk = v[6] > 0.5,
                shouldCapture = v[7] > 0.5,
                screenWidthFrac = v[10],
                sizeOk = v[11] > 0.5,
                bullWidthFrac = v[12],
                glareFrac = v[13],
                glareOk = v[14] > 0.5,
                ringEvidence = v[15],
                contentOk = v[16] > 0.5,
                edgeCut = v[17] > 0.5,
                // [8] og [9] er boksens oeverste venstre hjoerne (quad[0..1])
                // og har ligget i protokollen siden kjerne 1.0; bredde og
                // hoeyde kom bakerst. Se protokoll-kommentaren i
                // jni_bridge.cpp.
                roiX = v[8],
                roiY = v[9],
                roiW = v[18],
                roiH = v[19],
            )
        }

        @Synchronized
        override fun close() {
            if (handle != 0L) {
                nativeAutoCaptureDestroy(handle)
                handle = 0L
            }
        }
    }

    @JvmStatic private external fun nativeAnalyze(
        data: ByteArray, w: Int, h: Int, stride: Int, format: Int, tsMs: Long): DoubleArray
    @JvmStatic private external fun nativeVersion(): String
    @JvmStatic private external fun nativeAutoCaptureDefaults(): DoubleArray
    @JvmStatic private external fun nativeAutoCaptureCreate(params: DoubleArray?): Long
    @JvmStatic private external fun nativeAutoCaptureDestroy(handle: Long)
    @JvmStatic private external fun nativeAutoCaptureFeed(
        handle: Long, yPlane: ByteArray, w: Int, h: Int, stride: Int): DoubleArray
}
