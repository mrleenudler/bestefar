// JNI-bro: Kotlin <-> bestefar_ffi.h. Flat-array-protokoll for resultater
// (enkel, ABI-stabil); parsing skjer i BestefarCore.kt — hold de to i synk.
#include <jni.h>

#include <vector>

#include "bestefar/bestefar_ffi.h"

namespace {

// Parameter-protokoll (holdes i synk med BestefarCore.Params):
// [0]=stability_frames [1]=stability_max_move_frac [2]=min_sharpness
// [3]=max_clip_lo_frac [4]=max_clip_hi_frac [5]=min_coverage
// [6]=min_screen_width_frac [7]=min_bull_width_frac [8]=max_glare_frac
// [9]=frame_margin_frac [10]=probe_max_side [11]=min_ring_evidence
// [12]=block_edge_cut
constexpr jsize kParamCount = 13;

// Probe-protokollen (rekkefoelgen staar ved nativeAutoCaptureFeed under).
constexpr jsize kProbeCount = 20;

void params_from_array(const jdouble* v, BfAutoCaptureParams* p) {
    p->stability_frames = static_cast<int32_t>(v[0]);
    p->stability_max_move_frac = v[1];
    p->min_sharpness = v[2];
    p->max_clip_lo_frac = v[3];
    p->max_clip_hi_frac = v[4];
    p->min_coverage = v[5];
    p->min_screen_width_frac = v[6];
    p->min_bull_width_frac = v[7];
    p->max_glare_frac = v[8];
    p->frame_margin_frac = v[9];
    p->probe_max_side = static_cast<int32_t>(v[10]);
    p->min_ring_evidence = v[11];
    p->block_edge_cut = static_cast<int32_t>(v[12]);
}

// Resultat-serialisering (holdes i synk med BestefarCore.kt):
// [0]=status [1]=n_hits [2]=sum_decimal [3]=sum_integer [4]=confidence
// [5]=n_rings [6]=timestamp_ms, deretter per treff 7 verdier:
// x, y, r_rel, theta, decimal, integer, detect_score
std::vector<jdouble> serialize(const BfResult& r) {
    std::vector<jdouble> v;
    v.reserve(7 + r.n_hits * 7);
    v.push_back(r.status);
    v.push_back(r.n_hits);
    v.push_back(r.sum_decimal);
    v.push_back(r.sum_integer);
    v.push_back(r.confidence);
    v.push_back(r.n_rings);
    v.push_back(static_cast<jdouble>(r.timestamp_ms));
    for (int i = 0; i < r.n_hits; ++i) {
        const BfHit& h = r.hits[i];
        v.push_back(h.x_px); v.push_back(h.y_px);
        v.push_back(h.r_rel); v.push_back(h.theta);
        v.push_back(h.decimal); v.push_back(h.integer);
        v.push_back(h.detect_score);
    }
    return v;
}

} // namespace

extern "C" {

// analyze(data, w, h, stride, format, tsMs) -> double[] (se serialize)
JNIEXPORT jdoubleArray JNICALL
Java_no_bestefar_app_BestefarCore_nativeAnalyze(JNIEnv* env, jobject /*thiz*/,
                                                jbyteArray data, jint w, jint h,
                                                jint stride, jint format, jlong tsMs) {
    jbyte* buf = env->GetByteArrayElements(data, nullptr);
    BfImage img{reinterpret_cast<const uint8_t*>(buf), w, h, stride, format};
    BfResult res;
    bf_analyze(&img, tsMs, &res);
    env->ReleaseByteArrayElements(data, buf, JNI_ABORT);

    const auto v = serialize(res);
    jdoubleArray out = env->NewDoubleArray(static_cast<jsize>(v.size()));
    env->SetDoubleArrayRegion(out, 0, static_cast<jsize>(v.size()), v.data());
    return out;
}

JNIEXPORT jstring JNICALL
Java_no_bestefar_app_BestefarCore_nativeVersion(JNIEnv* env, jobject) {
    return env->NewStringUTF(bf_version());
}

// create(params) -> handle. params == null gir kjernens egne defaults; ellers
// kParamCount verdier i rekkefoelgen over. En for kort array ignoreres (defaults)
// framfor aa lese utenfor bufferet.
JNIEXPORT jlong JNICALL
Java_no_bestefar_app_BestefarCore_nativeAutoCaptureCreate(JNIEnv* env, jobject,
                                                          jdoubleArray params) {
    if (params == nullptr || env->GetArrayLength(params) < kParamCount)
        return reinterpret_cast<jlong>(bf_autocapture_create(nullptr));
    BfAutoCaptureParams p;
    // Start fra kjernens defaults: en framtidig ny parameter som klienten
    // ikke kjenner, skal arve sin default - ikke staa uinitialisert.
    bf_autocapture_default_params(&p);
    jdouble* v = env->GetDoubleArrayElements(params, nullptr);
    params_from_array(v, &p);
    env->ReleaseDoubleArrayElements(params, v, JNI_ABORT);
    return reinterpret_cast<jlong>(bf_autocapture_create(&p));
}

// Kjernens egne defaultverdier, slik at klienten kan vise «120 >= 40» uten aa
// duplisere tersklene (de er UKALIBRERTE og endres i kjernen, AAP-K1).
JNIEXPORT jdoubleArray JNICALL
Java_no_bestefar_app_BestefarCore_nativeAutoCaptureDefaults(JNIEnv* env, jobject) {
    BfAutoCaptureParams p;
    bf_autocapture_default_params(&p);
    const jdouble v[kParamCount] = {
        static_cast<jdouble>(p.stability_frames), p.stability_max_move_frac,
        p.min_sharpness, p.max_clip_lo_frac, p.max_clip_hi_frac, p.min_coverage,
        p.min_screen_width_frac, p.min_bull_width_frac, p.max_glare_frac,
        p.frame_margin_frac, static_cast<jdouble>(p.probe_max_side),
        p.min_ring_evidence, static_cast<jdouble>(p.block_edge_cut)};
    jdoubleArray out = env->NewDoubleArray(kParamCount);
    env->SetDoubleArrayRegion(out, 0, kParamCount, v);
    return out;
}

JNIEXPORT void JNICALL
Java_no_bestefar_app_BestefarCore_nativeAutoCaptureDestroy(JNIEnv*, jobject, jlong handle) {
    bf_autocapture_destroy(reinterpret_cast<BfAutoCapture*>(handle));
}

// feed(handle, yPlane, w, h, stride) -> double[20]:
// [roi_found, sharpness, clip_lo, clip_hi, coverage, stable, quality_ok,
//  should_capture, roi_x, roi_y, screen_width_frac, size_ok,
//  bull_width_frac, glare_frac, glare_ok, ring_evidence, content_ok,
//  edge_cut, roi_w, roi_h]
// (holdes i synk med BestefarCore.kt)
//
// Nye felter staar BAKERST med vilje: indeksene 0-14 er uendret siden kjerne
// 1.0 og 0-17 siden 1.1.0, saa en eldre leser av protokollen er fortsatt
// korrekt - den ser bare ikke de nye feltene. [15]-[17] kom med kjerne 1.1.0
// (issue #16); [18]-[19] med v0.38 (issue #17).
//
// ROI-boksen er delt over tre indekser av samme grunn: [8] og [9] ER quad[0]
// og quad[1], altsaa boksens oeverste venstre hjoerne, og har ligget der siden
// kjerne 1.0 under navnet quad_x0/quad_y0. Bredde og hoeyde kunne ikke legges
// ved siden av dem uten aa flytte alt bakenfor. Boksen er aksejustert
// (autocapture.cpp bygger quad av roi_box), saa de fire tallene er hele
// informasjonen - ingenting av quad[2..3] og quad[6..7] gaar tapt.
JNIEXPORT jdoubleArray JNICALL
Java_no_bestefar_app_BestefarCore_nativeAutoCaptureFeed(JNIEnv* env, jobject,
                                                        jlong handle, jbyteArray yPlane,
                                                        jint w, jint h, jint stride) {
    jbyte* buf = env->GetByteArrayElements(yPlane, nullptr);
    BfImage img{reinterpret_cast<const uint8_t*>(buf), w, h, stride, BF_FMT_GRAY8};
    BfFrameProbe probe;
    bf_autocapture_feed(reinterpret_cast<BfAutoCapture*>(handle), &img, &probe);
    env->ReleaseByteArrayElements(yPlane, buf, JNI_ABORT);

    const jdouble v[kProbeCount] = {
        static_cast<jdouble>(probe.roi_found), probe.sharpness,
        probe.clip_lo_frac, probe.clip_hi_frac, probe.coverage,
        static_cast<jdouble>(probe.stable), static_cast<jdouble>(probe.quality_ok),
        static_cast<jdouble>(probe.should_capture), probe.quad[0], probe.quad[1],
        probe.screen_width_frac, static_cast<jdouble>(probe.size_ok),
        probe.bull_width_frac, probe.glare_frac,
        static_cast<jdouble>(probe.glare_ok), probe.ring_evidence,
        static_cast<jdouble>(probe.content_ok),
        static_cast<jdouble>(probe.edge_cut),
        // BR - TL. quad er TL,TR,BR,BL av en aksejustert boks.
        probe.quad[4] - probe.quad[0], probe.quad[5] - probe.quad[1]};
    jdoubleArray out = env->NewDoubleArray(kProbeCount);
    env->SetDoubleArrayRegion(out, 0, kProbeCount, v);
    return out;
}

} // extern "C"
