package com.particlesdevs.photoncamera.processing.render;

import static org.junit.Assert.assertTrue;

import org.junit.Test;

public class RawVfExposureCurveTest {

    /** Packs a float into half-float bits (test helper). */
    private static short half(float v) {
        int bits = Float.floatToRawIntBits(v);
        int sign = (bits >> 16) & 0x8000;
        int exp = ((bits >> 23) & 0xFF) - 112;
        int mant = bits & 0x7FFFFF;
        if (exp <= 0) return (short) sign; // flush subnormals to zero; tests use normal values
        if (exp >= 31) return (short) (sign | 0x7C00);
        return (short) (sign | (exp << 10) | (mant >> 13));
    }

    private static short[] constantFrame(int w, int h, float r, float g, float b) {
        short[] px = new short[w * h * 4];
        for (int i = 0; i < w * h; i++) {
            px[i * 4] = half(r);
            px[i * 4 + 1] = half(g);
            px[i * 4 + 2] = half(b);
            px[i * 4 + 3] = half(1f);
        }
        return px;
    }

    @Test
    public void darkSceneGetsLifted() {
        RawVfToneSettings t = new RawVfToneSettings();
        float[] wp = {0.5f, 1f, 0.55f};
        // Dark neutral frame in B2F domain (values already /WP): raw ~0.09 grey.
        short[] frame = constantFrame(64, 48, 0.18f, 0.09f, 0.16f);
        // Low variance so the noise cap (noiseMax/sqrt(var)) does not pin gain to 1.
        RawVfExposureCurve.Result r = RawVfExposureCurve.compute(frame, 64, 48, wp, 0.0001, 0.0001, t);
        assertTrue(r.curve.length == 1024);
        assertTrue("curve[0] must be 0", r.curve[0] == 0f);
        for (int i = 1; i < r.curve.length; i++) {
            assertTrue("curve must be non-decreasing at " + i, r.curve[i] >= r.curve[i - 1] - 1e-6f);
        }
        assertTrue("curve must stay within 0..1", r.curve[1023] <= 1f);
        // Dark scene: gain > 1 lifts midtones above identity.
        assertTrue("midtones should be lifted, got " + r.curve[512], r.curve[512] > 0.5f);
        assertTrue("adaptive white point must be >= 1", r.adaptiveWhitePoint >= 1f);
        assertTrue("adaptive white point must be finite", Float.isFinite(r.adaptiveWhitePoint));
        assertTrue("blackAdj must be present", r.blackAdjRaw != null && r.blackAdjRaw.length == 3);
        for (float b : r.blackAdjRaw) {
            assertTrue("blackAdj must be >= 0 and bounded", b >= 0f && b < 0.1f);
        }
    }

    @Test
    public void nonFiniteNoiseInputsAreSafe() {
        // Fresh-process stacking model can carry Infinity (frame count not
        // seeded yet); ABLC must degrade to zero offsets, not NaN.
        RawVfToneSettings t = new RawVfToneSettings();
        float[] wp = {0.5f, 1f, 0.55f};
        short[] frame = constantFrame(64, 48, 0.18f, 0.09f, 0.16f);
        RawVfExposureCurve.Result r = RawVfExposureCurve.compute(frame, 64, 48, wp,
                Double.POSITIVE_INFINITY, Double.POSITIVE_INFINITY, t);
        assertTrue(r.blackAdjRaw != null && r.blackAdjRaw.length == 3);
        for (float b : r.blackAdjRaw) {
            assertTrue("blackAdj must be finite and zero when noiseO is non-finite",
                    Float.isFinite(b) && b == 0f);
        }
        for (float v : r.curve) assertTrue("curve must be finite", Float.isFinite(v));
        assertTrue("awp must be finite", Float.isFinite(r.adaptiveWhitePoint));
        // NaN inputs likewise.
        RawVfExposureCurve.Result rn = RawVfExposureCurve.compute(frame, 64, 48, wp,
                Double.NaN, Double.NaN, t);
        for (float b : rn.blackAdjRaw) assertTrue(Float.isFinite(b) && b == 0f);
        for (float v : rn.curve) assertTrue(Float.isFinite(v));
    }

    @Test
    public void buildEvaluateMatchesCompute() {
        // Histogram-split path (used with EMA averaging in the finder) must
        // reproduce the single-shot compute() result.
        RawVfToneSettings t = new RawVfToneSettings();
        float[] wp = {0.5f, 1f, 0.55f};
        short[] frame = constantFrame(64, 48, 0.18f, 0.09f, 0.16f);
        RawVfExposureCurve.Result a = RawVfExposureCurve.compute(frame, 64, 48, wp, 0.0001, 0.0001, t);
        RawVfExposureCurve.Histograms hs = RawVfExposureCurve.buildHistograms(frame, 64, 48, wp, 0.0001, t);
        RawVfExposureCurve.Result b = RawVfExposureCurve.evaluate(hs, wp, 0.0001, 0.0001, t);
        assertTrue(a.curve.length == b.curve.length);
        for (int i = 0; i < a.curve.length; i++) {
            assertTrue("curve mismatch at " + i, Math.abs(a.curve[i] - b.curve[i]) < 1e-6f);
        }
        assertTrue(Math.abs(a.adaptiveWhitePoint - b.adaptiveWhitePoint) < 1e-6f);
        for (int c = 0; c < 3; c++) {
            assertTrue(Math.abs(a.blackAdjRaw[c] - b.blackAdjRaw[c]) < 1e-6f);
        }
    }

    @Test
    public void emptyFrameIsSafe() {
        RawVfToneSettings t = new RawVfToneSettings();
        short[] frame = new short[16 * 16 * 4];
        RawVfExposureCurve.Result r = RawVfExposureCurve.compute(frame, 16, 16,
                new float[]{1f, 1f, 1f}, 0.001, 0.001, t);
        assertTrue(r.curve[0] == 0f);
        for (float v : r.curve) assertTrue(v >= 0f && v <= 1f);
    }
}
