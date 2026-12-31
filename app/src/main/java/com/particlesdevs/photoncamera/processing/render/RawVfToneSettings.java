package com.particlesdevs.photoncamera.processing.render;

import com.particlesdevs.photoncamera.app.PhotonCamera;
import com.particlesdevs.photoncamera.api.Settings;
import com.particlesdevs.photoncamera.util.Log;

import java.util.Locale;
import java.util.Map;

/**
 * Java-side snapshot of the native tone tunables the stills pipeline reads
 * (PostPipeline tone selection, Initial/ModernInitial coefficients,
 * AutoExposureCurve parameters), for the RAW viewfinder which renders on
 * GL instead of Vulkan. Keys follow TunableSettingsAdapter naming
 * ("pref_tunable_&lt;group&gt;_&lt;field&gt;", lowercased); defaults mirror the C++
 * struct defaults so a missing key degrades to stills defaults.
 */
public final class RawVfToneSettings {
    private static final String TAG = "RawVfTone";

    /** 0 = off (linear passthrough), 1 = curve (Initial), 2 = modern. */
    public int toneModel = 1;
    public float saturation = 1f;
    public float contrast = 0f;
    public float shadows = 0f;
    /** Live viewfinder-slider highlights trim (transient, never persisted). */
    public float highlights = 0f;

    // Initial (curve pipeline)
    public float tonemapX1 = 0f;
    public float tonemapX2 = 2.125f;
    public float tonemapX3 = -1.333f;
    public float saturationRed = 1f;
    public float toneMix = 0.5f;

    // ModernInitial
    public float highlightRange = 1f;
    public float baseContrast = 0f;

    // Local Laplacian (finder Tier-B: optimized pyramid in MainRenderer)
    public boolean llfEnable = true;
    public float llfDetail = 0.2f;
    public float llfHighlights = 0f;
    public float llfShadows = 0f;
    public float llfMidtone = 0.5f;
    /** LLF mode: 0 original, 1 vv, 2 exact, 3 color (matches stills enum). */
    public int llfMode = 0;
    public float llfChromaGainCap = 4f;
    public float llfChromaFadeLuma = 0.02f;

    /** True when the LLF remap is the identity curve (pyramid can be skipped). */
    public boolean llfIsIdentity() {
        return llfDetail == 0f && llfShadows == 1f && llfHighlights == 1f;
    }

    /** 512x24 remap LUT (value x anchor), row-major by anchor — mirrors stills remapLut(). */
    public float[] llfLut() {
        final int anchors = 24, samples = 512;
        float sigma = Math.max(0.001f, Math.min(1f, llfMidtone));
        float[] values = new float[samples * anchors];
        for (int k = 0; k < anchors; k++) {
            float anchor = (k + .5f) / anchors;
            for (int i = 0; i < samples; i++) {
                float c = (float) i / (samples - 1) - anchor;
                float slope = c > 0 ? llfShadows : llfHighlights;
                float d = Math.abs(c), w = Math.min(d / (2 * sigma), 1.f);
                float v = d > 2 * sigma ? sigma + slope * (d - sigma)
                        : sigma * 2 * (1 - w) * w + w * w * (sigma + sigma * slope);
                v = anchor + (c > 0 ? v : -v) + llfDetail * c * (float) Math.exp(-c * c / (2 * sigma * sigma / 3));
                values[k * samples + i] = v;
            }
        }
        return values;
    }

    // Bayer2Float opposed highlight inpainting (finder point branch)
    public boolean hlInpaintOpposed = true;
    public float hlClip = 0.9f;

    // ABLC (auto black level; finder approximation from curve histogram)
    public boolean ablcEnable = true;
    public int ablcHistSize = 256;
    public float ablcNoiseEV = 0f;
    public float ablcMinExposureMpy = 4f;
    public float ablcMaxEV = 10f;

    // AutoExposureCurve
    public int aeHistSize = 256;
    public float aeTarget = 128f;
    public float aeNoiseMax = 0.03f;
    public float aeGainMax = 9f;
    public boolean aeEnableWP = true;
    public float aeWhiteApply = 0.8f;
    public float aeFillCoefficient = 0.99f;
    public float aeApplyGammaMix = 0.05f;
    public boolean aeHighlightCompression = true;
    public float aeKneeMax = 0.9f;
    public float aeKneeMin = 0.55f;
    public float aeKneeRef = 0.1f;
    public float aeClipTolerance = 0.03f;
    public boolean aeAdaptiveWP = true;

    public static RawVfToneSettings read() {
        RawVfToneSettings t = new RawVfToneSettings();
        try {
            Settings s = PhotonCamera.getSettings();
            if (s != null) {
                t.saturation = (float) s.saturation;
                t.contrast = (float) s.contrastMpy;
                t.shadows = s.effectiveShadows();
                t.highlights = s.liveHighlights;
            }
            if (PhotonCamera.getSettingsManagerStatic() == null) return t;
            Map<String, ?> prefs = PhotonCamera.getSettingsManagerStatic()
                    .getDefaultPreferences().getAll();
            t.toneModel = toneModel(prefs.get("pref_tunable_postpipeline_tonepipeline"));
            t.tonemapX1 = num(prefs, "pref_tunable_initial_tonemapx1", t.tonemapX1);
            t.tonemapX2 = num(prefs, "pref_tunable_initial_tonemapx2", t.tonemapX2);
            t.tonemapX3 = num(prefs, "pref_tunable_initial_tonemapx3", t.tonemapX3);
            t.saturationRed = num(prefs, "pref_tunable_initial_saturationred", t.saturationRed);
            t.toneMix = num(prefs, "pref_tunable_initial_tonemix", t.toneMix);
            t.llfEnable = bool(prefs, "pref_tunable_locallaplacian2_enabled", t.llfEnable);
            t.llfDetail = num(prefs, "pref_tunable_locallaplacian2_detail", t.llfDetail);
            t.llfHighlights = num(prefs, "pref_tunable_locallaplacian2_highlights", t.llfHighlights);
            t.llfShadows = num(prefs, "pref_tunable_locallaplacian2_shadows", t.llfShadows);
            t.llfMidtone = num(prefs, "pref_tunable_locallaplacian2_midtone", t.llfMidtone);
            t.llfMode = llfMode(prefs.get("pref_tunable_locallaplacian2_algorithm"), t.llfMode);
            t.llfChromaGainCap = num(prefs, "pref_tunable_locallaplacian2_chromagaincap", t.llfChromaGainCap);
            t.llfChromaFadeLuma = num(prefs, "pref_tunable_locallaplacian2_chromafadeluma", t.llfChromaFadeLuma);
            t.ablcEnable = bool(prefs, "pref_tunable_ablc_enable", t.ablcEnable);
            t.ablcHistSize = Math.max(16, (int) num(prefs, "pref_tunable_ablc_histsize", t.ablcHistSize));
            t.ablcNoiseEV = num(prefs, "pref_tunable_ablc_noiseexposurecompensationev", t.ablcNoiseEV);
            t.ablcMinExposureMpy = num(prefs, "pref_tunable_ablc_minexposurempy", t.ablcMinExposureMpy);
            t.ablcMaxEV = num(prefs, "pref_tunable_ablc_maxev", t.ablcMaxEV);
            t.hlInpaintOpposed = bool(prefs, "pref_tunable_bayer2float_hlinpaintopposed", t.hlInpaintOpposed);
            t.hlClip = num(prefs, "pref_tunable_bayer2float_hlclip", t.hlClip);
            t.highlightRange = num(prefs, "pref_tunable_moderninitial_highlightrange", t.highlightRange);
            t.baseContrast = num(prefs, "pref_tunable_moderninitial_basecontrast", t.baseContrast);
            t.aeHistSize = Math.max(16, (int) num(prefs, "pref_tunable_autoexposurecurve_histsize", t.aeHistSize));
            t.aeTarget = num(prefs, "pref_tunable_autoexposurecurve_target", t.aeTarget);
            t.aeNoiseMax = num(prefs, "pref_tunable_autoexposurecurve_noisemax", t.aeNoiseMax);
            t.aeGainMax = num(prefs, "pref_tunable_autoexposurecurve_gainmax", t.aeGainMax);
            t.aeEnableWP = bool(prefs, "pref_tunable_autoexposurecurve_enablewp", t.aeEnableWP);
            t.aeWhiteApply = num(prefs, "pref_tunable_autoexposurecurve_whiteapply", t.aeWhiteApply);
            t.aeFillCoefficient = num(prefs, "pref_tunable_autoexposurecurve_fillcoefficient", t.aeFillCoefficient);
            t.aeApplyGammaMix = num(prefs, "pref_tunable_autoexposurecurve_applygammamix", t.aeApplyGammaMix);
            t.aeHighlightCompression = bool(prefs, "pref_tunable_autoexposurecurve_highlightcompression", t.aeHighlightCompression);
            t.aeKneeMax = num(prefs, "pref_tunable_autoexposurecurve_kneemax", t.aeKneeMax);
            t.aeKneeMin = num(prefs, "pref_tunable_autoexposurecurve_kneemin", t.aeKneeMin);
            t.aeKneeRef = num(prefs, "pref_tunable_autoexposurecurve_kneeref", t.aeKneeRef);
            t.aeClipTolerance = num(prefs, "pref_tunable_autoexposurecurve_cliptolerance", t.aeClipTolerance);
            t.aeAdaptiveWP = bool(prefs, "pref_tunable_autoexposurecurve_adaptivewhitepointenable", t.aeAdaptiveWP);
        } catch (Exception e) {
            Log.w(TAG, "tone settings read failed, using defaults", e);
        }
        return t;
    }

    private static int llfMode(Object v, int dflt) {
        if (v instanceof Number) {
            int n = ((Number) v).intValue();
            return n >= 0 && n <= 3 ? n : dflt;
        }
        if (v != null) {
            String s = String.valueOf(v).trim().toLowerCase(Locale.ROOT);
            try {
                int n = Integer.parseInt(s);
                return n >= 0 && n <= 3 ? n : dflt;
            } catch (NumberFormatException ignored) {
            }
            if (s.contains("color protection")) return s.contains("low halo") ? 1 : 3;
            if (s.contains("low halo")) return 2;
            if (s.contains("classic")) return 0;
        }
        return dflt;
    }

    private static int toneModel(Object v) {
        if (v instanceof Number) {
            int n = ((Number) v).intValue();
            return n == 1 ? 2 : (n == 2 ? 0 : 1); // entry order: curve, new, off
        }
        if (v != null) {
            String s = String.valueOf(v).trim().toLowerCase(Locale.ROOT);
            if (s.equals("new") || s.contains("modern")) return 2;
            if (s.equals("off")) return 0;
        }
        return 1;
    }

    private static float num(Map<String, ?> prefs, String key, float dflt) {
        Object v = prefs.get(key);
        if (v instanceof Number) return ((Number) v).floatValue();
        if (v instanceof String) {
            try { return Float.parseFloat(((String) v).trim()); } catch (Exception ignored) {}
        }
        if (v instanceof Boolean) return (Boolean) v ? 1f : 0f;
        return dflt;
    }

    private static boolean bool(Map<String, ?> prefs, String key, boolean dflt) {
        Object v = prefs.get(key);
        if (v instanceof Boolean) return (Boolean) v;
        if (v instanceof Number) return ((Number) v).doubleValue() != 0;
        if (v instanceof String) {
            String s = ((String) v).trim();
            if (s.equalsIgnoreCase("true")) return true;
            if (s.equalsIgnoreCase("false")) return false;
            try { return Double.parseDouble(s) != 0; } catch (Exception ignored) {}
        }
        return dflt;
    }
}
