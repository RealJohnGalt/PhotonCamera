package com.particlesdevs.photoncamera.processing.render;

/**
 * Java port of the stills AutoExposureCurve estimator
 * (postpipeline/nodes/AutoExposureCurve.cpp) for the RAW viewfinder.
 * Input is a linear RGBA16F readback in the Bayer2Float domain
 * (raw normalized by the neutral point, lens shading applied);
 * binning mirrors the Halide histogram (value * inverse * (bins-1)).
 *
 * Split into buildHistograms/evaluate so the caller can EMA-average
 * histogram counts across readbacks (stills estimate from the merged
 * burst histogram; a single noisy finder frame biases both the curve
 * gain and the ABLC percentile). Counts are float for EMA support.
 */
public final class RawVfExposureCurve {

    public static final class Result {
        public final float[] curve; // 1024 samples, 0..1
        /** Raw per-evaluation adaptive white point (unclamped; caller filters temporally). */
        public final float adaptiveWhitePoint;
        /** Per-channel black offsets in the raw-normalized domain (ABLC approx). */
        public final float[] blackAdjRaw;

        Result(float[] curve, float adaptiveWhitePoint, float[] blackAdjRaw) {
            this.curve = curve;
            this.adaptiveWhitePoint = adaptiveWhitePoint;
            this.blackAdjRaw = blackAdjRaw;
        }
    }

    public static final class Histograms {
        public final float[] hist;     // 3*n curve histogram counts
        public final float[] ablcHist; // 3*ab ABLC histogram counts, or null
        public final int n, ab;

        public Histograms(float[] hist, float[] ablcHist, int n, int ab) {
            this.hist = hist;
            this.ablcHist = ablcHist;
            this.n = n;
            this.ab = ab;
        }
    }

    private RawVfExposureCurve() {}

    private static float encode(float x) {
        return x <= 0.0031308f ? x * 12.92f : 1.055f * (float) Math.pow(x, 1.0 / 2.4) - 0.055f;
    }

    private static float reinhard(float v, float white) {
        return v * (1.f + v / (white * white)) / (1.f + v);
    }

    private static float mix(float a, float b, float t) {
        return a * (1.f - t) + b * t;
    }

    /** Half-float bits -> float (matches HwBufferTex halfToFloatH). */
    static float halfToFloat(int h) {
        int exp = (h >> 10) & 31;
        if (exp == 0) return (h & 1023) * 0x1p-24f;
        int raw = ((h & 0x8000) << 16) | ((exp + 112) << 23) | ((h & 1023) << 13);
        return Float.intBitsToFloat(raw);
    }

    private static float[] extents(float[] whitePoint) {
        float[] extent = new float[3];
        for (int c = 0; c < 3; c++) {
            float wp = whitePoint != null && whitePoint.length > c ? whitePoint[c] : 1f;
            extent[c] = wp > 0 && wp < 1 ? 1.f / wp : 1.f;
        }
        float gExtent = (float) Math.pow((Math.cbrt(extent[0]) + Math.cbrt(extent[2])) * .5, 3);
        extent[1] = Math.max(extent[1], gExtent);
        return extent;
    }

    private static final class Estimate {
        float gain, white;
    }

    private static Estimate estimate(float[] hist, float[] mapped, int n, RawVfToneSettings t, double variance) {
        double total = 0;
        for (float v : hist) total += v;
        float sum = 0;
        double count = 0;
        for (int i = 0; i < n - 1 && count <= total * t.aeFillCoefficient; ++i) {
            float weighted = 0;
            for (int c = 0; c < 3; ++c) {
                float h = hist[c * n + i];
                weighted += h * Math.min(mapped[c * n + i], (float) (n - 1));
                count += h;
            }
            sum += weighted;
        }
        float target = (n / 256.f) * t.aeTarget;
        float avg = count > 0 ? sum / (float) count : target;
        float gain = Math.min(target / Math.max(avg, 1e-4f),
                Math.min(t.aeGainMax, Math.max(1.f, (float) (t.aeNoiseMax / Math.sqrt(Math.max(variance, 1e-12))))));
        float white = Float.MAX_VALUE;
        for (int c = 0; c < 3; ++c) {
            double mass = 0;
            for (int i = 0; i < n; i++) mass += hist[c * n + i];
            count = 0;
            sum = 0;
            float lo = Math.max(n * 2.f / 3.f, n / (gain + .001f));
            for (int i = n - 1; i > lo; --i) {
                float h = hist[c * n + i];
                sum += h * mapped[c * n + i];
                count += h;
                if (count > mass * .005f) break;
            }
            white = Math.min(white, (count > 0 ? sum / (float) count : n - 1.f) / n);
        }
        Estimate e = new Estimate();
        e.gain = gain;
        e.white = white;
        return e;
    }

    /** Builds curve + ABLC histograms from one linear readback. */
    public static Histograms buildHistograms(short[] halfRgba, int w, int h, float[] whitePoint,
                                             double noiseO, RawVfToneSettings t) {
        int n = Math.max(16, Math.min(1024, t.aeHistSize));
        float[] extent = extents(whitePoint);
        float[] inverse = new float[3];
        for (int c = 0; c < 3; c++) inverse[c] = 1.f / extent[c];

        double safeNoiseO = Double.isFinite(noiseO) && noiseO > 0 ? noiseO : 0.0;
        int ab = Math.max(16, Math.min(1024, t.ablcHistSize));
        float[] hist = new float[3 * n];
        // ABLC histogram (own noise-scaled binning, cf. ABLC.cpp): bins over
        // value*gain + 4*noise*gain offset, in the B2F domain of the readback.
        float[] ablcHist = t.ablcEnable && safeNoiseO > 0 ? new float[3 * ab] : null;
        double ablcNoise = Math.sqrt(safeNoiseO) * Math.pow(2.0, t.ablcNoiseEV);
        double ablcFloor = Math.pow(2.0, -t.ablcMaxEV);
        double ablcGain = 1.0 / (16.0 * ablcNoise + ablcFloor);
        int pixels = Math.min(w * h, halfRgba.length / 4);
        for (int p = 0; p < pixels; p++) {
            int base = p * 4;
            for (int c = 0; c < 3; c++) {
                float v0 = halfToFloat(halfRgba[base + c] & 0xFFFF);
                float v = v0 * inverse[c] * (n - 1);
                int bin = (int) v;
                if (bin < 0) bin = 0;
                else if (bin >= n) bin = n - 1;
                hist[c * n + bin]++;
                if (ablcHist != null) {
                    int abin = (int) (ablcGain * (ab - 1) * (v0 + 4.0 * ablcNoise));
                    if (abin < 0) abin = 0;
                    else if (abin >= ab) abin = ab - 1;
                    ablcHist[c * ab + abin]++;
                }
            }
        }
        return new Histograms(hist, ablcHist, n, ab);
    }

    /**
     * @param variance noise variance as in stills (noiseS*.5 + noiseO)
     * @param noiseO single-frame offset variance (ABLC noise term)
     */
    public static Result evaluate(Histograms hs, float[] whitePoint,
                                  double variance, double noiseO, RawVfToneSettings t) {
        int n = hs.n;
        int ab = hs.ab;
        float[] extent = extents(whitePoint);
        float[] hist = hs.hist;

        // Sanitize noise inputs: a non-finite model (fresh-process stacking
        // model before the frame count is seeded) must never reach the
        // ABLC math (Inf*0 = NaN black offsets = black finder).
        if (!Double.isFinite(variance)) variance = 0.001;
        double safeNoiseO = Double.isFinite(noiseO) && noiseO > 0 ? noiseO : 0.0;
        double ablcNoise = Math.sqrt(safeNoiseO) * Math.pow(2.0, t.ablcNoiseEV);
        double ablcFloor = Math.pow(2.0, -t.ablcMaxEV);
        double ablcGain = 1.0 / (16.0 * ablcNoise + ablcFloor);

        float[] blackAdjRaw = new float[3];
        if (hs.ablcHist != null && safeNoiseO > 0) {
            float[] ablcHist = hs.ablcHist;
            for (int c = 0; c < 3; c++) {
                double total = 0;
                for (int i = 0; i < ab; i++) total += ablcHist[c * ab + i];
                double target = total / 100;
                double sum = 0;
                for (int i = 0; i < ab; i++) {
                    sum += ablcHist[c * ab + i];
                    if (sum >= target) {
                        double black = (double) i / (ab - 1) - (4.0 - 2.326) * ablcNoise * ablcGain;
                        double hi = t.ablcMinExposureMpy * (ablcNoise + ablcFloor) * ablcGain;
                        double blackB2F = Math.max(0.0, Math.min(black, hi)) / ablcGain;
                        float wp = whitePoint != null && whitePoint.length > c ? whitePoint[c] : 1f;
                        blackAdjRaw[c] = (float) (blackB2F * wp);
                        break;
                    }
                }
            }
        }

        float adaptiveWP = 1f;
        float[] mapped = new float[3 * n];
        Estimate scene = null;
        for (int pass = 0; pass < 2; pass++) {
            for (int c = 0; c < 3; c++) {
                for (int i = 0; i < n; i++) {
                    mapped[c * n + i] = encode((i + .5f) / (n - 1) * extent[c] / adaptiveWP) * (n - 1);
                }
            }
            scene = estimate(hist, mapped, n, t, variance);
            if (pass == 0 && t.aeAdaptiveWP && t.aeEnableWP && scene.white > 1) {
                // No hard clamp here: the caller temporally median-filters
                // the raw estimate (stills are unclamped but stable via the
                // merged histogram; histogram averaging + median gives the
                // finder equivalent stability without the <=2 bright bias).
                adaptiveWP = (float) Math.pow((scene.white + .055f) / 1.055f, 2.4f);
                continue;
            }
            break;
        }

        float gain = scene.gain, left = 0, right = 0;
        for (int i = 0; i < n; i++) {
            float v = (float) i / (n - 1) * gain;
            left += Math.min(v, 1.f);
            right += reinhard(v, gain);
        }
        if (right > 1e-9f) gain *= left / right;
        float white = t.aeEnableWP ? mix(gain, scene.white * gain, t.aeWhiteApply) : gain;

        float knee = 1f;
        if (t.aeHighlightCompression) {
            double clipped = 0, total = 0;
            for (int i = 0; i < hist.length; i++) {
                total += hist[i];
                float resp = reinhard(mix(mapped[i] / (n - 1), (float) Math.sqrt(mapped[i] / (n - 1)),
                        t.aeApplyGammaMix) * gain, white);
                if (resp > 1 + t.aeClipTolerance) clipped += hist[i];
            }
            float frac = total > 0 ? (float) (clipped / total) : 0;
            knee = mix(t.aeKneeMax, Math.min(t.aeKneeMin, t.aeKneeMax),
                    Math.min(frac / Math.max(t.aeKneeRef, .0001f), 1.f));
        }

        float[] curve = new float[1024];
        for (int i = 0; i < 1024; i++) {
            float x = (float) i / 1023f;
            float v = reinhard(mix(x, (float) Math.sqrt(x), t.aeApplyGammaMix) * gain, white);
            v = mix(v, v * v, t.aeApplyGammaMix);
            if (v > knee && knee < 1) {
                float g = (v - knee) / (1 - knee);
                v = knee + (1 - knee) * g * g;
            }
            curve[i] = Math.max(0f, Math.min(1f, v));
        }
        return new Result(curve, adaptiveWP, blackAdjRaw);
    }

    /** Convenience: single-frame histograms + evaluate (tests / non-averaged callers). */
    public static Result compute(short[] halfRgba, int w, int h, float[] whitePoint,
                                 double variance, double noiseO, RawVfToneSettings t) {
        return evaluate(buildHistograms(halfRgba, w, h, whitePoint, noiseO, t),
                whitePoint, variance, noiseO, t);
    }
}
