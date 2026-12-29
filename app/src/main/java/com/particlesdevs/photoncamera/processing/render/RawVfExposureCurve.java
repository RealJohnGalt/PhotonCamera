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
        /** Gainmap anchor: display-linear at mid-gray (0.18) over linear mid-gray. */
        public final float anchor;
        /** Estimated HDR headroom at white, in EV (negative = none). */
        public final float headroomEv;

        Result(float[] curve, float adaptiveWhitePoint, float[] blackAdjRaw, float anchor, float headroomEv) {
            this.curve = curve;
            this.adaptiveWhitePoint = adaptiveWhitePoint;
            this.blackAdjRaw = blackAdjRaw;
            this.anchor = anchor;
            this.headroomEv = headroomEv;
        }
    }

    /** Inverse of a monotonic 1024-sample curve (display value -> linear br). */
    public static float[] invertCurve(float[] curve) {
        float[] inv = new float[1024];
        int p = 0;
        for (int i = 0; i < 1024; i++) {
            float y = i / 1023f;
            while (p < 1023 && curve[p] < y) p++;
            inv[i] = p / 1023f;
        }
        return inv;
    }

    public static final class Histograms {
        public final float[] hist;     // 3*n curve histogram counts
        public final float[] ablcHist; // 3*ab ABLC histogram counts, or null
        public final int n, ab;
        /** Raw pixels per readback block (maxpool white-search mass scaling). */
        public float blockFactor = 1f;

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
    public static float halfToFloat(int h) {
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
        float gain, white, avg;
    }

    /** Top-mass white search (stills estimate() second half), factored out
     *  so it can run on the max-pooled histogram (see evaluate). */
    private static float whiteSearch(float[] hist, float[] mapped, int n, RawVfToneSettings t, float gain) {
        return whiteSearch(hist, mapped, n, t, gain, .005f);
    }

    private static float whiteSearch(float[] hist, float[] mapped, int n, RawVfToneSettings t, float gain,
                                     float massFrac) {
        float white = Float.MAX_VALUE;
        float sum = 0;
        double count = 0;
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
                if (count > mass * massFrac) break;
            }
            float wc = (count > 0 ? sum / (float) count : n - 1.f) / n;
            white = Math.min(white, wc);
        }
        return white;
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
        float white = whiteSearch(hist, mapped, n, t, gain);
        Estimate e = new Estimate();
        e.gain = gain;
        e.white = white;
        e.avg = avg;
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

    /** Histogram of (value - blackB2F) per channel, via integer bin shift. */
    private static float[] shiftedHist(float[] hist, float[] blackB2f, float[] extent, int n) {
        float[] out = new float[hist.length];
        for (int c = 0; c < 3; c++) {
            int shift = Math.round(blackB2f[c] * (1.f / extent[c]) * (n - 1));
            if (shift <= 0) {
                System.arraycopy(hist, c * n, out, c * n, n);
            } else {
                for (int i = 0; i < n; i++) {
                    int src = i + shift;
                    out[c * n + i] = src < n ? hist[c * n + src] : 0f;
                }
            }
        }
        return out;
    }

    private static float[] buildMapped(float[] extent, float adaptiveWP, int n) {
        float[] mapped = new float[3 * n];
        for (int c = 0; c < 3; c++) {
            for (int i = 0; i < n; i++) {
                mapped[c * n + i] = encode((i + .5f) / (n - 1) * extent[c] / adaptiveWP) * (n - 1);
            }
        }
        return mapped;
    }

    /** Single-histogram evaluation (white search on the averaged histogram). */
    public static Result evaluate(Histograms hs, float[] whitePoint,
                                  double variance, double noiseO, RawVfToneSettings t) {
        return evaluate(hs, null, whitePoint, variance, noiseO, t);
    }

    /**
     * @param hs averaged histograms (gain + ABLC)
     * @param hsMax max-pooled histograms for the white search, or null to
     *              search on hs. Stills see full-res specular peaks; the
     *              area-averaged finder readback dilutes them, deflating
     *              awp and brightening the finder in specular scenes.
     * @param variance noise variance as in stills (noiseS*.5 + noiseO)
     * @param noiseO offset variance for the ABLC term (histogram-scale)
     */
    public static Result evaluate(Histograms hs, Histograms hsMax, float[] whitePoint,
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
        float[] blackB2f = new float[3];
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
                        blackB2f[c] = (float) blackB2F;
                        float wp = whitePoint != null && whitePoint.length > c ? whitePoint[c] : 1f;
                        blackAdjRaw[c] = (float) (blackB2F * wp);
                        break;
                    }
                }
            }
        }

        // Curve estimation runs on the ABLC-shifted histogram (stills gather
        // the curve histogram after the ABLC node; the finder readback is
        // pre-ABLC so both ABLC estimation and curve estimation see the
        // same domain stills use at each stage).
        float[] curveHist = hist;
        float[] maxHist = hsMax != null ? hsMax.hist : null;
        if (blackB2f[0] > 0 || blackB2f[1] > 0 || blackB2f[2] > 0) {
            curveHist = shiftedHist(hist, blackB2f, extent, n);
            if (maxHist != null && hsMax.n == n) {
                maxHist = shiftedHist(maxHist, blackB2f, extent, n);
            }
        }

        float adaptiveWP = 1f;
        float[] mapped = buildMapped(extent, adaptiveWP, n);
        Estimate scene = estimate(curveHist, mapped, n, t, variance);
        if (t.aeAdaptiveWP && t.aeEnableWP) {
            // White search on the max-pooled histogram when available
            // (specular peaks survive max-pooling; the averaged readback
            // dilutes them and deflates awp). No hard clamp here: the
            // caller temporally median-filters the raw estimate.
            float white = maxHist != null && hsMax.n == n
                    ? whiteSearch(maxHist, mapped, n, t, scene.gain,
                            .005f / Math.max(1f, hsMax.blockFactor))
                    : scene.white;
            if (white > 1) {
                adaptiveWP = (float) Math.pow((white + .055f) / 1.055f, 2.4f);
                mapped = buildMapped(extent, adaptiveWP, n);
                scene = estimate(curveHist, mapped, n, t, variance);
            }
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
            for (int i = 0; i < curveHist.length; i++) {
                total += curveHist[i];
                float resp = reinhard(mix(mapped[i] / (n - 1), (float) Math.sqrt(mapped[i] / (n - 1)),
                        t.aeApplyGammaMix) * gain, white);
                if (resp > 1 + t.aeClipTolerance) clipped += curveHist[i];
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
        // Ultra HDR preview estimates: anchor normalizes gain to ~0 at
        // mid-gray (display-linear at 0.18 over linear 0.18); headroom is
        // the implied gain at white in EV.
        float brMid = Math.min(1f, 0.18f / Math.max(adaptiveWP, 1e-4f));
        float midPos = brMid * 1023f;
        int midIdx = Math.max(0, Math.min(1022, (int) Math.floor(midPos)));
        float curveMid = curve[midIdx] + (curve[midIdx + 1] - curve[midIdx]) * (midPos - midIdx);
        float anchor = Math.max(0.05f, Math.min(20f, curveMid / 0.18f));
        float headroomEv = (float) (Math.log(Math.max(
                anchor * adaptiveWP / Math.max(curve[1023], 1e-4f), 1e-6)) / Math.log(2.0));
        return new Result(curve, adaptiveWP, blackAdjRaw, anchor, headroomEv);
    }

    /** Convenience: single-frame histograms + evaluate (tests / non-averaged callers). */
    public static Result compute(short[] halfRgba, int w, int h, float[] whitePoint,
                                 double variance, double noiseO, RawVfToneSettings t) {
        return evaluate(buildHistograms(halfRgba, w, h, whitePoint, noiseO, t),
                whitePoint, variance, noiseO, t);
    }
}
