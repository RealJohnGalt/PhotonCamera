precision highp float;
uniform sampler2D uTex;
uniform float uCornerRadius;
uniform vec2 uSharpOrigin;
uniform vec2 uResolution;
uniform sampler2D uSnapshot;
uniform float uSnapshotAlpha;
// LLF Tier-B: multi-level pyramid reconstruction (stills algorithm with
// the per-tap remap hoisted per coarse texel). uLlfRecon holds the
// reconstructed luma at HwFbo texel correspondence. The gain denominator
// is the pyramid level-1 (binomial-downsampled, hence denoised) luma —
// using the noisy per-pixel luma instead amplifies shadow speckle into
// foggy lifted blacks. Epsilon adapts to the noise model (uniform).
uniform sampler2D uLlfRecon;
uniform sampler2D uLlfG1;
uniform sampler2D uLlfG2;
uniform float uLlfEps;
uniform float uLlfOn;
// Color-protection transfer (stills vv/color modes): lift toward the
// rebuilt luma as a neutral target instead of scaling noisy source
// pixels by a near-black gain ratio.
uniform float uLlfPreserve;
uniform float uLlfChromaCap;
uniform float uLlfChromaFade;
// Ultra HDR preview gain (estimated inverse-curve field; HDR surface only).
uniform sampler2D uInvCurve;
uniform float uGainAnchor;
uniform float uGainMax;
uniform float uGainOn;
uniform float uHdrSurface;
uniform float uAdaptiveWP;
uniform float uPqScale;
uniform sampler2D uLlfG0;
uniform float uGainG0;
// Shadow denoise-lite: 4-tap luma-similarity bilateral, masked to deep
// shadows, strength/sigma from the noise model (0 = off, uniform branch).
uniform float uDenoiseAmt;
uniform float uDenoiseSigma;
out vec4 Output;
in vec2 vUv;

float srgbToLinear(float x) {
    return x <= 0.04045 ? x / 12.92 : pow((x + 0.055) / 1.055, 2.4);
}
vec3 srgbToLinearVec(vec3 c) {
    return vec3(srgbToLinear(max(c.r, 0.0)), srgbToLinear(max(c.g, 0.0)), srgbToLinear(max(c.b, 0.0)));
}

float pqEncode(float nits) {
    float L = clamp(nits / 10000.0, 0.0, 1.0);
    float Lm = pow(L, 0.1593017578125);
    return pow((0.8359375 + 18.8515625 * Lm) / (1.0 + 18.6875 * Lm), 78.84375);
}
vec3 pqEncodeVec(vec3 nits) {
    return vec3(pqEncode(nits.r), pqEncode(nits.g), pqEncode(nits.b));
}

float pqDecode(float e) {
    float Lm = pow(clamp(e, 0.0, 1.0), 1.0 / 78.84375);
    return pow(max((Lm - 0.8359375) / 18.8515625, 0.0), 1.0 / 0.1593017578125) * 10000.0;
}
vec3 pqDecodeVec(vec3 e) {
    return vec3(pqDecode(e.r), pqDecode(e.g), pqDecode(e.b));
}

float srgbEncode(float x) {
    return x <= 0.0031308 ? x * 12.92 : 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}
vec3 srgbEncodeVec(vec3 c) {
    return vec3(srgbEncode(max(c.r, 0.0)), srgbEncode(max(c.g, 0.0)), srgbEncode(max(c.b, 0.0)));
}

void main() {
    if (uCornerRadius > 0.0) {
        vec2 halfSize = uResolution * 0.5;
        vec2 local = gl_FragCoord.xy - uSharpOrigin;
        vec2 q = abs(local - halfSize) - (halfSize - vec2(uCornerRadius));
        float cornerDist = length(max(q, vec2(0.0)))
                + min(max(q.x, q.y), 0.0) - uCornerRadius;
        if (cornerDist > 0.0)
            discard;
    }
    vec2 huv = vec2(vUv.x, 1.0 - vUv.y);
    vec4 sampled = texture(uTex, huv);
    float llfGain = 1.0;
    float denomLuma = 0.0;
    bool haveDenom = false;
    if (uLlfOn > 0.5) {
        float recon = texture(uLlfRecon, huv).r;
        float denom = texture(uLlfG1, huv).r;
        denomLuma = denom;
        haveDenom = true;
        llfGain = clamp((recon + uLlfEps) / (denom + uLlfEps), 0.25, 4.0);
        if (uLlfPreserve > 0.5) {
            // Mirrors stills color.glsl preserveLuma branch; the gain
            // denominator stays the denoised level-1 luma (VF-adapted).
            // llfGain above still drives the denoise-lite estimates below.
            float target = clamp(recon, 0.0, 1.0);
            float level = max(denom, 0.0);
            float pgain = level > 0.0 ? target / level : 1.0;
            float pscale = pgain <= 1.0 ? pgain
                                        : mix(1.0, min(pgain, uLlfChromaCap),
                                              smoothstep(0.0, uLlfChromaFade, level));
            vec3 chroma = sampled.rgb - dot(sampled.rgb, vec3(0.2126, 0.7152, 0.0722));
            float hi = max(max(chroma.r, chroma.g), chroma.b);
            float lo = min(min(chroma.r, chroma.g), chroma.b);
            if (hi * pscale > 1.0 - target) pscale = (1.0 - target) / hi;
            if (lo * pscale < -target) pscale = -target / lo;
            sampled.rgb = clamp(target + chroma * pscale, 0.0, 1.0);
        } else {
            sampled.rgb *= llfGain;
        }
    }
    if (uDenoiseAmt > 0.001) {
        const vec3 LUMA = vec3(0.2126, 0.7152, 0.0722);
        float lc = dot(sampled.rgb, LUMA);
        float shadowW = 1.0 - smoothstep(0.03, 0.35, lc);
        if (haveDenom && shadowW > 0.001) {
            // Wavelet-shrinkage luma denoise from pyramid levels: shrink
            // detail coefficients (G1-G2, G0-G1) by noise-scaled soft
            // thresholds, substitute resulting luma, keep chroma. G1/G2
            // are binomial-filtered (denoised by construction); G2 falls
            // back to G1 when the pyramid has <3 levels (d1 = 0).
            float g1 = denomLuma * llfGain;
            float g2 = texture(uLlfG2, huv).r * llfGain;
            float d1 = g1 - g2;
            float s1 = sign(d1) * max(abs(d1) - uDenoiseSigma * 0.8, 0.0);
            float d0 = lc - g1;
            float s0 = sign(d0) * max(abs(d0) - uDenoiseSigma * 1.6, 0.0);
            float denLuma = g2 + s1 + s0;
            vec3 wav = sampled.rgb * (denLuma / max(lc, 1e-4));
            sampled.rgb = mix(sampled.rgb, wav, uDenoiseAmt * shadowW);
            lc = dot(sampled.rgb, LUMA);
        }
        if (shadowW > 0.001) {
            vec2 ts = vec2(1.0) / vec2(textureSize(uTex, 0));
            float inv2s2 = 1.0 / max(2.0 * uDenoiseSigma * uDenoiseSigma, 1e-6);
            vec3 sum = sampled.rgb * 2.0;
            float wsum = 2.0;
            const vec2 offs[4] = vec2[4](vec2(1.0, 0.0), vec2(-1.0, 0.0),
                                          vec2(0.0, 1.0), vec2(0.0, -1.0));
            for (int i = 0; i < 4; i++) {
                vec3 n = texture(uTex, huv + offs[i] * ts).rgb * llfGain;
                float dl = dot(n, LUMA) - lc;
                float wgt = 1.0 / (1.0 + dl * dl * inv2s2);
                sum += n * wgt;
                wsum += wgt;
            }
            vec3 filt = sum / wsum;
            sampled.rgb = mix(sampled.rgb, filt, uDenoiseAmt * shadowW);
            // Chroma lowpass in shadows (reuses bilateral taps): perceived
            // washout at high ISO is largely chroma speckle.
            float lf = dot(filt, LUMA);
            if (lf > 1e-4) {
                vec3 filtChroma = filt * (lc / lf);
                sampled.rgb = mix(sampled.rgb, filtChroma, uDenoiseAmt * shadowW * 0.5);
            }
        }
    }
    // Mode/aspect switch crossfade (same mapping as main_fs).
    if (uSnapshotAlpha > 0.001) {
        vec2 localUv = (gl_FragCoord.xy - uSharpOrigin) / max(uResolution, vec2(1.0));
        vec4 snap = texture(uSnapshot, clamp(localUv, vec2(0.0), vec2(1.0)));
        if (uHdrSurface > 0.5) {
            // Snapshot was captured from the PQ framebuffer: decode back
            // to encoded BT709 so the mix happens in one domain.
            vec3 lin2020 = pqDecodeVec(snap.rgb) / max(uPqScale, 1e-4);
            vec3 lin709 = vec3(
                dot(lin2020, vec3(1.660490, -0.587641, -0.072850)),
                dot(lin2020, vec3(-0.124550, 1.132900, -0.008349)),
                dot(lin2020, vec3(-0.018150, -0.100579, 1.118730)));
            snap.rgb = srgbEncodeVec(lin709);
        }
        sampled = mix(sampled, snap, uSnapshotAlpha);
    }
    if (uHdrSurface > 0.5) {
        // HDR10 presentation: linearize the SDR rendition, apply the
        // estimated Ultra HDR gain, convert BT709->BT2020 primaries and
        // PQ-encode at a 203-nit SDR white point.
        sampled.rgb = srgbToLinearVec(sampled.rgb);
        if (uGainOn > 0.5) {
            // Estimated Ultra HDR gain (stills gainmap math): invert the
            // exposure curve on the SDR luma to recover the scene-linear
            // value, then gain = lin*anchor/SDRlin clamped to the
            // estimated headroom. Luma source: pyramid G1 (denoised) with
            // G0 (full-res) max-blended so small specular highlights keep
            // their localization instead of being diluted by the pyramid;
            // the sampled luma when no pyramid is available.
            float encLuma = denomLuma;
            if (uGainG0 > 0.5) encLuma = max(encLuma, texture(uLlfG0, huv).r * 0.95);
            float sdrLin = haveDenom ? srgbToLinear(clamp(encLuma, 0.0, 1.0))
                                     : dot(sampled.rgb, vec3(0.2126, 0.7152, 0.0722));
            float br = texture(uInvCurve, vec2(clamp(sdrLin * uAdaptiveWP, 0.0, 1.0), 0.5)).r;
            float lin = br * uAdaptiveWP;
            float gain = clamp(log2((lin * uGainAnchor + 1e-4) / (sdrLin + 1e-4)), 0.0, uGainMax);
            // Shadow gate: the inverse-curve limit at black can exceed 1
            // (anchor secant vs initial slope), lifting blacks; stills
            // gainmaps gate to unity there. Fade gain out in deep shadows.
            gain *= smoothstep(0.002, 0.02, sdrLin);
            sampled.rgb *= exp2(gain);
        }
        vec3 c709 = sampled.rgb;
        vec3 c2020 = vec3(
            dot(c709, vec3(0.627404, 0.329283, 0.043313)),
            dot(c709, vec3(0.069097, 0.919540, 0.011362)),
            dot(c709, vec3(0.016391, 0.088013, 0.895595)));
        // uPqScale = 203 nits / display HDR/SDR ratio: SF scales PQ layers
        // by (elevated white point / 203), so pre-divide to anchor SDR white.
        sampled.rgb = pqEncodeVec(max(c2020, vec3(0.0)) * uPqScale);
    }
    Output = sampled;
}
