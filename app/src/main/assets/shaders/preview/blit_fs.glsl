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
uniform float uGainmapSim;
// Shadow denoise-lite: 4-tap luma-similarity bilateral, masked to deep
// shadows, strength/sigma from the noise model (0 = off, uniform branch).
uniform float uDenoiseAmt;
uniform float uDenoiseSigma;
out vec4 Output;
in vec2 vUv;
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
        // Gainmap simulation (opt-in, Ultra HDR): exaggerate the local
        // Laplacian gain toward the stills gainmap's local exposure lift.
        if (uGainmapSim > 0.001) llfGain = pow(llfGain, 1.0 + uGainmapSim);
        sampled.rgb *= llfGain;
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
        sampled = mix(sampled, texture(uSnapshot, clamp(localUv, vec2(0.0), vec2(1.0))), uSnapshotAlpha);
    }
    Output = sampled;
}
