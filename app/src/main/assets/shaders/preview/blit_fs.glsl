precision highp float;
uniform sampler2D uTex;
uniform float uCornerRadius;
uniform vec2 uSharpOrigin;
uniform vec2 uResolution;
uniform sampler2D uSnapshot;
uniform float uSnapshotAlpha;
// LLF Tier-B: multi-level pyramid reconstruction (stills algorithm with
// the per-tap remap hoisted per coarse texel). uLlfRecon holds the
// reconstructed luma at HwFbo texel correspondence; gain = recon/luma.
uniform sampler2D uLlfRecon;
uniform float uLlfOn;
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
    vec4 sampled = texture(uTex, vec2(vUv.x, 1.0 - vUv.y));
    if (uLlfOn > 0.5) {
        float recon = texture(uLlfRecon, vec2(vUv.x, 1.0 - vUv.y)).r;
        float luma = dot(sampled.rgb, vec3(0.2126, 0.7152, 0.0722));
        float gain = clamp((recon + 1.0 / 4096.0) / (luma + 1.0 / 4096.0), 0.25, 4.0);
        sampled.rgb *= gain;
    }
    // Mode/aspect switch crossfade (same mapping as main_fs).
    if (uSnapshotAlpha > 0.001) {
        vec2 localUv = (gl_FragCoord.xy - uSharpOrigin) / max(uResolution, vec2(1.0));
        sampled = mix(sampled, texture(uSnapshot, clamp(localUv, vec2(0.0), vec2(1.0))), uSnapshotAlpha);
    }
    Output = sampled;
}
