precision highp float;
uniform sampler2D uTex;
uniform float uCornerRadius;
uniform vec2 uSharpOrigin;
uniform vec2 uResolution;
uniform sampler2D uSnapshot;
uniform float uSnapshotAlpha;
// LLF Tier-A: single-scale base-layer remap using the backdrop blur as
// the local average (stills LLF is a full pyramid; this is its base term).
uniform sampler2D uBlurTex;
uniform sampler2D uLlfLut;
uniform float uLlfOn;
uniform vec2 uViewSize;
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
        vec3 blur = texture(uBlurTex, gl_FragCoord.xy / max(uViewSize, vec2(1.0))).rgb;
        float luma = dot(sampled.rgb, vec3(0.2126, 0.7152, 0.0722));
        float avg = dot(blur, vec3(0.2126, 0.7152, 0.0722));
        float remapped = texture(uLlfLut, vec2(clamp(luma, 0.0, 1.0), clamp(avg, 0.0, 1.0))).r;
        float gain = clamp((remapped + 1.0 / 4096.0) / (luma + 1.0 / 4096.0), 0.25, 4.0);
        sampled.rgb *= gain;
    }
    // Mode/aspect switch crossfade (same mapping as main_fs).
    if (uSnapshotAlpha > 0.001) {
        vec2 localUv = (gl_FragCoord.xy - uSharpOrigin) / max(uResolution, vec2(1.0));
        sampled = mix(sampled, texture(uSnapshot, clamp(localUv, vec2(0.0), vec2(1.0))), uSnapshotAlpha);
    }
    Output = sampled;
}
