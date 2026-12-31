precision highp float;
uniform sampler2D sTexture;
uniform vec2 uViewSize;
// Sharp (viewfinder) rect in GL surface pixels.
uniform vec2 uSharpOrigin;
uniform vec2 uSharpSize;
// Sharp corner radius in px (0 = square); the rounded-corner cutouts inside the
// rect continue the adjacent band so the whole blur surround stays uniform.
uniform float uCornerRadius;
uniform vec3 uScrimColor;
uniform float uScrimAlpha;
// Selfie illumination amount (0..1): mixes the surround to warm white.
uniform float uIllum;
// Ultra HDR preview surface: present this SDR backdrop at SDR level in PQ.
uniform float uHdrSurface;
uniform float uPqScale;
out vec4 Output;

float srgbToLinear1(float x) {
    return x <= 0.04045 ? x / 12.92 : pow((x + 0.055) / 1.055, 2.4);
}
vec3 toPq(vec3 enc709) {
    vec3 lin = vec3(srgbToLinear1(max(enc709.r, 0.0)),
                    srgbToLinear1(max(enc709.g, 0.0)),
                    srgbToLinear1(max(enc709.b, 0.0)));
    vec3 c2020 = vec3(
        dot(lin, vec3(0.627404, 0.329283, 0.043313)),
        dot(lin, vec3(0.069097, 0.919540, 0.011362)),
        dot(lin, vec3(0.016391, 0.088013, 0.895595)));
    vec3 nits = max(c2020, vec3(0.0)) * uPqScale / 10000.0;
    float lm0 = pow(clamp(nits.r, 0.0, 1.0), 0.1593017578125);
    float lm1 = pow(clamp(nits.g, 0.0, 1.0), 0.1593017578125);
    float lm2 = pow(clamp(nits.b, 0.0, 1.0), 0.1593017578125);
    return vec3(
        pow((0.8359375 + 18.8515625 * lm0) / (1.0 + 18.6875 * lm0), 78.84375),
        pow((0.8359375 + 18.8515625 * lm1) / (1.0 + 18.6875 * lm1), 78.84375),
        pow((0.8359375 + 18.8515625 * lm2) / (1.0 + 18.6875 * lm2), 78.84375));
}
void main() {
    vec2 size = max(uViewSize, vec2(1.0));
    vec2 rectMin = uSharpOrigin;
    vec2 rectMax = uSharpOrigin + uSharpSize;
    vec2 p = gl_FragCoord.xy;
    vec2 samplePos = p;
    // Every letterbox band shows the strip of the frame adjacent to it (the
    // same region the mirrored bands sampled) with the frame's own orientation:
    // translating the fragment inward by the band depth lands it on that strip
    // unflipped. The rect's corner squares are treated as part of the top or
    // bottom band, so the rounded-corner cutouts (the only backdrop pixels
    // visible inside the rect) continue that strip as well.
    float r = uCornerRadius;
    bool nearTop = p.y > rectMax.y - r;
    bool nearBottom = p.y < rectMin.y + r;
    bool nearLeft = p.x < rectMin.x + r;
    bool nearRight = p.x > rectMax.x - r;
    if (p.y > rectMax.y || (nearTop && (nearLeft || nearRight))) {
        samplePos.y = p.y + rectMax.y - size.y;
    } else if (p.y < rectMin.y || (nearBottom && (nearLeft || nearRight))) {
        samplePos.y = p.y + rectMin.y;
    } else if (p.x < rectMin.x) {
        samplePos.x = p.x + rectMin.x;
    } else if (p.x > rectMax.x) {
        samplePos.x = p.x + rectMax.x - size.x;
    }
    vec2 uv = clamp(samplePos / size, rectMin / size, rectMax / size);
    vec3 blurred = texture(sTexture, uv).rgb;
    vec3 enc = mix(blurred, uScrimColor, uScrimAlpha);
    // Selfie illumination: warm white surround, boosted past SDR white on
    // Ultra HDR surfaces so it actually throws light.
    vec3 illumColor = vec3(1.0, 0.94, 0.85) * (uHdrSurface > 0.5 ? 2.4 : 1.0);
    enc = mix(enc, illumColor, uIllum);
    Output = vec4(uHdrSurface > 0.5 ? toPq(enc) : enc, 1.0);
}
