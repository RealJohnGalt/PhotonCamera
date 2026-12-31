precision highp float;
uniform sampler2D sTexture;
uniform vec2 uViewSize;
// Sampling is confined to the sharp (viewfinder) rect, so a panel over a
// letterbox band continues the same blurred edge content as the backdrop.
uniform vec2 uSampleMin;
uniform vec2 uSampleMax;
// Panel geometry in framebuffer pixels (GL convention: origin bottom-left).
uniform vec2 uCenter;
uniform vec2 uHalfSize;
uniform float uAngle;
uniform float uRadius;
uniform float uAlpha;
// Per-surface glass tuning: edge-light strength, exterior shadow strength,
// and gradient-scrim strength (all 1.0 = default look).
uniform float uRim;
uniform float uShadow;
uniform float uScrim;
// Manual-palette blob mode (uPillTop > 0): the bubble's rounded rect with the
// wheel dome grown out of its top, blended in through shoulder arcs of
// uShoulderRadius. uPillTop is the FIXED height of the reserved dome zone
// above the bubble (the bubble's top line never moves); uDomeHeight is the
// CURRENTLY inflated cap (0 = collapsed, bubble only). Mirrors
// ManualPaletteBackground exactly — keep the two constructions in sync.
uniform float uPillTop;
uniform float uDomeHeight;
uniform float uShoulderRadius;
// Ultra HDR preview surface: present this SDR panel color at SDR level in PQ.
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
    vec2 d = gl_FragCoord.xy - uCenter;
    float c = cos(uAngle);
    float s = sin(uAngle);
    // Rotate into the panel's local frame (rotation follows the on-screen panel).
    vec2 lp = vec2(c * d.x + s * d.y, -s * d.x + c * d.y);
    float dist;
    if (uPillTop > 0.5) {
        if (uDomeHeight > 0.5) {
            // Switch to the drawable's frame: x from the centre, y down from
            // the panel's top edge, so the maths reads like the Java path walk.
            vec2 p = vec2(lp.x, uHalfSize.y - lp.y);
            float a = uHalfSize.x;
            float h = 2.0 * uHalfSize.y;
            float pillTop = uPillTop;
            // Shoulder circle tangent to the side line x = ±a and internally
            // tangent to the dome circle; (domeR - rb) ≥ (a - rb) always holds.
            float rb = uShoulderRadius;
            float aspect = a / uDomeHeight;
            float domeR = (uDomeHeight / 2.0) * (1.0 + aspect * aspect);
            float domeCy = pillTop - uDomeHeight + domeR;
            float sq = sqrt(max((domeR - rb) * (domeR - rb) - (a - rb) * (a - rb), 0.0));
            float sy = domeCy - sq;
            // Dome/shoulder tangency height; the pocket between the shoulder
            // arcs and the side lines exists only between tRy and sy.
            float tRy = domeCy - domeR * sq / max(domeR - rb, 0.001);
            float sdUncut = length(vec2(abs(p.x) - (a - rb), p.y - sy)) - rb;
            // Pill with sharp top corners (the sides continue into the
            // shoulders) and rounded bottom corners: an exact union of the
            // upper box, the inner rectangle and the two bottom corner discs.
            // In the shoulder band (tRy..sy) the upper box is bounded by the
            // shoulder arcs, not the side lines — cut that pocket out.
            float upperBox = max(max(max(abs(p.x) - a, pillTop - p.y), p.y - (h - uRadius)),
                    min(min(abs(p.x) - (a - rb), sdUncut), min(p.y - tRy, sy - p.y)));
            float innerRect = max(max(max(abs(p.x) - (a - uRadius), pillTop - p.y), p.y - h),
                    min(min(abs(p.x) - (a - rb), sdUncut), min(p.y - tRy, sy - p.y)));
            vec2 cq = vec2(abs(p.x) - (a - uRadius), p.y - (h - uRadius));
            float cornerDiscs = length(cq) - uRadius;
            dist = min(upperBox, min(innerRect, cornerDiscs));
            // Dome disc, cut below the shoulder tangent line and inside the
            // sides, and cut again by the shoulder arcs in their band.
            vec2 dq = p - vec2(0.0, domeCy);
            float dd = max(length(dq) - domeR, max(p.y - sy, abs(p.x) - a));
            float sd = max(sdUncut, p.y - sy);
            dd = max(dd, min(min(abs(p.x) - (a - rb), sd), p.y - tRy));
            dist = min(dist, min(dd, sd));
        } else {
            // Collapsed: plain rounded bubble over the bar's rect only —
            // NOT the full panel rect, whose dome zone stays unblurred.
            vec2 pillCentre = vec2(0.0, -uPillTop / 2.0);
            vec2 pillHalf = max(vec2(uHalfSize.x - uRadius,
                    uHalfSize.y - uPillTop / 2.0 - uRadius), vec2(0.0));
            vec2 q = abs(lp - pillCentre) - pillHalf;
            dist = length(max(q, vec2(0.0))) + min(max(q.x, q.y), 0.0) - uRadius;
        }
    } else {
        vec2 q = abs(lp) - max(uHalfSize - vec2(uRadius), vec2(0.0));
        dist = length(max(q, vec2(0.0))) + min(max(q.x, q.y), 0.0) - uRadius;
    }
    float mask = 1.0 - smoothstep(-1.0, 1.0, dist);
    // The blur passes place the camera image exactly like the sharp pass, so
    // the panel samples its own screen position (clamped to the sharp rect).
    vec2 uv = clamp(gl_FragCoord.xy / uViewSize, uSampleMin, uSampleMax);
    vec3 enc = texture(sTexture, uv).rgb;
    vec3 col = uHdrSurface > 0.5 ? toPq(enc) : enc;
    // Frosted-glass bloom: lift and saturation in the backdrop.
    float luma = dot(col, vec3(0.299, 0.587, 0.114));
    col = mix(vec3(luma), col, 1.06);
    col = mix(col, vec3(1.0), 0.05);
    // Gradient scrim: darken slightly toward the rim for inset depth.
    float inner = smoothstep(0.0, 22.0, -dist);
    col *= mix(1.0, mix(0.92, 1.0, inner), uScrim);
    // Directional edge light (panel-local): bright toward the top-left,
    // gentle inner shade toward the bottom-right.
    vec2 dirN = lp / max(abs(uHalfSize), vec2(1.0));
    float dirLight = clamp((dirN.y - dirN.x) * 0.5 + 0.5, 0.0, 1.0);
    float edgeBand = 1.0 - smoothstep(0.0, 3.5, abs(dist));
    col *= 1.0 - edgeBand * (1.0 - dirLight) * 0.16 * uRim * mask;
    float rim = edgeBand * mask * mix(0.35, 1.0, dirLight);
    col = mix(col, vec3(1.0), rim * 0.14 * uRim);
    // Blue-noise style dither against gradient banding in the blur.
    float dither = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);
    col += (dither - 0.5) / 255.0 * mask;
    // Exterior soft shadow: darkens the backdrop just outside the panel so
    // it lifts off the preview. Blended under the frost in the edge zone.
    float shadowA = (1.0 - smoothstep(0.0, 10.0, dist)) * 0.22 * uShadow;
    float outA = max(mask, shadowA) * uAlpha;
    vec3 shadowCol = uHdrSurface > 0.5 ? toPq(enc * 0.62) : enc * 0.62;
    float frostMix = outA > 0.0001 ? clamp(mask * uAlpha / outA, 0.0, 1.0) : 0.0;
    Output = vec4(mix(shadowCol, col, frostMix), outA);
}
