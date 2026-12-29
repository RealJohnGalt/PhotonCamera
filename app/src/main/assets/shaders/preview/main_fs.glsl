#extension GL_OES_EGL_image_external_essl3 : require
precision mediump float;
uniform samplerExternalOES sTexture;
uniform vec2 resolution;
uniform bool enablePeak;
uniform bool mirror;
// Rounded viewfinder corners (px, 0 = square). Fragments outside the rounded
// rect are dropped so the blurred backdrop beneath the preview shows through.
uniform float uCornerRadius;
// Sharp rect origin in GL surface pixels, so the mask is built in screen space
// (texCoord is rotated by the vertex shader and would stretch the arcs).
uniform vec2 uSharpOrigin;
// Snapshot of the previous camera's rendered frame (the mode/aspect switch
// crossfade): uSnapshotAlpha 1 shows the snapshot, 0 the live preview. It holds
// exactly the sharp rect the capture was taken with, so it is sampled by the
// fragment's position inside the current sharp rect and stays valid across
// surface resizes.
uniform sampler2D sSnapshot;
uniform float uSnapshotAlpha;
// HAL quad color correction (column-major), enabled for QUAD CFA overrides.
uniform float uQuadFixEnabled;
uniform mat3 uQuadFix;
// Ultra HDR preview surface (PQ presentation; no gain on this path).
uniform float uHdrSurface;
uniform float uPqScale;
out vec4 Output;

float srgbToLinear1(float x) {
    return x <= 0.04045 ? x / 12.92 : pow((x + 0.055) / 1.055, 2.4);
}
float pqEncode1(float nits) {
    float L = clamp(nits / 10000.0, 0.0, 1.0);
    float Lm = pow(L, 0.1593017578125);
    return pow((0.8359375 + 18.8515625 * Lm) / (1.0 + 18.6875 * Lm), 78.84375);
}
float pqDecode1(float e) {
    float Lm = pow(clamp(e, 0.0, 1.0), 1.0 / 78.84375);
    return pow(max((Lm - 0.8359375) / 18.8515625, 0.0), 1.0 / 0.1593017578125) * 10000.0;
}
float srgbEncode1(float x) {
    return x <= 0.0031308 ? x * 12.92 : 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}
in vec2 texCoord;
void main() {
    if (uCornerRadius > 0.0) {
        vec2 halfSize = resolution * 0.5;
        vec2 local = gl_FragCoord.xy - uSharpOrigin;
        vec2 q = abs(local - halfSize) - (halfSize - vec2(uCornerRadius));
        float cornerDist = length(max(q, vec2(0.0)))
                + min(max(q.x, q.y), 0.0) - uCornerRadius;
        if (cornerDist > 0.0)
            discard;
    }
    vec2 uv = texCoord.xy;
    if(mirror)
        uv.y = 1.0 - uv.y;
    vec4 color = texture(sTexture, uv);
    if (uQuadFixEnabled > 0.5) {
        // HAL quad error is multiplicative in linear space; correct there.
        vec3 lin = pow(max(color.rgb, vec3(0.0)), vec3(2.2));
        lin = uQuadFix * lin;
        color.rgb = pow(clamp(lin, vec3(0.0), vec3(1.0)), vec3(1.0/2.2));
    }
    if (uSnapshotAlpha > 0.001) {
        // Map the current sharp rect onto the snapshot: the previous capture is
        // stretched into the animating rect while it crossfades away.
        vec2 sharpSize = max(resolution, vec2(1.0));
        vec2 localUv = (gl_FragCoord.xy - uSharpOrigin) / sharpSize;
        vec4 snap = texture(sSnapshot, clamp(localUv, 0.0, 1.0));
        if (uHdrSurface > 0.5) {
            // Snapshot was captured from the PQ framebuffer: decode back
            // to encoded BT709 so the mix happens in one domain.
            vec3 lin2020 = vec3(pqDecode1(snap.r), pqDecode1(snap.g), pqDecode1(snap.b))
                    / max(uPqScale, 1e-4);
            vec3 lin709 = vec3(
                dot(lin2020, vec3(1.660490, -0.587641, -0.072850)),
                dot(lin2020, vec3(-0.124550, 1.132900, -0.008349)),
                dot(lin2020, vec3(-0.018150, -0.100579, 1.118730)));
            snap.rgb = vec3(srgbEncode1(max(lin709.r, 0.0)),
                            srgbEncode1(max(lin709.g, 0.0)),
                            srgbEncode1(max(lin709.b, 0.0)));
        }
        color = mix(color, snap, uSnapshotAlpha);
    }
    vec2 size = resolution;
    // focus peaking
    vec4 avg = vec4(0.0);
    for (int i = -1; i <= 1; i++) {
        for (int j = -1; j <= 1; j++) {
            avg += texture(sTexture, uv + vec2(i*2, j*2) / size);
        }
    }
    avg /= 9.0;
    float diff = dot(abs(color - avg), vec4(0.299, 0.587, 0.114, 0.0));
    float denoiseK = 0.05;
    // denoise
    float w = (diff * diff) /(denoiseK + (diff * diff));
    vec4 dc = vec4(1.0,0.0,1.0,0.0);
    if(enablePeak)
        color = color + dc*32.0*diff*w;
    if (uHdrSurface > 0.5) {
        vec3 lin709 = vec3(srgbToLinear1(max(color.r, 0.0)),
                           srgbToLinear1(max(color.g, 0.0)),
                           srgbToLinear1(max(color.b, 0.0)));
        vec3 lin2020 = vec3(
            dot(lin709, vec3(0.627404, 0.329283, 0.043313)),
            dot(lin709, vec3(0.069097, 0.919540, 0.011362)),
            dot(lin709, vec3(0.016391, 0.088013, 0.895595)));
        vec3 pq = vec3(pqEncode1(max(lin2020.r, 0.0) * uPqScale),
                       pqEncode1(max(lin2020.g, 0.0) * uPqScale),
                       pqEncode1(max(lin2020.b, 0.0) * uPqScale));
        color = vec4(pq, color.a);
    }
    Output = color;
}