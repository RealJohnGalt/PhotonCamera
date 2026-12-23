precision highp float;
// Pass 2: Bayer demosaic (macro grid) + lens shading + CCM + ACES tonemap.
// Input is the reduced Bayer texture from vfquad_reduce_fs (WB already applied).
uniform sampler2D uBayer;
uniform vec2 uBayerSize;     // macro pixel dimensions
uniform int uQuadPhase;      // collapsed Bayer byte: 0 RGGB, 1 GRBG, 2 GBRG, 3 BGGR
uniform mat3 uCCM;           // camera (WB-applied) -> sRGB linear, column-major
uniform sampler2D uShading;  // RGBA32F lens shading gains (R,G1,G2,B per texel)
uniform float uShadingOn;
uniform vec2 uShadingGrid;
uniform int uRot;            // 0..3 quarter-turns: display uv -> sensor uv
uniform float uMirror;
uniform vec2 uCropFrac;      // fraction of the Bayer frame covered (aspect crop * zoom)
uniform vec2 uCropCenterUv;  // crop centre in sensor UV (pinch focus, clamped in-shader)
out vec4 Output;
in vec2 vUv;

int macroColor(ivec2 m) {
    ivec2 ph = ivec2(uQuadPhase % 2, uQuadPhase / 2);
    ivec2 f = (((m & 1) + ph) & 1);
    return (f.x + f.y == 1) ? 1 : (f.x == 0 ? 0 : 2);
}

float bayerSample(ivec2 m) {
    m = clamp(m, ivec2(0), ivec2(uBayerSize) - ivec2(1));
    return texelFetch(uBayer, m, 0).r;
}

vec3 shadingGain(vec2 uv) {
    if (uShadingOn < 0.5) return vec3(1.0);
    if (uShadingGrid.x < 2.0 || uShadingGrid.y < 2.0) {
        vec4 c = texelFetch(uShading, ivec2(0), 0);
        return vec3(c.r, (c.g + c.b) * 0.5, c.a);
    }
    vec2 g = clamp(uv, 0.0, 1.0) * (uShadingGrid - 1.0);
    ivec2 i0 = clamp(ivec2(floor(g)), ivec2(0), ivec2(uShadingGrid) - ivec2(2));
    vec2 f = clamp(g - vec2(i0), 0.0, 1.0);
    vec4 c00 = texelFetch(uShading, i0, 0);
    vec4 c10 = texelFetch(uShading, i0 + ivec2(1, 0), 0);
    vec4 c01 = texelFetch(uShading, i0 + ivec2(0, 1), 0);
    vec4 c11 = texelFetch(uShading, i0 + ivec2(1, 1), 0);
    vec4 c = mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
    return vec3(c.r, (c.g + c.b) * 0.5, c.a);
}

vec3 acesTonemap(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
    vec2 c = vUv - 0.5;
    vec2 suv;
    if (uRot == 0) suv = vec2(c.x, c.y);
    else if (uRot == 1) suv = vec2(c.y, -c.x);
    else if (uRot == 2) suv = vec2(-c.x, -c.y);
    else suv = vec2(-c.y, c.x);
    if (uMirror > 0.5) suv.x = -suv.x;
    suv += 0.5;
    // Centre crop (preview aspect + digital zoom + pinch focus), sensor space.
    vec2 cropCenter = clamp(uCropCenterUv, uCropFrac * 0.5, 1.0 - uCropFrac * 0.5);
    suv = cropCenter - uCropFrac * 0.5 + suv * uCropFrac;

    ivec2 m = ivec2(floor(suv * uBayerSize));
    int ch = macroColor(m);
    float ctr = bayerSample(m);
    float l = bayerSample(m + ivec2(-1, 0));
    float r = bayerSample(m + ivec2(1, 0));
    float u = bayerSample(m + ivec2(0, -1));
    float d = bayerSample(m + ivec2(0, 1));
    float ul = bayerSample(m + ivec2(-1, -1));
    float ur = bayerSample(m + ivec2(1, -1));
    float dl = bayerSample(m + ivec2(-1, 1));
    float dr = bayerSample(m + ivec2(1, 1));

    vec3 col;
    if (ch == 1) {
        col.g = ctr;
        if (macroColor(m + ivec2(1, 0)) == 0) {
            col.r = 0.5 * (l + r);
            col.b = 0.5 * (u + d);
        } else {
            col.b = 0.5 * (l + r);
            col.r = 0.5 * (u + d);
        }
    } else if (ch == 0) {
        col.r = ctr;
        col.g = 0.25 * (l + r + u + d);
        col.b = 0.25 * (ul + ur + dl + dr);
    } else {
        col.b = ctr;
        col.g = 0.25 * (l + r + u + d);
        col.r = 0.25 * (ul + ur + dl + dr);
    }

    vec3 sg = shadingGain(suv);
    col *= sg / max((sg.r + sg.g + sg.b) / 3.0, 1e-4); // shading uploaded unnormalized
    col = uCCM * col;
    col = acesTonemap(col * 1.6);
    col = pow(clamp(col, 0.0, 1.0), vec3(0.4545));
    Output = vec4(col, 1.0);
}
