precision highp float;
// Pass 1: unpack RAW + Quad-Bayer 2x2 reduction to ordinary Bayer (macro grid),
// with black subtraction, normalization and Bayer-domain white balance.
#ifdef RAW16
precision mediump usampler2D;
uniform usampler2D uRaw;
#else
precision mediump sampler2D;
uniform sampler2D uRaw;
#endif
uniform vec2 uRawSize;       // sensor pixels
uniform vec2 uTexSize;       // packed texture texels (rowStrideBytes or width, height)
uniform int uQuadPhase;      // collapsed Bayer byte: 0 RGGB, 1 GRBG, 2 GBRG, 3 BGGR
uniform vec3 uBlack;
uniform float uWhite;
uniform vec3 uWB;
uniform int uBin;            // 1 = native Bayer (single sample), 2 = quad 2x2 mean
uniform vec3 uNeutral;       // neutral point for WP-domain highlight clipping
out vec4 Output;
in vec2 vUv;

int sampleRaw(ivec2 px) {
    px = clamp(px, ivec2(0), ivec2(uRawSize) - ivec2(1));
#ifdef RAW16
    return int(texelFetch(uRaw, px, 0).r);
#else
    int base = (px.x / 4) * 5;
    int sub = px.x % 4;
    ivec2 tp = clamp(ivec2(base + sub, px.y), ivec2(0), ivec2(uTexSize) - ivec2(1));
    int hi = int(texture(uRaw, (vec2(tp) + 0.5) / uTexSize).r * 255.0 + 0.5);
    ivec2 tp2 = clamp(ivec2(base + 4, px.y), ivec2(0), ivec2(uTexSize) - ivec2(1));
    int lo = int(texture(uRaw, (vec2(tp2) + 0.5) / uTexSize).r * 255.0 + 0.5);
    return (hi << 2) | ((lo >> (2 * sub)) & 3);
#endif
}

int macroColor(ivec2 m) {
    ivec2 ph = ivec2(uQuadPhase % 2, uQuadPhase / 2);
    ivec2 f = (((m & 1) + ph) & 1);
    return (f.x + f.y == 1) ? 1 : (f.x == 0 ? 0 : 2);
}

void main() {
    // FBO row 0 is GL bottom (vUv.y=1 there); flip so texture row 0 = sensor top.
    ivec2 m = ivec2(floor(vec2(vUv.x, 1.0 - vUv.y) * uRawSize / float(uBin)));
    int ch = macroColor(m);
    float blk = (ch == 0) ? uBlack.r : (ch == 1 ? uBlack.g : uBlack.b);
    float gain = (ch == 0) ? uWB.r : (ch == 1 ? uWB.g : uWB.b);
    ivec2 b = m * uBin;
    float inv = 1.0 / max(uWhite - blk, 1.0);
    // WP-domain clip like Bayer2Float (see vfraw normAt), back to raw domain.
    float ntrl = max((ch == 0) ? uNeutral.r : (ch == 1) ? uNeutral.g : uNeutral.b, 1e-4);
    float s = clamp((float(sampleRaw(b)) - blk) * inv / ntrl, 0.0, 1.0) * ntrl;
    if (uBin == 2) {
        s += clamp((float(sampleRaw(b + ivec2(1, 0))) - blk) * inv / ntrl, 0.0, 1.0) * ntrl;
        s += clamp((float(sampleRaw(b + ivec2(0, 1))) - blk) * inv / ntrl, 0.0, 1.0) * ntrl;
        s += clamp((float(sampleRaw(b + ivec2(1, 1))) - blk) * inv / ntrl, 0.0, 1.0) * ntrl;
        s *= 0.25;
    }
    Output = vec4(s * gain, 0.0, 0.0, 1.0);
}
