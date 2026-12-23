precision highp float;
// Fused RAW viewfinder pass at display resolution: unpack + footprint
// area demosaic/downsample (box accumulation per channel; the quad 2x2
// bin is absorbed by the accumulation) or point bilinear demosaic when
// zoomed in, then lens shading + CCM + fixed ACES tonemap (the stills
// tone trunk replaces ACES in the tone-parity step). Fallback: the
// legacy two-pass vfquad path runs when this program fails to build.
#ifdef RAW16
precision mediump usampler2D;
uniform usampler2D uRaw;
#else
precision mediump sampler2D;
uniform sampler2D uRaw;
#endif
uniform vec2 uRawSize;       // sensor pixels
uniform vec2 uTexSize;       // packed texture texels (rowStrideBytes or width, height)
uniform int uPhase;          // native arrangement byte, or collapsed quad phase
uniform int uBin;            // 1 native Bayer, 2 quad (2x2 same-colour blocks)
uniform vec3 uBlack;
uniform float uWhite;
uniform mat3 uCCM;           // camera (WB baked in) -> sRGB linear, column-major
uniform sampler2D uShading;  // RGBA lens shading gains (R,G1,G2,B per texel), mean-normalized
uniform float uShadingOn;
uniform vec2 uShadingGrid;
uniform int uRot;            // 0..3 quarter-turns: display uv -> sensor uv
uniform float uMirror;
uniform vec2 uCropMin;       // crop rect origin, raw px
uniform vec2 uCropSize;      // crop rect size, raw px
uniform vec2 uOutSize;       // output (FBO) pixel dimensions
uniform vec3 uNeutral;       // neutral point, for peaking luma only
uniform float uPeak;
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

ivec2 clampPx(ivec2 px) {
    return clamp(px, ivec2(0), ivec2(uRawSize) - ivec2(1));
}

int channelAt(ivec2 px) {
    ivec2 cell = (uBin == 2) ? (px / 2) : px;
    ivec2 ph = ivec2(uPhase % 2, uPhase / 2);
    ivec2 f = (((cell & 1) + ph) & 1);
    return (f.x + f.y == 1) ? 1 : (f.x == 0 ? 0 : 2);
}

float normAt(ivec2 px) {
    px = clampPx(px);
    int c = channelAt(px);
    float blk = (c == 0) ? uBlack.r : (c == 1 ? uBlack.g : uBlack.b);
    return clamp((float(sampleRaw(px)) - blk) / max(uWhite - blk, 1.0), 0.0, 1.0);
}

float neutralOf(int c) {
    return (c == 0) ? uNeutral.r : (c == 1) ? uNeutral.g : uNeutral.b;
}

float lumAt(ivec2 px) {
    px = clampPx(px);
    return normAt(px) / max(neutralOf(channelAt(px)), 1e-4);
}

ivec2 nearestOfChannel(int ch, ivec2 center) {
    for (int dy = -2; dy <= 2; dy++) {
        for (int dx = -2; dx <= 2; dx++) {
            ivec2 p = clampPx(center + ivec2(dx, dy));
            if (channelAt(p) == ch) return p;
        }
    }
    return clampPx(center);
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

    vec2 center = uCropMin + suv * uCropSize;
    vec2 fp = uCropSize / max(uOutSize, vec2(1.0));
    vec3 col;
    float peakDiff = 0.0;
    if (max(fp.x, fp.y) < 2.0) {
        // Point demosaic (zoomed in): bilinear 3x3 around the nearest photosite.
        ivec2 p = clampPx(ivec2(floor(center)));
        float ctr = normAt(p);
        float l = normAt(p + ivec2(-1, 0));
        float r = normAt(p + ivec2(1, 0));
        float u = normAt(p + ivec2(0, -1));
        float d = normAt(p + ivec2(0, 1));
        float ul = normAt(p + ivec2(-1, -1));
        float ur = normAt(p + ivec2(1, -1));
        float dl = normAt(p + ivec2(-1, 1));
        float dr = normAt(p + ivec2(1, 1));
        int ch = channelAt(p);
        col = vec3(0.0);
        if (ch == 1) {
            col.g = ctr;
            if (channelAt(clampPx(p + ivec2(1, 0))) == 0) {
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
        if (uPeak > 0.5) {
            float lumN = 0.25 * (lumAt(p + ivec2(-1, 0)) + lumAt(p + ivec2(1, 0))
                               + lumAt(p + ivec2(0, -1)) + lumAt(p + ivec2(0, 1)));
            peakDiff = abs(lumAt(p) - lumN);
        }
    } else {
        // Area demosaic+downsample: box-accumulate the footprint per channel
        // (strided, capped at 8x8 taps; the box is the anti-alias filter).
        int nx = int(clamp(ceil(fp.x), 1.0, 8.0));
        int ny = int(clamp(ceil(fp.y), 1.0, 8.0));
        vec2 step = fp / vec2(float(nx), float(ny));
        ivec2 base = ivec2(floor(center - fp * 0.5));
        vec3 acc = vec3(0.0);
        vec3 cnt = vec3(0.0);
        float lsum = 0.0, lsq = 0.0;
        int ln = 0;
        for (int j = 0; j < 8; j++) {
            if (j >= ny) break;
            for (int i = 0; i < 8; i++) {
                if (i >= nx) break;
                ivec2 tp = clampPx(base + ivec2(int((float(i) + 0.5) * step.x),
                                                int((float(j) + 0.5) * step.y)));
                int ch = channelAt(tp);
                float v = normAt(tp);
                if (ch == 0) { acc.r += v; cnt.r += 1.0; }
                else if (ch == 1) { acc.g += v; cnt.g += 1.0; }
                else { acc.b += v; cnt.b += 1.0; }
                if (uPeak > 0.5) {
                    float lum = v / max(neutralOf(ch), 1e-4);
                    lsum += lum; lsq += lum * lum; ln++;
                }
            }
        }
        col = acc / max(cnt, vec3(1.0));
        ivec2 pc = clampPx(ivec2(floor(center)));
        if (cnt.r < 0.5) col.r = normAt(nearestOfChannel(0, pc));
        if (cnt.g < 0.5) col.g = normAt(nearestOfChannel(1, pc));
        if (cnt.b < 0.5) col.b = normAt(nearestOfChannel(2, pc));
        if (uPeak > 0.5 && ln > 0) {
            float mean = lsum / float(ln);
            peakDiff = sqrt(max(lsq / float(ln) - mean * mean, 0.0));
        }
    }

    col *= shadingGain(center / uRawSize);
    col = uCCM * col;
    col = acesTonemap(col * 1.6);
    col = pow(clamp(col, 0.0, 1.0), vec3(0.4545));
    if (uPeak > 0.5) {
        // Same additive magenta mask as main_fs (halved K form).
        float w = (peakDiff * peakDiff) / (0.05 + peakDiff * peakDiff);
        col += vec3(1.0, 0.0, 1.0) * 32.0 * peakDiff * w;
    }
    Output = vec4(col, 1.0);
}
