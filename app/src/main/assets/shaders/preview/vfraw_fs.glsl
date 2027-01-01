precision highp float;
// Fused RAW viewfinder pass at display resolution: unpack + footprint
// area demosaic/downsample (box accumulation per channel; the quad 2x2
// bin is absorbed by the accumulation) or point bilinear demosaic when
// zoomed in, then lens shading + CCM + the stills tone trunk. Fallback:
// the legacy two-pass vfquad path runs when this program fails to build.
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
uniform vec4 uBlack;           // pattern-position blacks [TL, TR, BL, BR]
uniform float uWhite;
uniform mat3 uCCM;           // camera (WB baked in) -> sRGB linear, column-major
uniform sampler2D uShading;  // RGBA lens shading gains (R,G1,G2,B per texel), mean-normalized
uniform float uShadingOn;
uniform vec2 uShadingGrid;
uniform int uRot;            // 0..3 quarter-turns: display uv -> sensor uv
uniform float uMirror;
uniform vec2 uCropCenter;    // crop rect centre, raw px (pinch focus, clamped)
uniform vec2 uCropSize;      // crop rect size, raw px
uniform vec2 uOutSize;       // output (FBO) pixel dimensions
uniform vec3 uNeutral;       // neutral point (peaking luma + B2F-domain exposure)
uniform float uPeak;
uniform float uHlClip;       // constrained-lite highlight rail, WP units (0 = off)
// Tone trunk (mirrors stills Initial/ModernInitial; model 0 = off)
uniform int uToneModel;      // 0 off, 1 curve (Initial), 2 modern
uniform sampler2D uExposureCurve;
uniform float uExposureOn;
uniform float uAdaptiveWhitePoint;
uniform vec3 uBlackAdj;      // ABLC black offsets, raw-normalized domain
uniform vec3 uBlackFloor;    // stills ABLC residual floor (~0.65 sigma_merged), display path only
uniform float uSaturation;
uniform float uContrast;
uniform float uShadows;
uniform float uHighlights;
uniform float uBaseContrast;
uniform float uHighlightRange;
uniform vec3 uTonemapX;
uniform vec4 uToneMapCoeffs;
uniform float uSaturationRed;
uniform sampler2D uHSVMap;
uniform float uHsvOn;
uniform sampler2D uPostLut;
uniform float uLutOn;
uniform float uPostLutSize;
uniform float uPostLutTiles;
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

float neutralOf(int c) {
    return (c == 0) ? uNeutral.r : (c == 1) ? uNeutral.g : uNeutral.b;
}

float normAt(ivec2 px) {
    px = clampPx(px);
    int c = channelAt(px);
    // Per-position pattern black (stills parity): collapsing G1/G2 to one
    // value leaves a green pedestal in deep shadows.
    ivec2 cell = (uBin == 2) ? (px / 2) : px;
    int bi = ((cell.y & 1) * 2) + (cell.x & 1);
    float blk = bi == 0 ? uBlack.x : bi == 1 ? uBlack.y : bi == 2 ? uBlack.z : uBlack.w;
    float v = (float(sampleRaw(px)) - blk) / max(uWhite - blk, 1.0);
    // Clip in the WP-normalized domain like Bayer2Float (per-channel clip
    // at WP*white), then back to the raw domain for the single-WB CCM.
    // Clipping every channel at raw white instead skews clipped colours
    // into pink/magenta highlights that stills do not show.
    float ntrl = max(neutralOf(c), 1e-4);
#ifdef OUTPUT_LINEAR
    // Estimation domain must match stills' histogram input (Bayer2Float +
    // convert output, WP-divided but NOT WP-clipped): clipping at WP here
    // compressed the readback histogram (avg ~40% low -> curve gain
    // cap-bound at 4.06 vs stills' 2.43 in bright scenes -> VF hot).
    return max(v, 0.0);
#else
    return clamp(v / ntrl, 0.0, 1.0) * ntrl;
#endif
}

float lumAt(ivec2 px) {
    px = clampPx(px);
    return normAt(px) / max(neutralOf(channelAt(px)), 1e-4);
}

// Constrained-lite highlight recovery: the stills Constrained path needs
// tile context + an MLP finish, which a single fused VF pass cannot run.
// This replicates its gates per pixel: a channel near the rail is lifted
// toward the cube-root opposed estimate only when the opposed channels
// retain headroom, the green witness has headroom (R/B clips) or R/B do
// (G clip), and the neighborhood is not uniformly railed (edge spread
// partial-credit in flat areas). wp is white-point-normalized; rail is
// uHlClip in wp units. Never darkens a measured value.
vec3 constrainedLite(vec3 wp, float rail, float edge) {
    vec3 w = wp / rail;
    if (max(max(w.r, w.g), w.b) < 0.85) return wp;
    vec3 m = pow(max(w, vec3(0.0)), vec3(1.0 / 3.0));
    float edgeGate = mix(0.35, 1.0, smoothstep(0.02, 0.12, edge));
    float greenHead = smoothstep(0.04, 0.37, 1.0 - w.g);
    float witR = smoothstep(0.55, 0.90, w.r) * greenHead;
    float witB = smoothstep(0.55, 0.90, w.b) * greenHead;
    float witG = smoothstep(0.55, 0.90, w.g) * smoothstep(0.0, 0.30, 1.0 - 0.5 * (w.r + w.b));
    float oppMeanR = 0.5 * (w.g + w.b);
    float oppMeanG = 0.5 * (w.r + w.b);
    float oppMeanB = 0.5 * (w.r + w.g);
    float sR = smoothstep(0.85, 1.0, w.r) * witR * smoothstep(0.0, 0.35, 1.0 - oppMeanR) * edgeGate;
    float sG = smoothstep(0.85, 1.0, w.g) * witG * smoothstep(0.0, 0.35, 1.0 - oppMeanG) * edgeGate;
    float sB = smoothstep(0.85, 1.0, w.b) * witB * smoothstep(0.0, 0.35, 1.0 - oppMeanB) * edgeGate;
    w.r = mix(w.r, max(w.r, pow(0.5 * (m.g + m.b), 3.0)), clamp(sR, 0.0, 1.0));
    w.g = mix(w.g, max(w.g, pow(0.5 * (m.r + m.b), 3.0)), clamp(sG, 0.0, 1.0));
    w.b = mix(w.b, max(w.b, pow(0.5 * (m.r + m.g), 3.0)), clamp(sB, 0.0, 1.0));
    return w * rail;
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

float gammaEncode0(float x) {
    return x <= 0.0031308 ? x * 12.92 : 1.055 * pow(x, 0.4166667) - 0.055;
}
vec3 gammaEncode0(vec3 x) {
    return vec3(gammaEncode0(x.r), gammaEncode0(x.g), gammaEncode0(x.b));
}
float reinhardExt(float v, float w) {
    return v * (1.0 + v / (w * w)) / (1.0 + v);
}
vec3 reinhardExt(vec3 v, float w) {
    return v * (1.0 + v / (w * w)) / (1.0 + v);
}
float convSin(float x) {
    return 0.5 + 0.5 * sin((2.0 * x - 1.0) * 1.5707963);
}
vec3 contrastSin(vec3 value, float contrast) {
    vec3 contr = vec3(convSin(value.r), convSin(value.g), convSin(value.b));
    return mix(value, contr, contrast);
}
// Shadows/Highlights weights for the contrastSin amounts below: full strength
// in deep shadows / bright highlights, zero across the midtones so the
// sliders don't shift skin and mid grey. Keep identical to the stills
// initial.glsl / modern.glsl for VF/output parity.
float shadowWeight(float luma) { return 1.0 - smoothstep(0.25, 0.50, luma); }
float highlightWeight(float luma) { return smoothstep(0.50, 0.75, luma); }
vec3 rgb2hsl(vec3 col) {
    float minc = min(col.r, min(col.g, col.b));
    float maxc = max(col.r, max(col.g, col.b));
    vec3 mask = step(col.grr, col.rgb) * step(col.bbg, col.rgb);
    vec3 h = mask * (vec3(0.0, 2.0, 4.0) + (col.gbr - col.brg) / (maxc - minc + 1e-7)) / 6.0;
    return vec3(fract(1.0 + h.x + h.y + h.z),
                (maxc - minc) / (1.0 - abs(minc + maxc - 1.0) + 1e-7),
                (minc + maxc) * 0.5);
}
vec3 hsl2rgb(vec3 c) {
    vec3 rgb = clamp(abs(mod(c.x * 6.0 + vec3(0.0, 4.0, 2.0), 6.0) - 3.0) - 1.0, 0.0, 1.0);
    return c.z + c.y * (rgb - 0.5) * (1.0 - abs(2.0 * c.z - 1.0));
}
vec3 rgb2hsv(vec3 c) {
    vec4 K = vec4(0.0, -1.0 / 3.0, 2.0 / 3.0, -1.0);
    vec4 p = mix(vec4(c.bg, K.wz), vec4(c.gb, K.xy), step(c.b, c.g));
    vec4 q = mix(vec4(p.xyw, c.r), vec4(c.r, p.yzx), step(p.x, c.r));
    float d = q.x - min(q.w, q.y);
    return vec3(abs(q.z + (q.w - q.y) / (6.0 * d + 1e-10)), d / (q.x + 1e-10), q.x);
}
vec3 hsv2rgb(vec3 c) {
    vec4 K = vec4(1.0, 2.0 / 3.0, 1.0 / 3.0, 3.0);
    vec3 p = abs(fract(c.xxx + K.xyz) * 6.0 - K.www);
    return c.z * mix(K.xxx, clamp(p - K.xxx, 0.0, 1.0), c.y);
}
// No highlight desaturation here, matching stills as shipped (its
// desaturateHighlights call is disabled): hue in highlights is preserved
// by WP-domain clipping (normAt) plus constrained-lite recovery (both
// branches below) and the ratio-softening Reinhard. The previous finder
// desat (knee 0.85, linear pre-Reinhard) whitened bright saturated
// surfaces (sunlit orange plastic -> white) that stills keeps saturated.

vec3 applyHsv(vec3 rgb) {
    if (uHsvOn < 0.5) return rgb;
    vec3 h = rgb2hsl(rgb);
    vec3 modv = texture(uHSVMap, vec2(h.y, h.x)).rgb;
    h.x = mod(h.x + modv.x * 0.5, 1.0);
    h.y *= modv.y;
    return hsl2rgb(h);
}
float sampleExposureCurve(float x) {
    return texture(uExposureCurve, vec2(clamp(x, 0.0, 1.0), 0.5)).r;
}
vec3 saturateOem(vec3 rgb, float sat) {
    float br = dot(rgb, vec3(0.299, 0.587, 0.114));
    return max(mix(vec3(br), rgb, sat), vec3(0.0));
}
vec3 saturateInitial(vec3 rgb, float sat) {
    float br = (rgb.r + rgb.g + rgb.b) / 3.0;
    vec3 hsv = rgb2hsv(rgb);
    float mw = max(1.0, sat * 0.7);
    float s = hsv.g * sat;
    hsv.g = (s * (1.0 + s / (mw * mw))) / (1.0 + s);
    rgb = hsv2rgb(hsv);
    rgb.r = mix((rgb.r + br) * 0.5, rgb.r, uSaturationRed);
    return rgb;
}
vec3 tonemapMM(vec3 rgb) {
    float mn = min(rgb.r, min(rgb.g, rgb.b));
    float mx = max(rgb.r, max(rgb.g, rgb.b));
    float mid = dot(rgb, vec3(1.0)) - mn - mx;
    vec2 mm = vec2(mn, mx);
    mm = mm * mm * mm * uToneMapCoeffs.x + mm * mm * uToneMapCoeffs.y
       + mm * uToneMapCoeffs.z + uToneMapCoeffs.w;
    float yprog = (mid - mn) / (mx - mn + 1e-10);
    float newMid = mm.x + (mm.y - mm.x) * yprog;
    return vec3(
        mix(mix(newMid, mm.y, float(rgb.r == mx)), mm.x, float(rgb.r == mn)),
        mix(mix(newMid, mm.y, float(rgb.g == mx)), mm.x, float(rgb.g == mn)),
        mix(mix(newMid, mm.y, float(rgb.b == mx)), mm.x, float(rgb.b == mn)));
}
vec3 postlookup(in vec3 textureColor) {
    textureColor = clamp(textureColor, 0.0, 1.0);
    float blueColor = textureColor.b * (uPostLutSize - 1.0);
    vec2 quad1;
    quad1.y = floor(floor(blueColor) / uPostLutTiles);
    quad1.x = floor(blueColor) - (quad1.y * uPostLutTiles);
    vec2 quad2;
    quad2.y = floor(ceil(blueColor) / uPostLutTiles);
    quad2.x = ceil(blueColor) - (quad2.y * uPostLutTiles);
    float denom = uPostLutSize * uPostLutTiles;
    float span = 1.0 / uPostLutTiles - 1.0 / denom;
    vec2 texPos1 = vec2(quad1.x / uPostLutTiles + 0.5 / denom + span * textureColor.r,
                        quad1.y / uPostLutTiles + 0.5 / denom + span * textureColor.g);
    vec2 texPos2 = vec2(quad2.x / uPostLutTiles + 0.5 / denom + span * textureColor.r,
                        quad2.y / uPostLutTiles + 0.5 / denom + span * textureColor.g);
    vec3 c1 = texture(uPostLut, texPos1).rgb;
    vec3 c2 = texture(uPostLut, texPos2).rgb;
    return mix(c1, c2, fract(blueColor));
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

    vec2 center = uCropCenter + (suv - 0.5) * uCropSize;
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
        if (uHlClip > 0.0) {
            // Constrained-lite on the assembled pixel (replaces the old
            // per-sample opposed lift, which ran pre-demosaic). Edge
            // evidence is the centre-vs-neighbours WP luma spread.
            vec3 wpCol = col / max(uNeutral, vec3(1e-4));
            if (max(max(wpCol.r, wpCol.g), wpCol.b) >= 0.85 * uHlClip) {
                float tapL = l / max(neutralOf(channelAt(clampPx(p + ivec2(-1, 0)))), 1e-4);
                float tapR = r / max(neutralOf(channelAt(clampPx(p + ivec2(1, 0)))), 1e-4);
                float tapU = u / max(neutralOf(channelAt(clampPx(p + ivec2(0, -1)))), 1e-4);
                float tapD = d / max(neutralOf(channelAt(clampPx(p + ivec2(0, 1)))), 1e-4);
                float edge = abs(ctr / max(neutralOf(ch), 1e-4) - 0.25 * (tapL + tapR + tapU + tapD));
                col = constrainedLite(wpCol, uHlClip, edge) * uNeutral;
            }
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
#ifdef MAXPOOL
                // Max-pool variant (linear analysis only): per-channel
                // footprint max, so speculars survive downscaling for the
                // estimator's white search (stills see full-res peaks).
                if (ch == 0) { acc.r = max(acc.r, v); cnt.r += 1.0; }
                else if (ch == 1) { acc.g = max(acc.g, v); cnt.g += 1.0; }
                else { acc.b = max(acc.b, v); cnt.b += 1.0; }
#else
                if (ch == 0) { acc.r += v; cnt.r += 1.0; }
                else if (ch == 1) { acc.g += v; cnt.g += 1.0; }
                else { acc.b += v; cnt.b += 1.0; }
#endif
                if (uPeak > 0.5 || uHlClip > 0.0) {
                    float lum = v / max(neutralOf(ch), 1e-4);
                    lsum += lum; lsq += lum * lum; ln++;
                }
            }
        }
#ifdef MAXPOOL
        col = acc;
#else
        col = acc / max(cnt, vec3(1.0));
#endif
        ivec2 pc = clampPx(ivec2(floor(center)));
        if (cnt.r < 0.5) col.r = normAt(nearestOfChannel(0, pc));
        if (cnt.g < 0.5) col.g = normAt(nearestOfChannel(1, pc));
        if (cnt.b < 0.5) col.b = normAt(nearestOfChannel(2, pc));
        if (ln > 0) {
            float mean = lsum / float(ln);
            peakDiff = sqrt(max(lsq / float(ln) - mean * mean, 0.0));
        }
        if (uHlClip > 0.0) {
            // Constrained-lite on the footprint means; the footprint WP
            // luma spread (peakDiff) is the edge evidence.
            col = constrainedLite(col / max(uNeutral, vec3(1e-4)), uHlClip, peakDiff) * uNeutral;
        }
    }

    // Lens shading uploaded unnormalized (stills parity): values use the
    // per-pixel mean-normalized gains (Bayer2Float), while the Reinhard
    // white point in the tone trunk uses the unnormalized mean (Initial).
    vec3 sg = shadingGain(center / uRawSize);
    float gainsVal = max((sg.r + sg.g + sg.b) / 3.0, 1e-4);
    col *= sg / gainsVal;
    col = max(col - uBlackAdj, vec3(0.0)); // ABLC (stills: post-demosaic black re-estimate)
#ifndef OUTPUT_LINEAR
    // Stills' ABLC leaves a ~0.65-sigma_merged residual pedestal (their
    // percentile-minus-margin estimate); the finder's accurate pattern
    // black + ABLC otherwise crushes the floor to digital zero. Add the
    // equivalent residual back on the display path only (curve estimation
    // above stays on the un-floored domain, like stills' histogram).
    col += uBlackFloor;
#endif
#ifdef OUTPUT_LINEAR
    // B2F-domain linear RGB (raw/WP) for the exposure-curve histogram.
    Output = vec4(col / max(uNeutral, vec3(1e-4)), 1.0);
    return;
#endif
    // Exposure curve in linear domain (stills: before CCM), hue-preserving
    // luma scaling on the B2F-domain luma.
    if (uExposureOn > 0.5) {
        vec3 wp = max(uNeutral, vec3(1e-4));
        float br = dot(col / wp, vec3(0.299, 0.587, 0.114)) / max(uAdaptiveWhitePoint, 1e-4);
        col *= (sampleExposureCurve(br) / (br + 1e-3)) / max(uAdaptiveWhitePoint, 1e-4);
    }
    col = uCCM * col;
    vec3 toned;
    if (uToneModel == 2) {
        toned = applyHsv(col);
        float gv = max(gainsVal * uHighlightRange, 1.0);
        toned = clamp(reinhardExt(clamp(toned, 0.0, 1.0) * gv, gv), 0.0, 1.0);
        toned = gammaEncode0(toned);
        float toneLuma = dot(toned, vec3(0.299, 0.587, 0.114));
        toned = contrastSin(toned, uBaseContrast + uContrast
                + uShadows*shadowWeight(toneLuma) + uHighlights*highlightWeight(toneLuma));
        toned = clamp(saturateOem(toned, uSaturation), 0.0, 1.0);
    } else if (uToneModel == 1) {
        toned = applyHsv(col);
        float gv = max(gainsVal, 1e-4);
        toned = clamp(toned, 0.0, 1.0);
        toned = clamp(reinhardExt(toned * gv, max(1.0, gv)), 0.0, 1.0);
        toned = gammaEncode0(toned);
        toned = tonemapMM(toned);
        vec3 poly = toned * toned * toned * uTonemapX.z + toned * toned * uTonemapX.y + toned * uTonemapX.x;
        toned = mix(poly, toned, clamp(toned * 0.8 + 0.55, 0.0, 1.0));
        toned = saturateInitial(toned, uSaturation);
        float toneLuma = dot(toned, vec3(0.299, 0.587, 0.114));
        toned = contrastSin(toned, uContrast
                + uShadows*shadowWeight(toneLuma) + uHighlights*highlightWeight(toneLuma));
        toned = clamp(toned, 0.0, 1.0);
        if (uLutOn > 0.5) toned = postlookup(toned);
    } else {
        toned = gammaEncode0(clamp(col, 0.0, 1.0));
    }
    col = toned;
    if (uPeak > 0.5) {
        // Same additive magenta mask as main_fs (halved K form).
        float w = (peakDiff * peakDiff) / (0.05 + peakDiff * peakDiff);
        col += vec3(1.0, 0.0, 1.0) * 32.0 * peakDiff * w;
    }
    Output = vec4(col, 1.0);
}
