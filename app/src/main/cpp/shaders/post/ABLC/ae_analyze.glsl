// Auto-exposure curve production on GPU: port of the CPU AutoExposureCurve
// math (estimate + white search + adaptive re-measure + Reinhard response +
// highlight knee), executed by thread 0 of a single workgroup over the
// 256-bin histogram. Writes the 1024-entry curve LUT and the adaptive
// white point scalar. Eliminates the host histogram sync from post.
layout(local_size_x = 256, local_size_y = 1) in;
layout(std430, binding = 1) buffer Bins { uint bins[]; };
layout(rgba16f, binding = 2) writeonly uniform image2D ExposureCurve;
layout(rgba16f, binding = 3) writeonly uniform image2D AdaptiveWhitePoint;
uniform vec3 uExtent;
uniform float uTarget;
uniform float uFill;
uniform float uGainMax;
uniform float uNoiseMax;
uniform float uVariance;
uniform float uWhiteApply;
uniform float uEnableWP;
uniform float uGammaMix;
uniform float uHighlight;
uniform float uKneeMax;
uniform float uKneeMin;
uniform float uKneeRef;
uniform float uClipTol;
uniform float uAdaptiveEnable;
uniform float uInitialAwp;

float encodef(float x) { return x <= 0.0031308 ? x * 12.92 : 1.055 * pow(x, 1.0 / 2.4) - 0.055; }
float reinhardf(float v, float w) { return v * (1.0 + v / (w * w)) / (1.0 + v); }
float mappedAt(int c, int i, float awp) {
    return encodef((float(i) + 0.5) / 255.0 * uExtent[c] / awp) * 255.0;
}

// vec2(gain, white), mirroring the CPU estimate() loop-for-loop.
vec2 estimateAE(float awp) {
    uint total = 0;
    for (int c = 0; c < 3; ++c)
        for (int i = 0; i < 256; ++i) total += bins[c * 256 + i];
    float sum = 0.0;
    uint count = 0;
    for (int i = 0; i < 255; ++i) {
        if (float(count) > float(total) * uFill) break;
        float weighted = 0.0;
        for (int c = 0; c < 3; ++c) {
            weighted += float(bins[c * 256 + i]) * min(mappedAt(c, i, awp), 255.0);
            count += bins[c * 256 + i];
        }
        sum += weighted;
    }
    float avg = count > 0u ? sum / float(count) : uTarget;
    float gain = min(uTarget / max(avg, 1e-4), uGainMax);
    gain = min(gain, max(1.0, uNoiseMax / sqrt(uVariance)));
    float white = 3.4028235e38;
    for (int c = 0; c < 3; ++c) {
        uint mass = 0;
        for (int i = 0; i < 256; ++i) mass += bins[c * 256 + i];
        uint cnt = 0;
        float s2 = 0.0;
        float lo = max(256.0 * 2.0 / 3.0, 256.0 / (gain + 0.001));
        for (int i = 255; float(i) > lo; --i) {
            s2 += float(bins[c * 256 + i]) * mappedAt(c, i, awp);
            cnt += bins[c * 256 + i];
            if (float(cnt) > float(mass) * 0.005) break;
        }
        white = min(white, (cnt > 0u ? s2 / float(cnt) : 255.0) / 256.0);
    }
    return vec2(gain, white);
}

void main() {
    if (gl_LocalInvocationID.x != 0u) return;
    float awp = uInitialAwp;
    vec2 scene = estimateAE(awp);
    if (uAdaptiveEnable > 0.5 && uEnableWP > 0.5 && scene.y > 1.0) {
        awp = pow((scene.y + 0.055) / 1.055, 2.4);
        scene = estimateAE(awp);
    }
    float gain = scene.x;
    float left = 0.0, right = 0.0;
    for (int i = 0; i < 256; ++i) {
        float v = float(i) / 255.0 * gain;
        left += min(v, 1.0);
        right += reinhardf(v, gain);
    }
    gain *= left / right;
    float white = uEnableWP > 0.5 ? mix(gain, scene.y * gain, uWhiteApply) : gain;
    float knee = 1.0;
    if (uHighlight > 0.5) {
        uint clipped = 0, total = 0;
        for (int c = 0; c < 3; ++c) {
            for (int i = 0; i < 256; ++i) {
                uint hv = bins[c * 256 + i];
                total += hv;
                float x = mappedAt(c, i, awp) / 255.0;
                float resp = reinhardf(mix(x, sqrt(x), uGammaMix) * gain, white);
                if (resp > 1.0 + uClipTol) clipped += hv;
            }
        }
        float frac = total > 0u ? float(clipped) / float(total) : 0.0;
        knee = mix(uKneeMax, min(uKneeMin, uKneeMax), min(frac / max(uKneeRef, 0.0001), 1.0));
    }
    for (int i = 0; i < 1024; ++i) {
        float x = float(i) / 1023.0;
        float v = reinhardf(mix(x, sqrt(x), uGammaMix) * gain, white);
        v = mix(v, v * v, uGammaMix);
        if (v > knee && knee < 1.0) {
            float g = (v - knee) / (1.0 - knee);
            v = knee + (1.0 - knee) * g * g;
        }
        imageStore(ExposureCurve, ivec2(i, 0), vec4(clamp(v, 0.0, 1.0), 0.0, 0.0, 0.0));
    }
    imageStore(AdaptiveWhitePoint, ivec2(0, 0), vec4(awp, 0.0, 0.0, 0.0));
}
