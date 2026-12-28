// Bin gathered fp16 RGBA samples (histogram_gather PIXEL_BITS=64 layout:
// two words per pixel, packHalf2x16(rg) + packHalf2x16(ba)) into per-channel
// bins. Mirrors the Halide hist_half quantize exactly:
//   scaled = isnan(v*scale+offset) ? 0 : clamp(v*scale+offset, 0, bins-1)
//   bin = int(scaled) clamped to [0, bins-1]
// uMode 0 clears the bins buffer instead (invocation id < 3*uBins).
uniform int uBins;
uniform vec3 uScale;
uniform float uOffset;
uniform int uMode;
uniform int uExtentX;
uniform int uExtentY;
uniform int uRowWords;
layout(std430, binding = 1) buffer Samples { uint samples[]; };
layout(std430, binding = 2) buffer Bins { uint bins[]; };

void main() {
    if (uMode == 0) {
        uint i = gl_GlobalInvocationID.x;
        if (i < uint(3 * uBins)) bins[i] = 0u;
        return;
    }
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    if (p.x >= uExtentX || p.y >= uExtentY) return;
    uint base = uint(p.y * uRowWords + 2 * p.x);
    vec4 v = vec4(unpackHalf2x16(samples[base]), unpackHalf2x16(samples[base + 1u]));
    float maxBin = float(uBins - 1);
    for (int c = 0; c < 3; ++c) {
        float scaled = v[c] * uScale[c] + uOffset;
        if (isnan(scaled)) scaled = 0.0;
        int b = int(clamp(scaled, 0.0, maxBin));
        atomicAdd(bins[c * uBins + b], 1u);
    }
}
