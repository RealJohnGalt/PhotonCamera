// In-place LUT remap of the rendered gain map (formerly CPU passes in
// NativeFrame::normalizeGain). Each output texel depends only on the
// same-position input texel, so reading and writing the same image in
// one dispatch touches every texel from exactly one invocation.
uniform sampler2D InputBuffer;
layout(std430, binding = 1) buffer Lut { uint lut[]; };
layout(rgba16f, binding = 2) writeonly uniform image2D OutputImage;

void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(p, postSize(0, 0)))) return;
    uint byte = uint(texelFetch(InputBuffer, p, 0).r * 255.0 + 0.5);
    uint packed = lut[byte];
    vec4 value = vec4(float(packed & 255u), float((packed >> 8) & 255u),
                      float((packed >> 16) & 255u), float((packed >> 24) & 255u)) / 255.0;
    imageStore(OutputImage, p, value);
}
