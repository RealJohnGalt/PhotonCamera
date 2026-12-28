// GPU unpack of packed-quad accumulator image to plain Bayer samples
// (fused merge->post handoff; mirrors unpackBayerInto lane selection and
// clampHalf range behavior).
uniform sampler2D PackedBayer;
uniform ivec2 uHalfSize;
uniform ivec2 uShift;
layout(rgba16f, binding = 1) writeonly uniform image2D OutputImage;

void main() {
    ivec2 xy = ivec2(gl_GlobalInvocationID.xy);
    if (xy.x >= uHalfSize.x * 2 || xy.y >= uHalfSize.y * 2) return;
    ivec2 s = xy + uShift;
    vec4 quad = texelFetch(PackedBayer, ivec2(s.x / 2, s.y / 2), 0);
    int c = (s.y % 2) * 2 + (s.x % 2);
    float v = c == 0 ? quad.r : (c == 1 ? quad.g : (c == 2 ? quad.b : quad.a));
    v = clamp(v, 0.0, 1.0);
    imageStore(OutputImage, xy, vec4(v, 0.0, 0.0, 0.0));
}
