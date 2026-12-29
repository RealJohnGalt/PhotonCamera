// Peak (max first-channel byte) of the rendered gain map for the LUT
// normalization formerly computed by a CPU scan in NativeFrame.
uniform sampler2D InputBuffer;
layout(std430, binding = 1) buffer Peak { uint peak; };

void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(p, postSize(0, 0)))) return;
    uint byte = uint(texelFetch(InputBuffer, p, 0).r * 255.0 + 0.5);
    atomicMax(peak, byte);
}
