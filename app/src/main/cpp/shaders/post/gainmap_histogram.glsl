//
// Created by eszdman on 21.11.2026.
//

uniform sampler2D Base;
uniform sampler2D Scene;
// Absolute display-space origin of the base band and the full output size.
uniform ivec2 u_inOrigin;
uniform ivec2 u_fullSize;
layout(std430, binding=2) buffer Medians { uint histogram[]; };
shared uint localHist[512];
void main() {
    uint lid = gl_LocalInvocationIndex;
    for (uint i = lid; i < 512u; i += 64u) localHist[i] = 0u;
    barrier();
    ivec2 p = ivec2(gl_GlobalInvocationID.xy) + u_inOrigin;
    if (all(lessThan(p, u_fullSize))) {
        ivec2 local = p - u_inOrigin;
        uvec3 rgb = uvec3(round(texelFetch(Base, local, 0).rgb * 255.0));
        atomicAdd(localHist[rgb.r], 1u);
        atomicAdd(localHist[rgb.g], 1u);
        atomicAdd(localHist[rgb.b], 1u);
        if (all(equal(p % 3, ivec2(0)))) {
            float v = texelFetch(Scene, p, 0).r;
            // Match the Halide quantize(): NaN bins at 0, clamp, truncate.
            uint bin = uint(clamp(v != v ? 0.0 : v * 255.0, 0.0, 255.0));
            atomicAdd(localHist[256u + bin], 1u);
        }
    }
    barrier();
    for (uint i = lid; i < 512u; i += 64u) {
        uint c = localHist[i];
        if (c != 0u) atomicAdd(histogram[i], c);
    }
}
