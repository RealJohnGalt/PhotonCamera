precision highp float;
uniform sampler2D uSrc;
uniform sampler2D uFine;
uniform ivec2 uCoarseSize;
out vec4 Output;
float at(ivec2 q) {
    q = clamp(q, ivec2(0), uCoarseSize - ivec2(1));
    return texelFetch(uSrc, q, 0).r;
}
// Exact binomial 2x expansion phases of the [1 4 6 4 1] pyramid (same tap
// enumeration as stills local_laplacian2/reconstruct.glsl expandPair).
float expandBinom(ivec2 p) {
    ivec2 c = p >> 1;
    bool ox = (p.x & 1) != 0;
    bool oy = (p.y & 1) != 0;
    if (!ox && !oy) {
        return (at(c + ivec2(-1, -1)) + 6.0 * at(c + ivec2(0, -1)) + at(c + ivec2(1, -1))
                + 6.0 * at(c + ivec2(-1, 0)) + 36.0 * at(c) + 6.0 * at(c + ivec2(1, 0))
                + at(c + ivec2(-1, 1)) + 6.0 * at(c + ivec2(0, 1)) + at(c + ivec2(1, 1)))
                * (1.0 / 64.0);
    } else if (ox && !oy) {
        return ((at(c + ivec2(0, -1)) + at(c + ivec2(1, -1)))
                + 6.0 * (at(c) + at(c + ivec2(1, 0)))
                + (at(c + ivec2(0, 1)) + at(c + ivec2(1, 1)))) * (1.0 / 16.0);
    } else if (!ox && oy) {
        return ((at(c + ivec2(-1, 0)) + at(c + ivec2(-1, 1)))
                + 6.0 * (at(c) + at(c + ivec2(0, 1)))
                + (at(c + ivec2(1, 0)) + at(c + ivec2(1, 1)))) * (1.0 / 16.0);
    } else {
        return (at(c) + at(c + ivec2(1, 0)) + at(c + ivec2(0, 1)) + at(c + ivec2(1, 1)))
                * 0.25;
    }
}
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    float g = texelFetch(uFine, p, 0).r;
    Output = vec4(g + expandBinom(p), 0.0, 0.0, 1.0);
}
