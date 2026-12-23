precision highp float;
uniform sampler2D uCoarse;
uniform sampler2D uFine;
uniform sampler2D uRecon;
uniform sampler2D uLut;
uniform ivec2 uFineSize;
out vec4 Output;
void main() {
    ivec2 q = ivec2(gl_FragCoord.xy);
    float g = texelFetch(uCoarse, q, 0).r;
    // Hoisted anchor: the fine-level value at this coarse texel's footprint
    // centre (stills reconstruct uses the per-fine-pixel anchor for every
    // tap; the anchor is coarse-scale smooth, so one per coarse texel
    // differs only by anchor-gradient x tap-distance).
    ivec2 fp = clamp(q * 2 + 1, ivec2(0), uFineSize - ivec2(1));
    float anchor = texelFetch(uFine, fp, 0).r;
    float m = texture(uLut, vec2(clamp(g, 0.0, 1.0), clamp(anchor, 0.0, 1.0))).r;
    float s = texelFetch(uRecon, q, 0).r + m - g;
    Output = vec4(s, 0.0, 0.0, 1.0);
}
