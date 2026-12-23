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
    // Hoisted anchor: average of the fine texels under this coarse texel's
    // footprint (stills reconstruct uses the per-fine-pixel anchor for every
    // tap; the anchor is coarse-scale smooth, so one per coarse texel
    // differs only by anchor-gradient x tap-distance). Averaging the 2x2
    // footprint (vs a single centre texel) avoids single-sample outliers
    // where the footprint straddles a hard edge.
    ivec2 fp0 = clamp(q * 2, ivec2(0), uFineSize - ivec2(1));
    ivec2 fp1 = clamp(q * 2 + 1, ivec2(0), uFineSize - ivec2(1));
    float anchor = 0.25 * (texelFetch(uFine, fp0, 0).r
            + texelFetch(uFine, ivec2(fp1.x, fp0.y), 0).r
            + texelFetch(uFine, ivec2(fp0.x, fp1.y), 0).r
            + texelFetch(uFine, fp1, 0).r);
    float m = texture(uLut, vec2(clamp(g, 0.0, 1.0), clamp(anchor, 0.0, 1.0))).r;
    // S = recon_coarse - remapped_coarse; expand adds E(S) to G_fine
    // (stills: recon_i = G_i + E(recon_{i+1}) - E(R_{i+1})). The sign is
    // load-bearing: +m here accumulates brightness per pyramid level.
    float s = texelFetch(uRecon, q, 0).r - m;
    Output = vec4(s, 0.0, 0.0, 1.0);
}
