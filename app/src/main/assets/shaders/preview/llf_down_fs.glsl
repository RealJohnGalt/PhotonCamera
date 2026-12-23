precision highp float;
uniform sampler2D uTex;
uniform ivec2 uInSize;
uniform int uStage; // 0 = horizontal [1 4 6 4 1] + decimate x2, 1 = vertical + decimate x2
out vec4 Output;
float at(ivec2 p) {
    p = clamp(p, ivec2(0), uInSize - ivec2(1));
    return texelFetch(uTex, p, 0).r;
}
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    float s;
    if (uStage == 0) {
        ivec2 c = ivec2(p.x * 2, p.y);
        s = at(c + ivec2(-2, 0)) + 4.0 * at(c + ivec2(-1, 0)) + 6.0 * at(c)
                + 4.0 * at(c + ivec2(1, 0)) + at(c + ivec2(2, 0));
    } else {
        ivec2 c = ivec2(p.x, p.y * 2);
        s = at(c + ivec2(0, -2)) + 4.0 * at(c + ivec2(0, -1)) + 6.0 * at(c)
                + 4.0 * at(c + ivec2(0, 1)) + at(c + ivec2(0, 2));
    }
    Output = vec4(s * (1.0 / 16.0), 0.0, 0.0, 1.0);
}
