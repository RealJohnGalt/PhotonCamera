precision highp float;
uniform sampler2D uTex;
uniform int uMode; // 0 = luma extract from RGB (texel-exact), 1 = copy .r, 2 = luma extract scaled (texture sample at uOutSize)
uniform vec2 uOutSize;
out vec4 Output;
void main() {
    vec3 c;
    if (uMode == 2) {
        c = texture(uTex, (gl_FragCoord.xy + 0.5) / uOutSize).rgb;
    } else {
        c = texelFetch(uTex, ivec2(gl_FragCoord.xy), 0).rgb;
    }
    float v = uMode == 1 ? c.r : dot(c, vec3(0.2126, 0.7152, 0.0722));
    Output = vec4(v, 0.0, 0.0, 1.0);
}
