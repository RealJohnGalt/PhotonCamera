precision highp float;
uniform sampler2D uTex;
uniform int uMode; // 0 = luma extract from RGB, 1 = copy .r
out vec4 Output;
void main() {
    vec3 c = texelFetch(uTex, ivec2(gl_FragCoord.xy), 0).rgb;
    float v = uMode == 0 ? dot(c, vec3(0.2126, 0.7152, 0.0722)) : c.r;
    Output = vec4(v, 0.0, 0.0, 1.0);
}
