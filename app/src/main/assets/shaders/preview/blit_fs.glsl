precision highp float;
uniform sampler2D uTex;
out vec4 Output;
in vec2 vUv;
void main() {
    Output = texture(uTex, vec2(vUv.x, 1.0 - vUv.y));
}
