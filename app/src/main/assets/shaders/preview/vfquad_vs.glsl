in vec2 vPosition;
in vec2 vTexCoord;
out vec2 vUv;
void main() {
    gl_Position = vec4(vPosition.x, vPosition.y, 0.0, 1.0);
    vUv = vTexCoord;
}
