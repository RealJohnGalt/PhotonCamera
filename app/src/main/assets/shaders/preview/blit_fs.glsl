precision highp float;
uniform sampler2D uTex;
uniform float uCornerRadius;
uniform vec2 uSharpOrigin;
uniform vec2 uResolution;
out vec4 Output;
in vec2 vUv;
void main() {
    if (uCornerRadius > 0.0) {
        vec2 halfSize = uResolution * 0.5;
        vec2 local = gl_FragCoord.xy - uSharpOrigin;
        vec2 q = abs(local - halfSize) - (halfSize - vec2(uCornerRadius));
        float cornerDist = length(max(q, vec2(0.0)))
                + min(max(q.x, q.y), 0.0) - uCornerRadius;
        if (cornerDist > 0.0)
            discard;
    }
    Output = texture(uTex, vec2(vUv.x, 1.0 - vUv.y));
}
