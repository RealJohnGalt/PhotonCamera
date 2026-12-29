// The merged CFA is already black-subtracted and normalized, before lens shading or WB.
// Shift by the CFA phase and even part of the crop; pack odd offsets after recovery.
uniform sampler2D InputBuffer;
uniform ivec2 SourceShift;
uniform float Rail;

vec4 sensorQuad(ivec2 p) {
    ivec2 xy = 2*p + SourceShift;
    // Scalar layout: one site per texel (the zero-border accessor also
    // handles shifted edges and negative coordinates).
    vec4 v = vec4(texelFetch(InputBuffer, xy, 0).x,
             texelFetch(InputBuffer, xy + ivec2(1, 0), 0).x,
             texelFetch(InputBuffer, xy + ivec2(0, 1), 0).x,
             texelFetch(InputBuffer, xy + 1, 0).x);
    return max(v, vec4(0.));
}

vec4 readQuad(ivec2 p) {
    return min(sensorQuad(p) / Rail, vec4(1.));
}
