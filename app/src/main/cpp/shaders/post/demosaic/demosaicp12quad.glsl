uniform sampler2D RawBuffer;
uniform sampler2D GradBuffer;
#define demosw (1.0/10000.0)
uniform int CfaPattern;
uniform float NOISEO;
uniform float NOISES;
out float Output;
void main() {
    ivec2 xy = ivec2(gl_FragCoord.xy);
    // Quad phase: CfaPattern is the collapsed Bayer byte (0 RGGB, 1 GRBG,
    // 2 GBRG, 3 BGGR); XOR rotates the 2x2 block grid to the selected phase.
    ivec2 ph = ivec2(CfaPattern % 2, CfaPattern / 2);
    int fact1 = ((xy.x/2)%2) ^ ph.x;
    int fact2 = ((xy.y/2)%2) ^ ph.y;
    ivec2 shift = xy%2;
    if(fact1+fact2 != 1){
        // R/B block: interpolate green from the four nearest green samples
        // (one per direction, in the adjacent G blocks). Directional estimates
        // are blended with smooth inverse-gradient weights (no hard H/V switch,
        // which produced period-2 row striping).
        float center = texelFetch(RawBuffer, xy, 0).r;
        float gU = texelFetch(RawBuffer, xy+ivec2(0, -1-shift.y), 0).r;
        float gD = texelFetch(RawBuffer, xy+ivec2(0,  2-shift.y), 0).r;
        float gL = texelFetch(RawBuffer, xy+ivec2(-1-shift.x, 0), 0).r;
        float gR = texelFetch(RawBuffer, xy+ivec2( 2-shift.x, 0), 0).r;
        // GradBuffer: .r = horizontal neighbour difference, .g = vertical.
        float gradH = abs(texelFetch(GradBuffer, xy, 0).r - 0.5)
                    + abs(texelFetch(GradBuffer, xy+ivec2(-1-shift.x, 0), 0).r - 0.5)
                    + abs(texelFetch(GradBuffer, xy+ivec2( 2-shift.x, 0), 0).r - 0.5);
        float gradV = abs(texelFetch(GradBuffer, xy, 0).g - 0.5)
                    + abs(texelFetch(GradBuffer, xy+ivec2(0, -1-shift.y), 0).g - 0.5)
                    + abs(texelFetch(GradBuffer, xy+ivec2(0,  2-shift.y), 0).g - 0.5);
        float noiseVar = max(NOISES*max(center, 0.0) + NOISEO, 1e-6);
        float wH = 1.0/(gradH*gradH + noiseVar);
        float wV = 1.0/(gradV*gradV + noiseVar);
        Output = ((gL+gR)*0.5*wH + (gU+gD)*0.5*wV) / (wH+wV);
    }
    else {
        Output = float(texelFetch(RawBuffer, (xy), 0).x);
    }
}
