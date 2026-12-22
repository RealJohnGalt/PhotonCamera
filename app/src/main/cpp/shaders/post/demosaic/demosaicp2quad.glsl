uniform sampler2D RawBuffer;
uniform sampler2D GreenBuffer;
uniform int CfaPattern;

#include <utils/import_interpolation.glsl>
out vec3 Output;
// Color-difference interpolation: missing channel = green(p) + avg(raw_i - green_i)
// over same-color neighbours. Smoother than the previous ratio form, which
// amplified green-plane errors into period-2 striping.
float interpolateColor(in ivec2 coords, in ivec2 shift){
    ivec2 cent = ivec2(-1-shift.x,-1-shift.y);
    float gc = float(texelFetch(GreenBuffer, coords, 0).x);
    float d = 0.0;
    d += float(texelFetch(RawBuffer, (coords+ivec2(0,0)+cent), 0).x) - float(texelFetch(GreenBuffer, (coords+ivec2(0,0)+cent), 0).x);
    d += float(texelFetch(RawBuffer, (coords+ivec2(3,0)+cent), 0).x) - float(texelFetch(GreenBuffer, (coords+ivec2(3,0)+cent), 0).x);
    d += float(texelFetch(RawBuffer, (coords+ivec2(0,3)+cent), 0).x) - float(texelFetch(GreenBuffer, (coords+ivec2(0,3)+cent), 0).x);
    d += float(texelFetch(RawBuffer, (coords+ivec2(3,3)+cent), 0).x) - float(texelFetch(GreenBuffer, (coords+ivec2(3,3)+cent), 0).x);
    return gc + d * 0.25;
}
float interpolateColorx(in ivec2 coords, in ivec2 shift){
    ivec2 cent = ivec2(-1-shift.x,-1-shift.y);
    float gc = float(texelFetch(GreenBuffer, coords, 0).x);
    float d = 0.0;
    d += float(texelFetch(RawBuffer, (coords+ivec2(cent.x,0)), 0).x) - float(texelFetch(GreenBuffer, (coords+ivec2(cent.x,0)), 0).x);
    d += float(texelFetch(RawBuffer, (coords+ivec2(cent.x+3,0)), 0).x) - float(texelFetch(GreenBuffer, (coords+ivec2(cent.x+3,0)), 0).x);
    return gc + d * 0.5;
}
float interpolateColory(in ivec2 coords, in ivec2 shift){
    ivec2 cent = ivec2(-1-shift.x,-1-shift.y);
    float gc = float(texelFetch(GreenBuffer, coords, 0).x);
    float d = 0.0;
    d += float(texelFetch(RawBuffer, (coords+ivec2(0,cent.y)), 0).x) - float(texelFetch(GreenBuffer, (coords+ivec2(0,cent.y)), 0).x);
    d += float(texelFetch(RawBuffer, (coords+ivec2(0,cent.y+3)), 0).x) - float(texelFetch(GreenBuffer, (coords+ivec2(0,cent.y+3)), 0).x);
    return gc + d * 0.5;
}
void main() {
    ivec2 xy = ivec2(gl_FragCoord.xy);
    // Quad phase: CfaPattern is the collapsed Bayer byte (0 RGGB, 1 GRBG,
    // 2 GBRG, 3 BGGR); XOR rotates the 2x2 block grid to the selected phase.
    ivec2 ph = ivec2(CfaPattern % 2, CfaPattern / 2);
    int fact1 = ((xy.x/2)%2) ^ ph.x;
    int fact2 = ((xy.y/2)%2) ^ ph.y;
    ivec2 shift = xy%2;
    xy+=ivec2(0,yOffset);
    if(fact1 ==0 && fact2 == 0) {//rggb
        Output.g = texelFetch(GreenBuffer, (xy), 0).x;
        Output.r = float(texelFetch(RawBuffer, (xy), 0).x);
        Output.b = interpolateColor(xy,shift);
    } else
    if(fact1 ==1 && fact2 == 0) {//grbg
        Output.g = texelFetch(GreenBuffer, (xy), 0).x;
        Output.r = interpolateColorx(xy,shift);
        Output.b = interpolateColory(xy,shift);

    } else
    if(fact1 ==0 && fact2 == 1) {//gbrg
        Output.g = texelFetch(GreenBuffer, (xy), 0).x;
        Output.b = interpolateColorx(xy,shift);
        Output.r = interpolateColory(xy,shift);

    } else  {//bggr
        Output.g = texelFetch(GreenBuffer, (xy), 0).x;
        Output.b = float(texelFetch(RawBuffer, (xy), 0).x);
        Output.r = interpolateColor(xy,shift);
    }
    //Output.rb = vec2(Output.g);
    Output = clamp(Output,0.0,1.0);
}
