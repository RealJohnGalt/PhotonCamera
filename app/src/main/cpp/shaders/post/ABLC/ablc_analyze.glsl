// Per-channel black level from the binned histogram, replicating the CPU
// ABLC search exactly: first bin whose cumulative count reaches total/100,
// black = bin/(bins-1) - uNoiseTerm, clamped to [0, uClampMax], scaled by
// uScale. Single workgroup of 256 threads (bins == 256 path only); thread 0
// performs the scan over shared bins and writes the 3x1 result image.
layout(local_size_x = 256, local_size_y = 1) in;
layout(std430, binding = 1) buffer Bins { uint bins[]; };
layout(rgba16f, binding = 2) writeonly uniform image2D BlackLevels;
uniform float uNoiseTerm;
uniform float uClampMax;
uniform float uScale;
shared uint sh[256];

void main() {
    int i = int(gl_LocalInvocationID.x);
    if (i != 0) return;
    vec3 bl = vec3(0.0);
    for (int c = 0; c < 3; ++c) {
        uint total = 0;
        for (int k = 0; k < 256; ++k) total += bins[c * 256 + k];
        uint target = total / 100u;
        uint sum = 0;
        for (int k = 0; k < 256; ++k) {
            sum += bins[c * 256 + k];
            if (sum >= target) {
                float black = float(k) / 255.0 - uNoiseTerm;
                bl[c] = clamp(black, 0.0, uClampMax) * uScale;
                break;
            }
        }
    }
    imageStore(BlackLevels, ivec2(0, 0), vec4(bl, 0.0));
}
