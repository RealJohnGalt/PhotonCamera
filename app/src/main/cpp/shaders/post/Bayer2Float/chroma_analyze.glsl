// Chroma correction for opposed-highlight inpainting, from the accum
// row sums: per channel chroma = (sum/65536)/samples when samples > 100,
// written with a presence flag into a 1x1 RGBA16F image (rgb = chroma,
// a = flag). Bit-identical math to the former CPU computation; thread 0
// performs the reduction over the row buffer.
layout(local_size_x = 64, local_size_y = 1) in;
layout(std430, binding = 1) buffer Count { uint count[]; };
layout(std430, binding = 2) buffer Rows { int rows[]; };
layout(rgba16f, binding = 3) writeonly uniform image2D Chroma;
uniform int uRows;

void main() {
    if (gl_LocalInvocationID.x != 0u) return;
    vec3 chroma = vec3(0.0);
    float flag = 0.0;
    if (count[0] > 0u) {
        flag = 1.0;
        for (int c = 0; c < 3; ++c) {
            float sum = 0.0;
            float samples = 0.0;
            for (int y = 0; y < uRows; ++y) {
                sum += float(rows[y * 6 + c]);
                samples += float(rows[y * 6 + c + 3]);
            }
            if (samples > 100.0) chroma[c] = (sum / 65536.0) / samples;
        }
    }
    imageStore(Chroma, ivec2(0, 0), vec4(chroma, flag));
}
