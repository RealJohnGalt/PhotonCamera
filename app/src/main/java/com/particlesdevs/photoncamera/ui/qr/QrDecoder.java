package com.particlesdevs.photoncamera.ui.qr;

/**
 * Thin Java wrapper over the vendored zxing-cpp JNI decoder
 * ({@code cpp/android/qr_jni.cpp}). No Google SDK involved.
 */
public final class QrDecoder {

    static {
        System.loadLibrary("ncnnMl");
    }

    private QrDecoder() {
    }

    public static final class Result {
        public final String text;
        public final String format;
        /** Corner points in image pixels (upright, origin top-left): TL, TR, BL, BR as x,y pairs. */
        public final float[] corners;

        Result(String text, String format, float[] corners) {
            this.text = text;
            this.format = format;
            this.corners = corners;
        }
    }

    private static native String[] nativeDecode(byte[] rgba, int width, int height);

    /**
     * Decodes the first valid barcode in an RGBA frame whose rows are
     * bottom-up (glReadPixels order). Returns null when nothing is found.
     * Safe to call on any thread.
     */
    public static Result decode(byte[] bottomUpRgba, int width, int height) {
        if (bottomUpRgba == null || width <= 0 || height <= 0
                || bottomUpRgba.length < width * height * 4) {
            return null;
        }
        byte[] upright = flipRows(bottomUpRgba, width, height);
        String[] fields;
        try {
            fields = nativeDecode(upright, width, height);
        } catch (Throwable t) {
            return null;
        }
        if (fields == null || fields.length < 10 || fields[0] == null || fields[0].isEmpty()) {
            return null;
        }
        float[] corners = new float[8];
        try {
            for (int i = 0; i < 8; i++) corners[i] = Float.parseFloat(fields[2 + i]);
        } catch (NumberFormatException e) {
            return null;
        }
        return new Result(fields[0], fields[1], corners);
    }

    private static byte[] flipRows(byte[] src, int width, int height) {
        byte[] dst = new byte[src.length];
        int row = width * 4;
        for (int y = 0; y < height; y++) {
            System.arraycopy(src, (height - 1 - y) * row, dst, y * row, row);
        }
        return dst;
    }
}
