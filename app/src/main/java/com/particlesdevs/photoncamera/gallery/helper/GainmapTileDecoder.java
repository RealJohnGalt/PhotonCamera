package com.particlesdevs.photoncamera.gallery.helper;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.BitmapRegionDecoder;
import android.graphics.ColorSpace;
import android.graphics.Gainmap;
import android.graphics.ImageDecoder;
import android.graphics.Point;
import android.graphics.Rect;
import android.net.Uri;
import android.os.Build;

import com.davemorrissey.labs.subscaleview.decoder.ImageRegionDecoder;

import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;

/**
 * SSIV region decoder for Ultra HDR pages: SDR tiles are premultiplied by
 * the image gainmap (expanded to linear gains once per page) into FP16
 * tiles at decode time. Tiles carry no gainmap metadata, so HWUI draws
 * them as ordinary extended-range bitmaps — no per-tile gainmap shader
 * application or Vulkan image churn on the render thread (measured at
 * seconds per swipe session with hardware-bitmap gainmap tiles).
 * Falls back to plain SDR tiles whenever gainmap data is unavailable.
 */
public final class GainmapTileDecoder implements ImageRegionDecoder {

    static {
        System.loadLibrary("ncnnMl");
    }

    private static native int nativeExpandGainmap(Bitmap gainmapContents, byte[] pixels,
            float[] ratioMin, float[] ratioMax, float[] gamma, boolean invert,
            FloatBuffer outGain);

    private static native void nativePremultiply(byte[] tileArgb, int tileW, int tileH,
            int srcLeft, int srcTop, int sampleSize, int imgW, int imgH,
            FloatBuffer gain, int gainW, int gainH, float[] epsSdr, float[] epsHdr,
            Bitmap outBitmap);

    private Context context;
    private Uri uri;
    private Point dimensions;
    private BitmapRegionDecoder regions;
    private ColorSpace colorSpace;

    // Expanded per-channel linear gains (gainW*gainH*3), or null when unavailable.
    private FloatBuffer expandedGain;
    private int gainW, gainH;
    private float[] epsSdr = new float[3];
    private float[] epsHdr = new float[3];
    private volatile boolean gainmapTried;
    private volatile boolean gainmapReady;

    /** Expanded gains keyed by uri string; filled ahead of time by prewarm(). */
    private static final class Expanded {
        final java.nio.FloatBuffer gain;
        final int w, h;
        final float[] epsS, epsH;

        Expanded(java.nio.FloatBuffer gain, int w, int h, float[] epsS, float[] epsH) {
            this.gain = gain;
            this.w = w;
            this.h = h;
            this.epsS = epsS;
            this.epsH = epsH;
        }
    }

    private static final java.util.concurrent.ConcurrentHashMap<String, Expanded> CACHE =
            new java.util.concurrent.ConcurrentHashMap<>();
    private static final int CACHE_MAX = 6;

    private static void cachePut(String key, Expanded e) {
        if (CACHE.size() >= CACHE_MAX && !CACHE.containsKey(key)) {
            String eldest = CACHE.keySet().iterator().next();
            CACHE.remove(eldest);
        }
        CACHE.put(key, e);
    }

    /**
     * Expands a page's gainmap off the tile-decode critical path (probe
     * decode costs ~0.5s). Called from header prefetch when a page is
     * known Ultra HDR; tile threads then hit the cache instantly.
     */
    public static void prewarm(Context context, Uri uri) {
        if (context == null || uri == null) return;
        String key = uri.toString();
        if (CACHE.containsKey(key)) return;
        Context app = context.getApplicationContext();
        com.particlesdevs.photoncamera.gallery.helper.GalleryExecutors.decode().execute(() -> {
            Expanded e = expandFor(app, uri);
            if (e != null) cachePut(key, e);
        });
    }

    private static Expanded expandFor(Context context, Uri uri) {
        if (Build.VERSION.SDK_INT < 34 || context == null || uri == null) return null;
        Bitmap probe = null;
        try {
            ImageDecoder.Source source = ImageDecoder.createSource(context.getContentResolver(), uri);
            probe = ImageDecoder.decodeBitmap(source, (decoder, info, src) -> {
                decoder.setMutableRequired(false);
                // Software allocator: gainmap contents then arrive as a
                // plain ARGB bitmap we can expand natively.
                decoder.setAllocator(ImageDecoder.ALLOCATOR_SOFTWARE);
                decoder.setTargetSampleSize(64);
            });
            if (probe == null || !probe.hasGainmap()) return null;
            Gainmap gainmap = probe.getGainmap();
            if (gainmap == null) return null;
            Bitmap contents = gainmap.getGainmapContents();
            if (contents == null) return null;
            int gw = contents.getWidth(), gh = contents.getHeight();
            if (gw <= 0 || gh <= 0) return null;
            // copyPixelsToBuffer works for hardware bitmaps (Canvas draw does not).
            byte[] contentBytes = new byte[gw * gh * 8];
            contents.copyPixelsToBuffer(ByteBuffer.wrap(contentBytes));
            FloatBuffer out = ByteBuffer.allocateDirect(gw * gh * 3 * 4)
                    .order(ByteOrder.nativeOrder()).asFloatBuffer();
            boolean invert = gainmap.getGainmapDirection() == Gainmap.GAINMAP_DIRECTION_HDR_TO_SDR;
            int ok = nativeExpandGainmap(contents, contentBytes,
                    gainmap.getRatioMin(), gainmap.getRatioMax(), gainmap.getGamma(),
                    invert, out);
            if (ok != 1) return null;
            float[] es = new float[3], eh = new float[3];
            float[] ges = gainmap.getEpsilonSdr();
            float[] geh = gainmap.getEpsilonHdr();
            if (ges != null && ges.length >= 3) es = ges;
            if (geh != null && geh.length >= 3) eh = geh;
            return new Expanded(out, gw, gh, es, eh);
        } catch (Throwable t) {
            return null;
        } finally {
            if (probe != null && !probe.isRecycled()) probe.recycle();
        }
    }

    @Override
    public Point init(Context context, Uri uri) throws Exception {
        this.context = context.getApplicationContext();
        this.uri = uri;
        try (InputStream is = context.getContentResolver().openInputStream(uri)) {
            if (is == null) throw new IOException("openInputStream null");
            BitmapFactory.Options opts = new BitmapFactory.Options();
            opts.inJustDecodeBounds = true;
            BitmapFactory.decodeStream(is, null, opts);
            if (opts.outWidth <= 0 || opts.outHeight <= 0) throw new IOException("invalid bounds");
            dimensions = new Point(opts.outWidth, opts.outHeight);
            colorSpace = opts.outColorSpace;
        }
        try (InputStream input = context.getContentResolver().openInputStream(uri)) {
            if (input != null) regions = BitmapRegionDecoder.newInstance(input, false);
        } catch (IOException unsupported) {
            regions = null;
        }
        return dimensions;
    }

    /**
     * Resolves expanded gains for this page: cache hit (prewarmed during
     * header prefetch) is instant; miss falls back to a synchronous probe
     * on this decode thread (first visit only).
     */
    private synchronized void ensureGainmapExpanded() {
        if (gainmapReady) return;
        if (context == null || uri == null) return;
        String key = uri.toString();
        Expanded hit = CACHE.get(key);
        if (hit != null) {
            applyExpanded(hit);
            return;
        }
        if (gainmapTried) return;
        gainmapTried = true;
        Expanded expanded = expandFor(context, uri);
        if (expanded == null) return;
        cachePut(key, expanded);
        applyExpanded(expanded);
    }

    private void applyExpanded(Expanded e) {
        expandedGain = e.gain;
        gainW = e.w;
        gainH = e.h;
        epsSdr = e.epsS;
        epsHdr = e.epsH;
        gainmapReady = true;
    }

    @Override
    public Bitmap decodeRegion(Rect sRect, int sampleSize) {
        Bitmap sdrTile = regions != null ? decodeSdrTile(sRect, sampleSize) : null;
        if (sdrTile == null) sdrTile = fallbackDecode(sRect, sampleSize);
        if (sdrTile == null) return null;
        ensureGainmapExpanded();
        if (!gainmapReady || expandedGain == null) return sdrTile;
        Bitmap argbTile = sdrTile;
        boolean converted = false;
        try {
            int tw = sdrTile.getWidth(), th = sdrTile.getHeight();
            if (sdrTile.getConfig() != Bitmap.Config.ARGB_8888) {
                // Region decoder returned e.g. RGBA_1010102 for 10-bit sources;
                // normalize through a software copy for the native kernel.
                argbTile = Bitmap.createBitmap(tw, th, Bitmap.Config.ARGB_8888);
                new android.graphics.Canvas(argbTile).drawBitmap(sdrTile, 0, 0, null);
                converted = true;
            }
            byte[] argb = new byte[tw * th * 4];
            ByteBuffer buf = ByteBuffer.wrap(argb);
            argbTile.copyPixelsToBuffer(buf);
            Bitmap out = Bitmap.createBitmap(tw, th, Bitmap.Config.RGBA_F16, true,
                    colorSpace != null ? colorSpace : ColorSpace.get(ColorSpace.Named.SRGB));
            nativePremultiply(argb, tw, th, sRect.left, sRect.top, sampleSize,
                    dimensions.x, dimensions.y, expandedGain, gainW, gainH,
                    epsSdr, epsHdr, out);
            if (converted && !argbTile.isRecycled()) argbTile.recycle();
            if (sdrTile != out && !sdrTile.isRecycled()) sdrTile.recycle();
            return out;
        } catch (Throwable t) {
            return sdrTile;
        }
    }

    private Bitmap decodeSdrTile(Rect sRect, int sampleSize) {
        BitmapFactory.Options opts = new BitmapFactory.Options();
        opts.inSampleSize = sampleSize;
        opts.inPreferredConfig = Bitmap.Config.ARGB_8888;
        opts.inPreferredColorSpace = ColorSpace.get(ColorSpace.Named.SRGB);
        try {
            return regions.decodeRegion(sRect, opts);
        } catch (IllegalArgumentException | OutOfMemoryError e) {
            return null;
        }
    }

    private Bitmap fallbackDecode(Rect sRect, int sampleSize) {
        try (InputStream is = context.getContentResolver().openInputStream(uri)) {
            if (is == null) return null;
            BitmapFactory.Options opts = new BitmapFactory.Options();
            opts.inSampleSize = sampleSize;
            opts.inPreferredConfig = Bitmap.Config.ARGB_8888;
            Bitmap full = BitmapFactory.decodeStream(is, null, opts);
            if (full == null) return null;
            int sample = Math.max(1, sampleSize);
            int left = sRect.left / sample;
            int top = sRect.top / sample;
            int w = sRect.width() / sample;
            int h = sRect.height() / sample;
            left = Math.max(0, Math.min(left, full.getWidth() - 1));
            top = Math.max(0, Math.min(top, full.getHeight() - 1));
            w = Math.min(w, full.getWidth() - left);
            h = Math.min(h, full.getHeight() - top);
            if (w <= 0 || h <= 0) return full;
            Bitmap cropped = Bitmap.createBitmap(full, left, top, w, h);
            if (cropped != full) full.recycle();
            return cropped;
        } catch (Exception e) {
            return null;
        }
    }

    @Override
    public boolean isReady() {
        return dimensions != null && uri != null;
    }

    @Override
    public void recycle() {
        dimensions = null;
        uri = null;
        context = null;
        if (regions != null) regions.recycle();
        regions = null;
        colorSpace = null;
        expandedGain = null;
        gainmapReady = false;
        gainmapTried = false;
    }
}
