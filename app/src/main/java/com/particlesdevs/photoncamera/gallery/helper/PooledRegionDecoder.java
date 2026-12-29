package com.particlesdevs.photoncamera.gallery.helper;

import android.app.ActivityManager;
import android.content.Context;
import android.graphics.Point;
import android.net.Uri;

import com.davemorrissey.labs.subscaleview.decoder.SkiaPooledImageRegionDecoder;

/**
 * {@link SkiaPooledImageRegionDecoder} with the library's recycle race fixed.
 *
 * <p>The library's lazy-init thread evaluates
 * {@code decoderPool != null && allowAdditionalDecoder(...)} outside any
 * try/catch; {@code recycle()} can null the pool and {@code context}
 * between the check and {@code isLowMemory()}, crashing the process with
 * an NPE on that thread. This subclass keeps its own application-context
 * reference (never nulled by recycle) and re-implements the admission
 * check against it. The remaining context uses in the library's lazy
 * init are inside try/catch and abort cleanly after recycle.
 */
public final class PooledRegionDecoder extends SkiaPooledImageRegionDecoder {

    private Context appContext;

    @Override
    public Point init(Context context, Uri uri) throws Exception {
        appContext = context.getApplicationContext();
        return super.init(context, uri);
    }

    @Override
    protected boolean allowAdditionalDecoder(int numberOfDecoders, long fileLength) {
        Context ctx = appContext;
        if (ctx == null) return false;
        if (numberOfDecoders >= 4) return false;
        if (fileLength > 0 && numberOfDecoders > (20L * 1024 * 1024) / fileLength) return false;
        if (numberOfDecoders >= Runtime.getRuntime().availableProcessors()) return false;
        ActivityManager am = (ActivityManager) ctx.getSystemService(Context.ACTIVITY_SERVICE);
        if (am == null) return false;
        ActivityManager.MemoryInfo mi = new ActivityManager.MemoryInfo();
        am.getMemoryInfo(mi);
        return !mi.lowMemory;
    }
}
