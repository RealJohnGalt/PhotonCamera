package com.particlesdevs.photoncamera.ui.camera;

import android.graphics.Bitmap;
import android.net.Uri;
import android.os.Handler;
import android.os.Looper;

import java.util.concurrent.CopyOnWriteArrayList;

/**
 * Latest-shot-wins state for a still that is captured but not yet saved.
 *
 * <p>Every shutter tap starts a new token and clears the previous shot's
 * snapshot, so the camera gallery icon and an early-opened gallery always
 * show the newest pending shot, never an older one. Listeners are posted
 * to the main thread. The held bitmap is display-sized (~320px), never a
 * full-resolution frame.
 */
public final class PendingCaptureState {
    private static volatile boolean pending;
    private static volatile long token;
    private static volatile Bitmap snapshot;
    // Set when the pending shot's file has been saved (still pending until
    // its thumbnail takes over on the camera icon). Lets the gallery swap
    // its synthetic pending page for the real output in place.
    private static volatile Uri savedUri;
    private static final CopyOnWriteArrayList<Runnable> listeners = new CopyOnWriteArrayList<>();
    private static final Handler MAIN = new Handler(Looper.getMainLooper());

    private PendingCaptureState() {
    }

    /** Starts a new pending shot, discarding any older shot's snapshot. */
    public static synchronized long begin() {
        token++;
        pending = true;
        snapshot = null;
        savedUri = null;
        notifyListeners();
        return token;
    }

    /** Marks the pending shot saved; the newest save wins (DNG then JPG). */
    public static synchronized void setSavedUri(Uri uri) {
        if (!pending || uri == null || uri.equals(savedUri)) {
            return;
        }
        savedUri = uri;
        notifyListeners();
    }

    public static Uri getSavedUri() {
        return savedUri;
    }

    /** Attaches the snapshot for {@code shotToken}; stale tokens are dropped. */
    public static synchronized void setSnapshot(long shotToken, Bitmap bitmap) {
        if (!pending || shotToken != token || bitmap == null) {
            return;
        }
        snapshot = bitmap;
        notifyListeners();
    }

    /** Marks the queue drained; the real saved thumbnail takes over. */
    public static synchronized void clear() {
        if (!pending && snapshot == null && savedUri == null) {
            return;
        }
        pending = false;
        snapshot = null;
        savedUri = null;
        notifyListeners();
    }

    public static boolean isPending() {
        return pending;
    }

    public static Bitmap getSnapshot() {
        return snapshot;
    }

    public static long getToken() {
        return token;
    }

    public static void addListener(Runnable listener) {
        if (listener != null) {
            listeners.addIfAbsent(listener);
        }
    }

    public static void removeListener(Runnable listener) {
        listeners.remove(listener);
    }

    private static void notifyListeners() {
        MAIN.post(() -> {
            for (Runnable listener : listeners) {
                listener.run();
            }
        });
    }
}
