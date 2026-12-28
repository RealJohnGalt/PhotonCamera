package com.particlesdevs.photoncamera.ui.camera;

import android.graphics.Bitmap;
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
    private static final CopyOnWriteArrayList<Runnable> listeners = new CopyOnWriteArrayList<>();
    private static final Handler MAIN = new Handler(Looper.getMainLooper());

    private PendingCaptureState() {
    }

    /** Starts a new pending shot, discarding any older shot's snapshot. */
    public static synchronized long begin() {
        token++;
        pending = true;
        snapshot = null;
        notifyListeners();
        return token;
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
        if (!pending && snapshot == null) {
            return;
        }
        pending = false;
        snapshot = null;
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
