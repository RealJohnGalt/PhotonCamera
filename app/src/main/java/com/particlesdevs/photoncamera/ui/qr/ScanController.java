package com.particlesdevs.photoncamera.ui.qr;

import android.app.Activity;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Context;
import android.content.Intent;
import android.os.Handler;
import android.os.Looper;
import android.os.VibrationEffect;
import android.os.Vibrator;
import android.view.View;
import android.widget.Button;
import android.widget.TextView;
import android.widget.Toast;

import com.particlesdevs.photoncamera.R;
import com.particlesdevs.photoncamera.ui.camera.views.viewfinder.GLPreview;
import com.particlesdevs.photoncamera.ui.camera.views.viewfinder.MainRenderer;

import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Drives scan mode on top of the main viewfinder: throttled frame readbacks,
 * background decoding (zxing-cpp via {@link QrDecoder}), squircle overlay,
 * and the frosted result card (its blur region is registered through the
 * fragment's panel-blur machinery supplied as {@code blurRefresh}).
 */
public final class ScanController {

    private static final long IDLE_INTERVAL_MS = 1000;
    private static final long TRACKING_INTERVAL_MS = 150;
    private static final long SAME_CODE_COOLDOWN_MS = 4000;

    private final Activity activity;
    private final GLPreview preview;
    private final ScanOverlayView overlay;
    private final View cardRoot;
    private final TextView kindView;
    private final TextView contentView;
    private final Button primaryButton;
    private final Button copyButton;
    private final Button shareButton;
    private final Button dismissButton;
    private final Runnable blurRefresh;

    private final Handler mainHandler = new Handler(Looper.getMainLooper());
    private final ExecutorService decodeExecutor = Executors.newSingleThreadExecutor();

    private volatile boolean active;
    private volatile boolean decodeBusy;
    private boolean resultShown;
    private String lastDismissedText;
    private long lastDismissedAtMs;
    private BarcodeActions.Parsed currentParsed;
    private String currentRawText;

    private final Runnable scanTick = new Runnable() {
        @Override
        public void run() {
            if (!active) return;
            if (!decodeBusy && preview.isAvailable()) {
                decodeBusy = true;
                preview.requestScanFrame((rgba, w, h, sl, sb, sw, sh, surfW, surfH) -> {
                    final int fw = w, fh = h, fsl = sl, fsb = sb, fsw = sw, fsh = sh, fW = surfW, fH = surfH;
                    decodeExecutor.execute(() -> {
                        QrDecoder.Result result = QrDecoder.decode(rgba, fw, fh);
                        decodeBusy = false;
                        if (!active) return;
                        mainHandler.post(() -> {
                            // Keep the overlay clipped to the live viewfinder rect.
                            overlay.setSharpRect(fsl, fH - (fsb + fsh), fsl + fsw, fH - fsb);
                            if (result == null) return;
                            if (!active) return;
                            if (!resultShown) {
                                showResult(result, fw, fh, fsl, fsb, fsw, fsh, fW, fH);
                            } else if (result.text.equals(currentRawText)) {
                                // Keep the highlight glued to the code.
                                overlay.setDetectedCorners(mapCorners(result.corners,
                                        fw, fh, fsl, fsb, fsw, fsh, fW, fH));
                            }
                        });
                    });
                });
            }
            mainHandler.postDelayed(this, resultShown ? TRACKING_INTERVAL_MS : IDLE_INTERVAL_MS);
        }
    };

    public ScanController(Activity activity, GLPreview preview, ScanOverlayView overlay,
                          View cardRoot, TextView kindView, TextView contentView,
                          Button primaryButton, Button copyButton, Button shareButton,
                          Button dismissButton, Runnable blurRefresh) {
        this.activity = activity;
        this.preview = preview;
        this.overlay = overlay;
        this.cardRoot = cardRoot;
        this.kindView = kindView;
        this.contentView = contentView;
        this.primaryButton = primaryButton;
        this.copyButton = copyButton;
        this.shareButton = shareButton;
        this.dismissButton = dismissButton;
        this.blurRefresh = blurRefresh;

        primaryButton.setOnClickListener(v -> onPrimaryClick());
        copyButton.setOnClickListener(v -> copyCurrent());
        shareButton.setOnClickListener(v -> shareCurrent());
        dismissButton.setOnClickListener(v -> dismissResult());
    }

    public void setActive(boolean on) {
        if (on == active) return;
        active = on;
        mainHandler.removeCallbacks(scanTick);
        if (on) {
            overlay.setVisibility(View.VISIBLE);
            overlay.setDetectedCorners(null);
            mainHandler.post(scanTick);
        } else {
            hideCard();
            overlay.setDetectedCorners(null);
            overlay.setVisibility(View.GONE);
        }
    }

    private void showResult(QrDecoder.Result result, int frameW, int frameH,
                            int sharpLeft, int sharpBottom, int sharpW, int sharpH,
                            int surfW, int surfH) {
        String text = result.text;
        long now = android.os.SystemClock.uptimeMillis();
        if (text.equals(lastDismissedText) && now - lastDismissedAtMs < SAME_CODE_COOLDOWN_MS) {
            return;
        }
        resultShown = true;
        currentParsed = BarcodeActions.parse(text, result.format);
        currentRawText = text;

        overlay.setDetectedCorners(mapCorners(result.corners, frameW, frameH,
                sharpLeft, sharpBottom, sharpW, sharpH, surfW, surfH));
        kindView.setText(currentParsed.kind.labelRes);
        contentView.setText(currentParsed.displayText());
        primaryButton.setText(currentParsed.kind.primaryLabelRes);

        cardRoot.setVisibility(View.VISIBLE);
        cardRoot.setAlpha(0f);
        cardRoot.setScaleX(0.92f);
        cardRoot.setScaleY(0.92f);
        cardRoot.animate().alpha(1f).scaleX(1f).scaleY(1f).setDuration(180)
                .withEndAction(() -> cardRoot.post(blurRefresh)).start();
        cardRoot.post(blurRefresh);
        vibrate();
    }

    private void hideCard() {
        resultShown = false;
        currentParsed = null;
        currentRawText = null;
        if (overlay != null) overlay.setDetectedCorners(null);
        if (cardRoot != null && cardRoot.getVisibility() == View.VISIBLE) {
            cardRoot.setVisibility(View.GONE);
            cardRoot.post(blurRefresh);
        }
    }

    /** Shutter press dismisses a shown result card (scanning resumes). */
    public void onShutterPressed() {
        if (resultShown) dismissResult();
    }

    private void dismissResult() {
        lastDismissedText = currentRawText;
        lastDismissedAtMs = android.os.SystemClock.uptimeMillis();
        hideCard();
    }

    private void onPrimaryClick() {
        if (currentParsed == null) return;
        if (currentParsed.kind == BarcodeActions.Kind.WIFI) {
            if (currentParsed.connectWifi(activity)) {
                Toast.makeText(activity,
                        activity.getString(R.string.qr_kind_wifi) + ": " + currentParsed.ssid,
                        Toast.LENGTH_SHORT).show();
                dismissResult();
            } else {
                copyCurrent();
                Toast.makeText(activity, R.string.qr_connect_failed, Toast.LENGTH_LONG).show();
            }
            return;
        }
        Intent intent = currentParsed.primaryIntent();
        if (intent != null) {
            try {
                activity.startActivity(intent);
                dismissResult();
                return;
            } catch (Throwable ignored) {
                // Fall through to copy.
            }
        }
        copyCurrent();
    }

    private void copyCurrent() {
        if (currentRawText == null) return;
        ClipboardManager cm = (ClipboardManager) activity.getSystemService(Context.CLIPBOARD_SERVICE);
        if (cm != null) {
            cm.setPrimaryClip(ClipData.newPlainText("QR code", currentRawText));
            Toast.makeText(activity, R.string.qr_copied, Toast.LENGTH_SHORT).show();
        }
    }

    private void shareCurrent() {
        if (currentRawText == null) return;
        Intent send = new Intent(Intent.ACTION_SEND);
        send.setType("text/plain");
        send.putExtra(Intent.EXTRA_TEXT, currentRawText);
        try {
            activity.startActivity(Intent.createChooser(send, null));
        } catch (Throwable ignored) {
        }
    }

    private void vibrate() {
        try {
            Vibrator v = (Vibrator) activity.getSystemService(Context.VIBRATOR_SERVICE);
            if (v != null) v.vibrate(VibrationEffect.createOneShot(60, VibrationEffect.DEFAULT_AMPLITUDE));
        } catch (Throwable ignored) {
        }
    }

    /** Frame pixels (upright, top-left origin) -> overlay view coordinates. */
    private static float[] mapCorners(float[] frameXY, int frameW, int frameH,
                                      int sharpLeft, int sharpBottom, int sharpW, int sharpH,
                                      int surfW, int surfH) {
        if (frameXY == null || frameXY.length < 8 || frameW <= 0 || frameH <= 0) return null;
        float[] out = new float[8];
        for (int i = 0; i < 4; i++) {
            float fx = frameXY[i * 2] / frameW;
            float fy = frameXY[i * 2 + 1] / frameH;
            float vx = sharpLeft + fx * sharpW;
            float glY = sharpBottom + (1f - fy) * sharpH;
            out[i * 2] = vx;
            out[i * 2 + 1] = surfH - glY;
        }
        return out;
    }
}
