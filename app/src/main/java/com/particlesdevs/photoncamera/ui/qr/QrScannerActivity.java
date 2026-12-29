package com.particlesdevs.photoncamera.ui.qr;

import android.app.Activity;
import android.content.Intent;
import android.os.Bundle;

import com.particlesdevs.photoncamera.ui.camera.CameraActivity;

/**
 * Trampoline activity named by the ROM's {@code config_defaultQrCodeComponent}:
 * brings up the main camera (keeping the user's last still mode, falling back
 * to MOTION from video modes) where QR scanning is always on, then finishes.
 * No camera session of its own.
 */
public class QrScannerActivity extends Activity {

    public static final String EXTRA_OPEN_SCAN = "com.particlesdevs.photoncamera.extra.OPEN_SCAN";

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        Intent intent = new Intent(this, CameraActivity.class);
        intent.putExtra(EXTRA_OPEN_SCAN, true);
        intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK
                | Intent.FLAG_ACTIVITY_SINGLE_TOP
                | Intent.FLAG_ACTIVITY_CLEAR_TOP);
        startActivity(intent);
        finish();
    }
}
