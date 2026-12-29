package com.particlesdevs.photoncamera.ui.qr;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Path;
import android.os.SystemClock;
import android.util.AttributeSet;
import android.view.View;

/**
 * Scan-mode overlay: a soft scan band sweeping the full frame plus a
 * highlight polygon around the detected code (view coordinates). No
 * squircle/dim — detection runs on the whole frame.
 */
public class ScanOverlayView extends View {

    private final Paint boxPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Path boxPath = new Path();
    private final android.graphics.RectF sharpRect = new android.graphics.RectF();
    private boolean hasSharpRect;
    private float[] detectedCorners; // view coords, TL/TR/BL/BR pairs, or null

    /** Viewfinder rect in view coordinates; animation is clipped to it. */
    public void setSharpRect(float left, float top, float right, float bottom) {
        sharpRect.set(left, top, right, bottom);
        hasSharpRect = true;
        invalidate();
    }

    private final Runnable animator = new Runnable() {
        @Override
        public void run() {
            if (getVisibility() == VISIBLE) {
                invalidate();
                postDelayed(this, 16);
            }
        }
    };

    public ScanOverlayView(Context context) {
        super(context);
        init();
    }

    public ScanOverlayView(Context context, AttributeSet attrs) {
        super(context, attrs);
        init();
    }

    private void init() {
        setClickable(false);
        setFocusable(false);
        boxPaint.setColor(Color.rgb(105, 240, 174));
        boxPaint.setStyle(Paint.Style.STROKE);
        boxPaint.setStrokeWidth(dp(3f));
        boxPaint.setStrokeJoin(Paint.Join.ROUND);
    }

    /** Sets (or clears, with null) the detected-code highlight polygon in view coordinates. */
    public void setDetectedCorners(float[] cornersViewXY) {
        detectedCorners = cornersViewXY;
        invalidate();
    }

    @Override
    protected void onAttachedToWindow() {
        super.onAttachedToWindow();
        post(animator);
    }

    @Override
    protected void onDetachedFromWindow() {
        removeCallbacks(animator);
        super.onDetachedFromWindow();
    }

    @Override
    protected void onVisibilityChanged(View changedView, int visibility) {
        super.onVisibilityChanged(changedView, visibility);
        removeCallbacks(animator);
        if (visibility == VISIBLE) post(animator);
    }

    @Override
    protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);
        int w = getWidth(), h = getHeight();
        if (w <= 0 || h <= 0) return;

        // Detected-code highlight (continuously updated while shown).
        if (detectedCorners != null && detectedCorners.length >= 8) {
            boxPath.reset();
            boxPath.moveTo(detectedCorners[0], detectedCorners[1]);
            boxPath.lineTo(detectedCorners[2], detectedCorners[3]);
            boxPath.lineTo(detectedCorners[6], detectedCorners[7]);
            boxPath.lineTo(detectedCorners[4], detectedCorners[5]);
            boxPath.close();
            float pulse = 0.75f + 0.25f * (float) Math.sin(SystemClock.uptimeMillis() / 180.0);
            boxPaint.setAlpha((int) (255 * pulse));
            canvas.save();
            if (hasSharpRect) canvas.clipRect(sharpRect);
            canvas.drawPath(boxPath, boxPaint);
            canvas.restore();
        }
    }

    private float dp(float v) {
        return v * getResources().getDisplayMetrics().density;
    }
}
