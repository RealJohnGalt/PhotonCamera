package com.particlesdevs.photoncamera.ui.camera.views;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.util.AttributeSet;
import android.view.View;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * Draws lens notches over the zoom slider track: one tick per native lens
 * zoom, positioned by fraction along the track (same padding box as the
 * slider). The notch at the current fraction draws taller and brighter;
 * reached notches are brighter than unreached ones. Decorative only.
 */
public class LensNotchView extends View {
    private static final float REACHED_ALPHA = 0.75f;
    private static final float UNREACHED_ALPHA = 0.4f;
    /** Fractions within this of the active fraction count as the current notch. */
    private static final float ACTIVE_EPSILON = 0.004f;

    private final Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final float density;
    private List<Float> fractions = Collections.emptyList();
    private float activeFraction;

    public LensNotchView(@NonNull Context context) {
        super(context);
        density = getResources().getDisplayMetrics().density;
        init();
    }

    public LensNotchView(@NonNull Context context, @Nullable AttributeSet attrs) {
        super(context, attrs);
        density = getResources().getDisplayMetrics().density;
        init();
    }

    private void init() {
        paint.setStrokeCap(Paint.Cap.ROUND);
        setImportantForAccessibility(IMPORTANT_FOR_ACCESSIBILITY_NO);
    }

    /** Sets the notch positions as fractions in [0, 1] along the track. */
    public void setNotches(@NonNull List<Float> newFractions) {
        fractions = newFractions.isEmpty()
                ? Collections.emptyList() : new ArrayList<>(newFractions);
        invalidate();
    }

    /** Highlights the notch at the current slider fraction. */
    public void setActiveFraction(float fraction) {
        if (Math.abs(fraction - activeFraction) > 0.0005f) {
            activeFraction = fraction;
            invalidate();
        }
    }

    @Override
    protected void onDraw(@NonNull Canvas canvas) {
        super.onDraw(canvas);
        if (fractions.isEmpty()) return;
        float left = getPaddingLeft();
        float right = getWidth() - getPaddingRight();
        if (right <= left || getHeight() <= 0) return;
        float centerY = getHeight() / 2f;
        float strokePx = Math.max(1f, 2f * density);
        float tickHalf = 7f * density;
        float tickHalfActive = 10f * density;
        paint.setStrokeWidth(strokePx);
        for (Float fraction : fractions) {
            if (fraction == null) continue;
            float f = Math.max(0f, Math.min(1f, fraction));
            float x = left + f * (right - left);
            boolean active = Math.abs(f - activeFraction) <= ACTIVE_EPSILON;
            float half = active ? tickHalfActive : tickHalf;
            float alpha = active ? 1f : (f <= activeFraction ? REACHED_ALPHA : UNREACHED_ALPHA);
            paint.setColor(Color.argb(Math.round(alpha * 255f), 255, 255, 255));
            canvas.drawLine(x, centerY - half, x, centerY + half, paint);
        }
    }
}
