package com.particlesdevs.photoncamera.ui.camera.views.viewfinder;

import android.content.Context;
import android.graphics.Color;
import android.graphics.Matrix;
import android.util.Log;
import android.graphics.Point;
import android.graphics.Rect;
import android.graphics.SurfaceTexture;
import android.os.Handler;
import android.os.Looper;
import android.util.AttributeSet;
import android.view.Surface;
import android.view.SurfaceHolder;
import android.view.SurfaceView;

import androidx.core.content.ContextCompat;

import com.particlesdevs.photoncamera.R;
import com.particlesdevs.photoncamera.circularbarlib.api.ManualModeConsole;

/**
 * Vulkan viewfinder surface. API-compatible with the former GL-based
 * GLPreview (same setter surface used by CaptureController/CameraFragment)
 * but renders through VulkanVfRenderer instead of OpenGL.
 */
public class VulkanPreview extends SurfaceView implements SurfaceHolder.Callback {

    public interface ReadyListener {
        void onVfReady(int width, int height);
        void onVfResized(int width, int height);
        void onVfDestroyed();
    }

    /** Frosted-glass panel region (see MainRenderer.PanelBlurSpec formerly). */
    public static final class PanelBlurSpec {
        public final boolean enabled;
        public final float centerX;
        public final float centerY;
        public final float halfW;
        public final float halfH;
        public final float angle;
        public final float cornerRadius;
        public final float blurRadius;
        public final float alpha;
        public final float pillTop;
        public final float domeHeight;
        public final float shoulderRadius;

        public PanelBlurSpec(boolean enabled, float centerX, float centerY,
                             float halfW, float halfH, float angle,
                             float cornerRadius, float blurRadius, float alpha) {
            this(enabled, centerX, centerY, halfW, halfH, angle, cornerRadius,
                    blurRadius, alpha, 0f, 0f, 0f);
        }

        public PanelBlurSpec(boolean enabled, float centerX, float centerY,
                             float halfW, float halfH, float angle,
                             float cornerRadius, float blurRadius, float alpha,
                             float pillTop, float domeHeight, float shoulderRadius) {
            this.enabled = enabled;
            this.centerX = centerX;
            this.centerY = centerY;
            this.halfW = halfW;
            this.halfH = halfH;
            this.angle = angle;
            this.cornerRadius = cornerRadius;
            this.blurRadius = blurRadius;
            this.alpha = alpha;
            this.pillTop = pillTop;
            this.domeHeight = domeHeight;
            this.shoulderRadius = shoulderRadius;
        }
    }

    public Point cameraSize;
    private VulkanVfRenderer mRenderer;
    private ReadyListener mReadyListener;
    private Runnable mRawFailureListener;
    private Runnable mHalFailureListener;
    private volatile boolean surfaceAlive;
    private final Handler mMainHandler = new Handler(Looper.getMainLooper());

    public VulkanPreview(Context context) {
        super(context);
        init();
    }

    public VulkanPreview(Context context, AttributeSet attrs) {
        super(context, attrs);
        init();
    }

    private void init() {
        if (isInEditMode()) {
            setBackgroundColor(Color.rgb(24, 24, 24));
            return;
        }
        mRenderer = new VulkanVfRenderer(this, mMainHandler);
        mRenderer.setListener(new VulkanVfRenderer.Listener() {
            @Override public void onReady(int w, int h) {
                ReadyListener l = mReadyListener;
                if (l != null) l.onVfReady(w, h);
            }
            @Override public void onResized(int w, int h) {
                ReadyListener l = mReadyListener;
                if (l != null) l.onVfResized(w, h);
            }
            @Override public void onDestroyed() {
                ReadyListener l = mReadyListener;
                if (l != null) l.onVfDestroyed();
            }
            @Override public void onRawFailed() {
                Runnable r = mRawFailureListener;
                if (r != null) post(r);
            }
            @Override public void onHalFailed() {
                Runnable r = mHalFailureListener;
                if (r != null) post(r);
            }
        });
        float cornerPx = getResources().getDimension(R.dimen.viewfinder_round_corner_radius);
        mRenderer.setCornerRadiusPx(cornerPx);
        float blurPx = getResources().getDimension(R.dimen.cam_panel_blur_radius);
        int scrim = ContextCompat.getColor(getContext(), R.color.cam_panel_scrim);
        mRenderer.setEdgeDefaults(blurPx, Color.red(scrim) / 255f, Color.green(scrim) / 255f,
                Color.blue(scrim) / 255f, Color.alpha(scrim) / 255f);
        getHolder().addCallback(this);
    }

    public void setReadyListener(ReadyListener l) {
        mReadyListener = l;
    }

    public void setRawFailureListener(Runnable r) {
        mRawFailureListener = r;
    }

    public void setHalFailureListener(Runnable r) {
        mHalFailureListener = r;
    }

    @Override
    public void surfaceCreated(SurfaceHolder holder) {
        surfaceAlive = true;
        if (mRenderer != null) {
            int w = Math.max(1, holder.getSurfaceFrame().width());
            int h = Math.max(1, holder.getSurfaceFrame().height());
            mRenderer.onSurfaceCreated(holder.getSurface(), w, h);
        }
    }

    @Override
    public void surfaceChanged(SurfaceHolder holder, int format, int w, int h) {
        surfaceAlive = true;
        if (mRenderer != null) mRenderer.onSurfaceChanged(w, h);
    }

    @Override
    public void surfaceDestroyed(SurfaceHolder holder) {
        surfaceAlive = false;
        if (mRenderer != null) mRenderer.onSurfaceDestroyed();
    }

    public void onResume() {
        if (mRenderer != null) mRenderer.onResume();
    }

    public void onPause() {
        if (mRenderer != null) mRenderer.onPause();
    }

    public boolean isAvailable() {
        return surfaceAlive;
    }

    /** True when the holder surface is HAL-presented directly (no Vulkan
     *  presentation), so the surface must be frame-sized, not full-bleed. */
    private boolean mDirectHalTier;
    private boolean mLoggedHalDataspace;
    private Runnable mGeometryInvalidator;

    public void setGeometryInvalidator(Runnable r) {
        mGeometryInvalidator = r;
    }

    public boolean isDirectHalTier() {
        return mDirectHalTier;
    }

    public void setDirectHalTier(boolean direct) {
        if (mDirectHalTier == direct) return;
        mDirectHalTier = direct;
        Runnable r = mGeometryInvalidator;
        if (r != null) post(r);
    }

    public boolean isVulkanHalReady() {
        return mRenderer != null && mRenderer.isVulkanHalReady();
    }

    public boolean isVulkanNativeReady() {
        return mRenderer != null && mRenderer.isNativeReady();
    }

    public boolean isVulkanHalActive() {
        return mRenderer != null && mRenderer.isVulkanHalActive();
    }

    /** Presenter entry for HAL ImageReader frames (Vulkan HAL mode only).
     *  The caller (metering saver) retains Image ownership; the presenter
     *  works from its own HardwareBuffer reference. */
    public boolean presentHalImage(android.media.Image img) {
        if (!isVulkanHalActive() || img == null) return false;
        android.hardware.HardwareBuffer hb = img.getHardwareBuffer();
        if (hb == null) return false;
        mRenderer.queueHalFrame(hb, img.getWidth(), img.getHeight(), img.getFormat());
        return true;
    }

    /** No SurfaceTexture in the Vulkan design (HAL goes through ImageReader). */
    public SurfaceTexture getSurfaceTexture() {
        return null;
    }

    public void setTransform(Matrix matrix) {
        // No-op (matches the former GLPreview): orientation is handled in-shader.
    }

    public void setManualModeConsole(ManualModeConsole console) {
        if (mRenderer != null) mRenderer.setManualModeConsole(console);
    }

    public void setOrientation(int or) {
        if (mRenderer != null) mRenderer.setOrientation(or);
    }

    public void requestAnalysisFrame(VulkanVfRenderer.AnalysisCallback callback) {
        if (mRenderer != null) mRenderer.requestAnalysis(callback);
    }

    public void setMirror(boolean mirror) {
        if (mRenderer != null) mRenderer.setMirror(mirror);
    }

    public void setRawHwViewfinder(boolean enabled, int phaseByte, float black, float white,
                                   float[] wb, int rotationDeg, int binFactor) {
        if (mRenderer != null) {
            mRenderer.setRawHwViewfinder(enabled, phaseByte, black, white, wb, rotationDeg, binFactor);
        }
    }

    public void setRawHwWhitePoint(float[] neutral) {
        if (mRenderer != null) mRenderer.setRawHwWhitePoint(neutral);
    }

    public void setRawHwTone(int model, float saturation, float contrast, float shadows,
                             float baseContrast, float highlightRange,
                             float tonemapX1, float tonemapX2, float tonemapX3,
                             float saturationRed, float toneMix) {
        if (mRenderer != null) {
            mRenderer.setRawHwTone(model, saturation, contrast, shadows, baseContrast,
                    highlightRange, tonemapX1, tonemapX2, tonemapX3, saturationRed, toneMix);
        }
    }

    public void setRawHwDenoise(float amt, float sigma) {
        if (mRenderer != null) mRenderer.setRawHwDenoise(amt, sigma);
    }

    public void setRawHwBlackFloor(float[] floor3) {
        if (mRenderer != null) mRenderer.setRawHwBlackFloor(floor3);
    }

    public void setRawHwLlfEps(float eps) {
        if (mRenderer != null) mRenderer.setRawHwLlfEps(eps);
    }

    public void setRawHwLlf(boolean enabled, float[] lut512x24) {
        if (mRenderer != null) mRenderer.setRawHwLlf(enabled, lut512x24);
    }

    public void setRawHwHighlightInpaint(float hlClipThreshold) {
        if (mRenderer != null) mRenderer.setRawHwHighlightInpaint(hlClipThreshold);
    }

    public void setRawHwFocus(float focusX, float focusY) {
        if (mRenderer != null) mRenderer.setRawHwFocus(focusX, focusY);
    }

    public void setRawHwHsv(float[] rgb, int w, int h) {
        if (mRenderer != null) mRenderer.setRawHwHsv(rgb, w, h);
    }

    public void setRawHwPostLut(android.graphics.Bitmap bmp, int tiles) {
        if (mRenderer != null) mRenderer.setRawHwPostLut(bmp, tiles);
    }

    public void setRawHwExposureCurve(float[] curve1024, float adaptiveWhitePoint, float[] blackAdjRaw) {
        if (mRenderer != null) mRenderer.setRawHwExposureCurve(curve1024, adaptiveWhitePoint, blackAdjRaw);
    }

    public void setRawHwLinearCallback(VulkanVfRenderer.LinearFrameCallback callback) {
        if (mRenderer != null) mRenderer.setRawHwLinearCallback(callback);
    }

    public void setRawHwZoomFrac(float frac) {
        if (mRenderer != null) mRenderer.setRawHwZoomFrac(frac);
    }

    public void setRawHwUserScale(float frac) {
        if (mRenderer != null) mRenderer.setRawHwUserScale(frac);
    }

    public void setRawHwIsoScaleCap(float frac) {
        if (mRenderer != null) mRenderer.setRawHwIsoScaleCap(frac);
    }

    public void setHalPresentationEnabled(boolean enabled) {
        if (mRenderer != null) mRenderer.setHalPresentationEnabled(enabled);
    }

    public void setRawQuadHwColor(float[] black3, float[] ccmColumnMajor) {
        if (mRenderer != null) mRenderer.setRawQuadHwColor(black3, ccmColumnMajor);
    }

    public void setRawHwBlack4(float[] black4) {
        if (mRenderer != null) mRenderer.setRawHwBlack4(black4);
    }

    public void queueShadingMap(float[] rgbaGains, int cols, int rows) {
        if (mRenderer != null) mRenderer.queueShadingMap(rgbaGains, cols, rows);
    }

    public void flushImportCache() {
        if (mRenderer != null) mRenderer.flushImportCache();
    }

    public void queueRawImage(android.media.Image img, int width, int height, int shaderFmt) {
        if (mRenderer != null) {
            mRenderer.queueRawImage(img, width, height, shaderFmt);
        } else {
            try { img.close(); } catch (Throwable ignored) {}
        }
    }

    public void queueRawHardwareBuffer(android.hardware.HardwareBuffer hb, int width, int height, int shaderFmt) {
        if (mRenderer != null && hb != null) {
            mRenderer.queueRawHardwareBuffer(hb, width, height, shaderFmt);
        }
    }

    public void setQuadColorFix(boolean enabled, float[] columnMajorMatrix) {
        if (mRenderer != null) mRenderer.setQuadColorFix(enabled, columnMajorMatrix);
    }

    public void beginPreviewSettleTracking() {
        if (mRenderer != null) mRenderer.beginSettleTracking();
    }

    public void beginPreviewSettleTracking(Runnable onSettled, int frames) {
        if (mRenderer != null) mRenderer.beginSettleTracking(onSettled, frames);
    }

    public void requestSnapshot() {
        if (mRenderer != null) mRenderer.requestSnapshot();
    }

    public void setSnapshotAlpha(float alpha) {
        if (mRenderer != null) mRenderer.setSnapshotAlpha(alpha);
    }

    public void scale(int in_width, int in_height, int out_width, int out_height, int or) {
        cameraSize = new Point(out_width, out_height);
    }

    public void setPanelBlur(java.util.List<PanelBlurSpec> specs) {
        if (mRenderer != null) mRenderer.setPanelBlur(specs);
    }

    public void setSharpRect(Rect rect) {
        if (mRenderer != null) mRenderer.setSharpRect(rect);
    }

    public void setEdgeBlurEnabled(boolean enabled) {
        if (mRenderer != null) mRenderer.setEdgeBlurEnabled(enabled);
    }

    public void setRoundCorners(boolean enabled) {
        if (mRenderer != null) mRenderer.setRoundCorners(enabled);
    }

    /** Holder surface for direct HAL presentation (fallback tier). */
    public Surface getDirectSurface() {
        return surfaceAlive ? getHolder().getSurface() : null;
    }
}
