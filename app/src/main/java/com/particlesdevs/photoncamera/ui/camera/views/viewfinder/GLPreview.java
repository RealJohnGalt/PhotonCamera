package com.particlesdevs.photoncamera.ui.camera.views.viewfinder;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Matrix;
import android.graphics.Paint;
import android.graphics.Point;
import android.graphics.SurfaceTexture;
import android.hardware.display.DisplayManager;
import android.opengl.GLSurfaceView;
import android.os.Build;
import android.os.Handler;
import android.os.Looper;
import android.util.AttributeSet;
import android.view.Display;
import android.view.SurfaceControl;
import android.view.SurfaceHolder;
import android.view.TextureView;
import com.particlesdevs.photoncamera.circularbarlib.api.ManualModeConsole;
import com.particlesdevs.photoncamera.api.Settings;
import com.particlesdevs.photoncamera.app.PhotonCamera;

import javax.microedition.khronos.egl.EGL10;
import javax.microedition.khronos.egl.EGLConfig;
import javax.microedition.khronos.egl.EGLDisplay;
import javax.microedition.khronos.egl.EGLSurface;

public class GLPreview extends GLSurfaceView {
    MainRenderer mRenderer;
    public Point cameraSize;
    private TextureView.SurfaceTextureListener surfaceTextureListener;
    private Handler handler;
    private boolean isPlaceholder;
    private final Paint placeholderPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint placeholderFramePaint = new Paint(Paint.ANTI_ALIAS_FLAG);

    // True while the surface exists and the renderer owns a SurfaceTexture for
    // it. Mirrors TextureView#isAvailable() so the camera stack can tell whether
    // the preview consumer is ready without waiting for one-shot callbacks.
    // Resizing/repositioning the view recreates the GL surface, so the flag is
    // re-armed from every surface callback, not just from the renderer's
    // onSurfaceCreated (which only runs when the EGL context itself is new).
    private volatile boolean surfaceAlive = false;

    // Ultra HDR preview surface (opt-in): extended-range linear surface.
    private boolean mHdrSurfaceWanted;
    private boolean mHdrConfigFound;
    private float mHdrMaxLuminance;
    private float mHdrSdrRatio = 1f;

    public GLPreview(Context context) {
        super(context);
        init();
    }

    public GLPreview(Context context, AttributeSet attrs) {
        super(context, attrs);
        init();
    }

    private void init() {
        // In the layout editor there is no EGL context and the PhotonCamera singleton
        // is never created, so skip GL/OpenGL setup and render a static placeholder.
        if (isInEditMode()) {
            isPlaceholder = true;
            setBackgroundColor(Color.rgb(24, 24, 24));
            return;
        }
        handler = new Handler(Looper.getMainLooper());
        mRenderer = new MainRenderer(this);

        setEGLContextClientVersion(2);
        // Opaque RGBA8, no depth/stencil: the finder is fullscreen quads
        // only (no depth is ever tested), and a compositor-friendly
        // format keeps the layer eligible for hardware composition.
        // Ultra HDR preview (opt-in) swaps in an RGBA16F linear-colorspace
        // config so the blit can output extended-range values.
        mHdrSurfaceWanted = probeHdrSurface();
        if (mHdrSurfaceWanted) {
            setEGLConfigChooser(new HdrEglConfigChooser());
            setEGLWindowSurfaceFactory(new HdrWindowSurfaceFactory());
        } else {
            setEGLConfigChooser(8, 8, 8, 8, 0, 0);
        }
        setRenderer(mRenderer);
        setRenderMode(GLSurfaceView.RENDERMODE_WHEN_DIRTY);
    }

    /** Ultra HDR preview surface is opt-in and capability-gated. */
    private boolean probeHdrSurface() {
        try {
            Settings s = PhotonCamera.getSettings();
            boolean prefs = s != null && s.ultraHdr && s.ultraHdrPreview;
            // setExtendedRangeBrightness needs API 34, without it SDR frames end up on a PQ surface
            if (Build.VERSION.SDK_INT < 34) {
                android.util.Log.i("HdrPreview", "probe: sdk<34 prefs=" + prefs);
                return false;
            }
            DisplayManager dm = (DisplayManager) getContext().getSystemService(Context.DISPLAY_SERVICE);
            Display d = dm == null ? null : dm.getDisplay(Display.DEFAULT_DISPLAY);
            Display.HdrCapabilities caps = d == null ? null : d.getHdrCapabilities();
            mHdrMaxLuminance = caps == null ? 0f : caps.getDesiredMaxLuminance();
            if (d != null && Build.VERSION.SDK_INT >= 34 && d.isHdrSdrRatioAvailable()) {
                float r = d.getHdrSdrRatio();
                if (r >= 1f && r <= 20f) mHdrSdrRatio = r;
            }
            android.util.Log.i("HdrPreview", "hdrSdrRatio=" + mHdrSdrRatio
                    + " pqScale=" + (203f / mHdrSdrRatio));
            // The display ratio tracks panel brightness; keep the PQ
            // encode scale anchored as it changes.
            if (d != null && Build.VERSION.SDK_INT >= 34) {
                try {
                    d.registerHdrSdrRatioChangedListener(getContext().getMainExecutor(), disp -> {
                        try {
                            if (disp.isHdrSdrRatioAvailable()) {
                                float r = disp.getHdrSdrRatio();
                                if (r >= 1f && r <= 20f) {
                                    mHdrSdrRatio = r;
                                    final float scale = 203f / r;
                                    if (mRenderer != null) queueEvent(() -> mRenderer.setRawHwPqScale(scale));
                                }
                            }
                        } catch (Throwable ignored) {
                        }
                    });
                } catch (Throwable ignored) {
                }
            }
            boolean ok = prefs && caps != null && mHdrMaxLuminance >= 300f;
            android.util.Log.i("HdrPreview", "probe: prefs=" + prefs + " caps=" + (caps != null)
                    + " maxLum=" + mHdrMaxLuminance + " wanted=" + ok);
            return ok;
        } catch (Throwable t) {
            android.util.Log.i("HdrPreview", "probe failed: " + t);
            return false;
        }
    }

    /** Picks an RGBA16F linear-colorspace config for extended-range output. */
    private class HdrEglConfigChooser implements GLSurfaceView.EGLConfigChooser {
        @Override
        public EGLConfig chooseConfig(EGL10 egl, EGLDisplay display) {
            int[] count = new int[1];
            if (!egl.eglGetConfigs(display, null, 0, count) || count[0] == 0) {
                mHdrConfigFound = false;
                return null;
            }
            EGLConfig[] configs = new EGLConfig[count[0]];
            egl.eglGetConfigs(display, configs, count[0], count);
            android.util.Log.i("HdrPreview", "chooser: " + count[0] + " configs");
            int[] value = new int[1];
            // This driver does not expose EGL_GL_COLORSPACE_KHR via attrib
            // query; accept the 16-bit config and set the buffer dataspace
            // explicitly (scRGB) from applyHdrSurfaceConfig instead.
            for (EGLConfig c : configs) {
                if (!egl.eglGetConfigAttrib(display, c, EGL10.EGL_RED_SIZE, value) || value[0] < 16) continue;
                if (!egl.eglGetConfigAttrib(display, c, EGL10.EGL_GREEN_SIZE, value) || value[0] < 16) continue;
                if (!egl.eglGetConfigAttrib(display, c, EGL10.EGL_BLUE_SIZE, value) || value[0] < 16) continue;
                mHdrConfigFound = true;
                android.util.Log.i("HdrPreview", "chooser: 16-bit config found");
                // Holder callbacks fired before the chooser ran; re-apply
                // the surface config now that the choice is known.
                if (handler != null) handler.post(GLPreview.this::applyHdrSurfaceConfig);
                return c;
            }
            mHdrConfigFound = false;
            android.util.Log.i("HdrPreview", "chooser: no HDR config, falling back");
            return configs[0];
        }
    }

    /** Re-tags the window as BT2020 PQ whenever a resize recreates the EGL surface. */
    private class HdrWindowSurfaceFactory implements GLSurfaceView.EGLWindowSurfaceFactory {
        @Override
        public EGLSurface createWindowSurface(EGL10 egl, EGLDisplay display, EGLConfig config, Object window) {
            EGLSurface surface;
            try {
                surface = egl.eglCreateWindowSurface(display, config, window, null);
            } catch (IllegalArgumentException e) {
                // surface already gone, GLSurfaceView retries on null
                return null;
            }
            // eglCreateWindowSurface resets the window dataspace, so set it after
            if (mHdrConfigFound && surface != null && surface != EGL10.EGL_NO_SURFACE) {
                try {
                    System.loadLibrary("ncnnMl");
                    int rc = nativeSetDataSpace(((SurfaceHolder) window).getSurface(), 163971072); // ADATASPACE_BT2020_PQ
                    android.util.Log.i("HdrPreview", "setDataSpace(create) rc=" + rc);
                } catch (Throwable t) {
                    android.util.Log.i("HdrPreview", "setDataSpace(create) failed: " + t);
                }
            }
            return surface;
        }

        @Override
        public void destroySurface(EGL10 egl, EGLDisplay display, EGLSurface surface) {
            egl.eglDestroySurface(display, surface);
        }
    }

    /** Applies extended-range brightness/headroom once the surface exists. */
    private void applyHdrSurfaceConfig() {
        boolean active = false;
        if (mHdrSurfaceWanted && mHdrConfigFound) {
            try {
                if (Build.VERSION.SDK_INT >= 31) {
                    SurfaceControl sc = getSurfaceControl();
                    if (sc != null && sc.isValid()) {
                        // scRGB dataspace first (compositor engages HDR only
                        // for linear extended-range buffers).
                        try {
                            if (Build.VERSION.SDK_INT >= 28 && getHolder() != null
                                    && getHolder().getSurface() != null) {
                                System.loadLibrary("ncnnMl");
                                int rc = nativeSetDataSpace(getHolder().getSurface(), 163971072); // ADATASPACE_BT2020_PQ (HDR10 path; scRGB was clipped by SDM DEVICE composition)
                                android.util.Log.i("HdrPreview", "setDataSpace rc=" + rc);
                            }
                        } catch (Throwable t) {
                            android.util.Log.i("HdrPreview", "setDataSpace failed: " + t);
                        }
                        SurfaceControl.Transaction tx = new SurfaceControl.Transaction();
                        float ratio = Math.max(1f, mHdrMaxLuminance / 203f);
                        // scRGB recipe: tell SF the buffer's own HDR/SDR ratio
                        // (1.0 = SDR white at value 1.0, FP16 headroom above)
                        // and the desired display range. setDesiredHdrHeadroom
                        // alone left SF clipping values >1 to SDR white.
                        tx.setExtendedRangeBrightness(sc, 1.0f, ratio); // PQ buffers: current=1.0 per docs
                        tx.apply();
                        active = true;
                    }
                }
            } catch (Throwable t) {
                android.util.Log.i("HdrPreview", "surface config failed: " + t);
            }
        }
        android.util.Log.i("HdrPreview", "surface active=" + active + " wanted=" + mHdrSurfaceWanted
                + " configFound=" + mHdrConfigFound);
        final boolean on = active;
        final float pqScale = 203f / mHdrSdrRatio;
        if (mRenderer != null) queueEvent(() -> {
            mRenderer.setRawHwHdrSurfaceActive(on);
            mRenderer.setRawHwPqScale(pqScale);
        });
    }

    @Override
    public void draw(Canvas canvas) {
        if (isPlaceholder) {
            drawPlaceholder(canvas);
            return;
        }
        super.draw(canvas);
    }

    @Override
    protected void onDraw(Canvas canvas) {
        if (isPlaceholder) {
            drawPlaceholder(canvas);
            return;
        }
        super.onDraw(canvas);
    }

    private void drawPlaceholder(Canvas canvas) {
        int w = canvas.getWidth();
        int h = canvas.getHeight();
        placeholderPaint.setColor(Color.rgb(24, 24, 24));
        canvas.drawRect(0, 0, w, h, placeholderPaint);
        // A framed rectangle standing in for the camera viewfinder.
        placeholderFramePaint.setColor(Color.rgb(58, 58, 58));
        placeholderFramePaint.setStyle(Paint.Style.STROKE);
        placeholderFramePaint.setStrokeWidth(Math.max(2f, h / 150f));
        canvas.drawRect(0, 0, w, h, placeholderFramePaint);
        canvas.drawRect(0, 0, w * 3f / 4f, h * 3f / 4f, placeholderFramePaint);
    }

    public void fireOnSurfaceTextureAvailable(SurfaceTexture surfaceTexture, int w, int h) {
        // The renderer only calls this right after creating a fresh SurfaceTexture
        // for the current GL surface, so from this point on the preview consumer
        // exists and the camera can be opened against it.
        surfaceAlive = true;
        handler.post(() -> {
            if (surfaceTextureListener != null)
                surfaceTextureListener.onSurfaceTextureAvailable(surfaceTexture, w, h);
        });
    }

    public void fireOnSurfaceTextureDestroyed(SurfaceTexture surfaceTexture) {
        handler.post(() -> {
            if (surfaceTextureListener != null)
                surfaceTextureListener.onSurfaceTextureDestroyed(surfaceTexture);
        });
    }

    public void surfaceCreated(SurfaceHolder holder) {
        surfaceAlive = true;
        // Set dataspace before super creates the EGL surface: the driver
        // tags window buffers from the window dataspace at surface
        // creation when the config carries no explicit colorspace.
        if (mHdrSurfaceWanted && Build.VERSION.SDK_INT >= 28 && holder != null
                && holder.getSurface() != null) {
            try {
                System.loadLibrary("ncnnMl");
                int rc = nativeSetDataSpace(holder.getSurface(), 163971072); // ADATASPACE_BT2020_PQ (HDR10 path; scRGB was clipped by SDM DEVICE composition)
                android.util.Log.i("HdrPreview", "setDataSpace(pre-create) rc=" + rc);
            } catch (Throwable t) {
                android.util.Log.i("HdrPreview", "setDataSpace(pre-create) failed: " + t);
            }
        }
        super.surfaceCreated(holder);
        applyHdrSurfaceConfig();
    }

    public void surfaceDestroyed(SurfaceHolder holder) {
        // The system tore the GL surface down (activity stopped, app sent to
        // background, or the view was resized off the window); the old
        // SurfaceTexture can no longer receive frames.
        surfaceAlive = false;
        if (mRenderer != null) queueEvent(() -> mRenderer.setRawHwHdrSurfaceActive(false));
        super.surfaceDestroyed(holder);
    }

    public void surfaceChanged(SurfaceHolder holder, int format, int w, int h) {
        // A surviving surface after a resize: the renderer's texture is still
        // valid, so the preview consumer is available again even though
        // Renderer.onSurfaceCreated may not fire for this EGL context.
        surfaceAlive = true;
        super.surfaceChanged(holder, format, w, h);
        applyHdrSurfaceConfig();
        handler.post(() -> {
            if (surfaceTextureListener != null)
                surfaceTextureListener.onSurfaceTextureSizeChanged(getSurfaceTexture(), w, h);
        });
    }

    @Override
    public void onResume() {
        super.onResume();

        // mRenderer.onResume();
    }

    @Override
    public void onPause() {
        fireOnSurfaceTextureDestroyed(getSurfaceTexture());
        // mRenderer.onPause();
        super.onPause();
    }

    @Override
    protected void onLayout(boolean changed, int left, int top, int right, int bottom) {
        super.onLayout(changed, left, top, right, bottom);
    }

    // The preview surface's size is owned by ViewfinderEdgeBlurController: it is
    // the viewfinder frame by default, or the whole layout when the edge-blur
    // option is on. Its measurement therefore follows the layout params, and the
    // aspect-ratio logic lives in ViewfinderFrameView.

    public SurfaceTexture getSurfaceTexture() {
        return mRenderer == null ? null : mRenderer.getmSTexture();
    }

    public void setTransform(Matrix matrix) {

    }

    public void setManualModeConsole(ManualModeConsole console) {
        if (mRenderer != null) {
            mRenderer.setManualModeConsole(console);
        }
    }

    public void setOrientation(int or) {
        if (mRenderer != null) {
            mRenderer.setOrientation(or);
        }
    }

    /**
     * Requests one pre-peaking frame readback for the histogram/waveform scopes.
     * The callback fires on the GL thread with a copy of the RGBA pixels; a
     * newer request replaces an unserviced one.
     */
    public void requestAnalysisFrame(MainRenderer.AnalysisCallback callback) {
        if (mRenderer != null) {
            queueEvent(() -> mRenderer.requestAnalysis(callback));
        }
    }

    /** Queues one scan-mode frame readback (see MainRenderer.requestScan). */
    public void requestScanFrame(MainRenderer.ScanCallback callback) {
        if (mRenderer != null) {
            queueEvent(() -> mRenderer.requestScan(callback));
            requestRender();
        }
    }

    public void setMirror(boolean mirror) {
        mRenderer.setMirror(mirror);
        requestRender();
    }

    /** Configures the zero-copy RAW viewfinder. binFactor 1 = native Bayer, 2 = quad 2x2 bin. */
    public void setRawHwViewfinder(boolean enabled, int phaseByte, float black, float white,
                                   float[] wb, int rotationDeg, int binFactor) {
        if (mRenderer != null) {
            queueEvent(() -> mRenderer.setRawHwViewfinder(enabled, phaseByte, black, white, wb, rotationDeg, binFactor));
            requestRender();
        }
    }

    /** Synchronous (bounded) flush of the native EGLImage import cache on
     *  the GL thread; call before closing the RAW reader at session
     *  teardown so pinned gralloc buffers don't delay HAL recovery. */
    public void flushRawHwImports() {
        if (mRenderer == null) return;
        java.util.concurrent.CountDownLatch latch = new java.util.concurrent.CountDownLatch(1);
        queueEvent(() -> {
            try {
                mRenderer.clearRawHwImportCache();
            } catch (Throwable ignored) {
            } finally {
                latch.countDown();
            }
        });
        try {
            latch.await(1, java.util.concurrent.TimeUnit.SECONDS);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
    }

    /** Neutral point for fused-pass focus-peaking luma. */
    public void setRawHwWhitePoint(float[] neutral) {
        if (mRenderer != null) {
            queueEvent(() -> mRenderer.setRawHwWhitePoint(neutral));
            requestRender();
        }
    }

    /** Tone trunk coefficients for the fused RAW pass. */
    public void setRawHwTone(int model, float saturation, float contrast, float shadows, float highlights,
                             float baseContrast, float highlightRange,
                             float tonemapX1, float tonemapX2, float tonemapX3,
                             float saturationRed, float toneMix) {
        if (mRenderer != null) {
            queueEvent(() -> mRenderer.setRawHwTone(model, saturation, contrast, shadows, highlights,
                    baseContrast, highlightRange, tonemapX1, tonemapX2, tonemapX3,
                    saturationRed, toneMix));
            requestRender();
        }
    }

    /** Live viewfinder-slider trim (effective shadows/highlights). */
    public void setRawHwToneAdjust(float effectiveShadows, float highlights) {
        if (mRenderer != null) {
            queueEvent(() -> mRenderer.setRawHwToneAdjust(effectiveShadows, highlights));
            requestRender();
        }
    }

    /** Shadow denoise-lite strength/sigma (0 = off). */
    public void setRawHwDenoise(float amt, float sigma) {
        if (mRenderer != null) {
            queueEvent(() -> mRenderer.setRawHwDenoise(amt, sigma));
            requestRender();
        }
    }

    /** Stills-ABLC residual black floor (raw domain, per channel). */
    public void setRawHwBlackFloor(float[] floor3) {
        if (mRenderer != null) {
            queueEvent(() -> mRenderer.setRawHwBlackFloor(floor3));
            requestRender();
        }
    }

    /** LLF gain epsilon (noise-adaptive). */
    public void setRawHwLlfEps(float eps) {
        if (mRenderer != null) {
            queueEvent(() -> mRenderer.setRawHwLlfEps(eps));
            requestRender();
        }
    }

    /** LLF color-protection transfer (mode-derived; see RawVfToneSettings). */
    public void setRawHwLlfMode(boolean preserveLuma, float chromaGainCap, float chromaFadeLuma) {
        if (mRenderer != null) {
            queueEvent(() -> mRenderer.setRawHwLlfMode(preserveLuma, chromaGainCap, chromaFadeLuma));
            requestRender();
        }
    }

    /** LLF Tier-A LUT (512x24) + enable flag for the blit pass. */
    public void setRawHwLlf(boolean enabled, float[] lut512x24) {
        if (mRenderer != null) {
            queueEvent(() -> mRenderer.setRawHwLlf(enabled, lut512x24));
            requestRender();
        }
    }

    private static native int nativeSetDataSpace(android.view.Surface surface, int dataspace);

    /** Inverse exposure-curve LUT for the Ultra HDR preview gain estimate. */
    public void setRawHwInvCurve(float[] inv1024) {
        if (mRenderer != null) {
            queueEvent(() -> mRenderer.setRawHwInvCurve(inv1024));
            requestRender();
        }
    }

    /** Ultra HDR preview gain parameters (anchor scale + max gain in EV). */
    public void setRawHwGainParams(float anchor, float maxGain) {
        if (mRenderer != null) {
            queueEvent(() -> mRenderer.setRawHwGainParams(anchor, maxGain));
            requestRender();
        }
    }

    /** Opposed highlight reconstruction threshold (0 = off) for the fused pass. */
    public void setRawHwHighlightInpaint(float hlClipThreshold) {
        if (mRenderer != null) {
            queueEvent(() -> mRenderer.setRawHwHighlightInpaint(hlClipThreshold));
            requestRender();
        }
    }

    /** Pinch-focus point (sensor UV) for the RAW zoom crop centre. */
    public void setRawHwFocus(float focusX, float focusY) {
        if (mRenderer != null) {
            queueEvent(() -> mRenderer.setRawHwFocus(focusX, focusY));
            requestRender();
        }
    }

    public void setRawHwHsv(float[] rgb, int w, int h) {
        if (mRenderer != null) {
            queueEvent(() -> mRenderer.setRawHwHsv(rgb, w, h));
            requestRender();
        }
    }

    public void setRawHwPostLut(android.graphics.Bitmap bmp, int tiles) {
        if (mRenderer != null) {
            queueEvent(() -> mRenderer.setRawHwPostLut(bmp, tiles));
            requestRender();
        }
    }

    public void setRawHwExposureCurve(float[] curve1024, float adaptiveWhitePoint, float[] blackAdjRaw) {
        if (mRenderer != null) {
            queueEvent(() -> mRenderer.setRawHwExposureCurve(curve1024, adaptiveWhitePoint, blackAdjRaw));
            requestRender();
        }
    }

    /** Linear-frame callback for the fused exposure-curve analysis (5 Hz). */
    public void setRawHwLinearCallback(MainRenderer.LinearFrameCallback callback) {
        if (mRenderer != null) {
            queueEvent(() -> mRenderer.setRawHwLinearCallback(callback));
        }
    }

    /** Centre-crop fraction (1/digitalZoom) for the RAW viewfinder geometry. */
    public void setRawHwZoomFrac(float frac) {
        if (mRenderer != null) {
            queueEvent(() -> mRenderer.setRawHwZoomFrac(frac));
            requestRender();
        }
    }

    /** User render-scale ceiling (0.4..1.0) for the RAW viewfinder governor. */
    public void setRawHwUserScale(float frac) {
        if (mRenderer != null) {
            queueEvent(() -> mRenderer.setRawHwUserScale(frac));
            requestRender();
        }
    }

    /** ISO render-scale cap (1.0 = uncapped) for the RAW viewfinder governor. */
    public void setRawHwIsoScaleCap(float frac) {
        if (mRenderer != null) {
            queueEvent(() -> mRenderer.setRawHwIsoScaleCap(frac));
            requestRender();
        }
    }

    /** Per-channel black levels + CCM for the RAW quad viewfinder. */
    public void setRawQuadHwColor(float[] black3, float[] ccmColumnMajor) {
        if (mRenderer != null) {
            queueEvent(() -> mRenderer.setRawQuadHwColor(black3, ccmColumnMajor));
            requestRender();
        }
    }

    /** Per-position pattern blacks [TL,TR,BL,BR] for the fused pass. */
    public void setRawHwBlack4(float[] black4) {
        if (mRenderer != null) {
            queueEvent(() -> mRenderer.setRawHwBlack4(black4));
            requestRender();
        }
    }

    /** Queues a lens shading gain map (RGBA per texel) for the RAW quad viewfinder. */
    public void queueShadingMap(float[] rgbaGains, int cols, int rows) {
        if (mRenderer != null) {
            queueEvent(() -> mRenderer.queueShadingMap(rgbaGains, cols, rows));
            requestRender();
        }
    }

    /** Queues a HardwareBuffer for zero-copy RAW viewfinder rendering. */
    public void queueRawHardwareBuffer(android.hardware.HardwareBuffer hb, int width, int height, int shaderFmt) {
        if (mRenderer != null) {
            queueEvent(() -> mRenderer.queueRawHardwareBuffer(hb, width, height, shaderFmt));
            requestRender();
        }
    }

    /** Enables the HAL quad color correction in the viewfinder sharp pass. */
    public void setQuadColorFix(boolean enabled, float[] columnMajorMatrix) {
        if (mRenderer != null) {
            queueEvent(() -> mRenderer.setQuadColorFix(enabled, columnMajorMatrix));
            requestRender();
        }
    }

    /**
     * Begins settle tracking for an ISZ lens-switch mask (freezes the
     * presented frame until the sensor settles, then resumes live rendering
     * on its own). Safe to call before the renderer exists (layout editor):
     * no-op then.
     */
    public void beginPreviewSettleTracking() {
        if (mRenderer != null) mRenderer.beginSettleTracking();
    }

    /**
     * As above with an explicit frame threshold, reporting completion on the
     * UI thread once live rendering resumes (the aspect-switch fade reveal).
     * Re-arming replaces a listener that has not fired yet.
     */
    public void beginPreviewSettleTracking(Runnable onSettled, int frames) {
        if (mRenderer != null) mRenderer.beginSettleTracking(onSettled, frames);
    }

    /**
     * Async snapshot readback for the gallery thumbnail: reads back the
     * snapshot texture on the GL thread and delivers a top-row-first
     * Bitmap on the UI thread (null if no snapshot is valid). If a fresh
     * snapshot was just requested, delivery waits for that capture.
     * Safe from the UI thread.
     */
    public void captureSnapshotBitmap(java.util.function.Consumer<android.graphics.Bitmap> callback) {
        if (mRenderer == null) {
            post(() -> callback.accept(null));
            return;
        }
        queueEvent(() -> mRenderer.readSnapshotBitmap(callback));
    }

    /**
     * Queues a GPU-side snapshot of the next rendered frame (the current
     * capture), used to crossfade a mode/aspect switch. Safe from the UI thread.
     */
    public void requestSnapshot() {
        if (mRenderer != null) mRenderer.requestSnapshot();
    }

    /** Snapshot crossfade progress: 1 = the previous capture, 0 = live preview. */
    public void setSnapshotAlpha(float alpha) {
        if (mRenderer != null) mRenderer.setSnapshotAlpha(alpha);
    }

    /** Hard-clear any held snapshot layer (capture start hedge). */
    public void clearSnapshotLayer() {
        if (mRenderer != null) mRenderer.clearSnapshotLayer();
    }


    public boolean isAvailable() {
        return surfaceAlive && mRenderer != null && mRenderer.getmSTexture() != null;
    }

    public void setSurfaceTextureListener(TextureView.SurfaceTextureListener l) {
        this.surfaceTextureListener = l;
    }

    public void scale(int in_width, int in_height, int out_width, int out_height, int or) {
        mRenderer.scale(in_width, in_height, out_width, out_height, or);
    }

    /**
     * Enables/drives the live frosted-glass backdrops for the camera panels.
     * Pass specs built in this view's pixel space, or {@code null}/empty to
     * disable. Safe to call from the UI thread.
     */
    public void setPanelBlur(java.util.List<MainRenderer.PanelBlurSpec> specs) {
        if (mRenderer != null) {
            mRenderer.setPanelBlurSpecs(specs);
        }
    }

    /**
     * Sharp viewfinder rect in surface pixels (Android convention). The renderer
     * letterboxes the preview into it and paints the blurred backdrop around it.
     * Safe to call from the UI thread.
     */
    public void setSharpRect(android.graphics.Rect rect) {
        if (mRenderer != null) {
            mRenderer.setSharpRect(rect);
        }
    }

    /** Enables/disables the blurred backdrop around the sharp rect. */
    public void setEdgeBlurEnabled(boolean enabled) {
        if (mRenderer != null) {
            mRenderer.setEdgeBlurEnabled(enabled);
        }
    }

    /** Viewfinder-background tint opacity (0..1) over the blurred surround. */
    public void setEdgeScrimAlpha(float alpha) {
        if (mRenderer != null) {
            mRenderer.setEdgeScrimAlpha(alpha);
        }
    }

    /** Animates the warm-white selfie illumination surround on/off. */
    public void setIllumination(boolean on) {
        if (mRenderer != null) {
            mRenderer.setIllumination(on);
        }
    }

    /**
     * Rounds the sharp preview's corners so the blurred backdrop shows through
     * the cut corners (the round-edges option).
     */
    public void setRoundCorners(boolean enabled) {
        if (mRenderer != null) {
            mRenderer.setRoundCorners(enabled);
        }
    }
}