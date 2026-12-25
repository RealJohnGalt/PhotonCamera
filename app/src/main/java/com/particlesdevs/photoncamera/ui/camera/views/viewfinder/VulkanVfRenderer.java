package com.particlesdevs.photoncamera.ui.camera.views.viewfinder;

import android.graphics.Bitmap;
import android.graphics.SurfaceTexture;
import android.hardware.HardwareBuffer;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.Looper;
import android.util.Log;
import android.view.Choreographer;
import android.view.Surface;

import com.particlesdevs.photoncamera.app.PhotonCamera;
import com.particlesdevs.photoncamera.circularbarlib.api.ManualModeConsole;

import java.util.Arrays;
import java.util.List;

/**
 * Vulkan viewfinder renderer (replaces the former GL MainRenderer).
 *
 * <p>All mutable state is confined to the "VulkanVf" render thread; every
 * setter posts to it, mirroring the old GLSurfaceView.queueEvent pattern.
 * Frames are submitted only on vsync ticks with new work (new source
 * frame, config change, snapshot/analysis pending, or linear-analysis
 * cadence) — idle vsyncs cost nothing.
 */
public final class VulkanVfRenderer {

    public interface LinearFrameCallback {
        void onLinearFrame(short[] halfRgba, short[] maxpoolRgba, int width, int height);
    }

    public interface AnalysisCallback {
        void onAnalysisFrame(byte[] rgba, int width, int height);
    }

    public interface Listener {
        void onReady(int w, int h);
        void onResized(int w, int h);
        void onDestroyed();
        void onRawFailed();
        void onHalFailed();
    }

    static {
        System.loadLibrary("ncnnMl");
    }

    private static final String TAG = "VulkanVf";
    private static final int LINEAR_W = 512, LINEAR_H = 384;
    private static final int AHARDWAREBUFFER_FORMAT_Y8Cb8Cr8_420 = 0x23;
    private static final int USAGE_GPU_SAMPLED = 0x100;

    private final VulkanPreview mView;
    private final Handler mMainHandler;
    private final HandlerThread mThread;
    private final Handler mHandler;
    private Listener mListener;

    private long mNative;
    private boolean mNativeTried;

    // Surface state (render thread except surfaceAlive which is volatile).
    private Surface mSurface;
    private int mSurfW, mSurfH;
    private volatile boolean mSurfaceAlive;
    private volatile boolean mSwapchainReady;
    private volatile boolean mHalReady;
    private boolean mHalProbed;
    private boolean mPaused;
    private boolean mFrameCbPending;
    private volatile boolean mDirty = true;
    private int mMode; // 0 off/direct, 1 RAW, 2 HAL

    // RAW state
    private boolean mRawEnabled;
    private int mRawPhase, mRawBin = 1;
    private float[] mBlack3 = new float[]{64f, 64f, 64f};
    private float[] mBlack4 = new float[]{64f, 64f, 64f, 64f};
    private float mWhite = 1023f;
    private float[] mCcm = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    private float[] mNeutral = {1f, 1f, 1f};
    private int mRotationDeg;
    private boolean mMirror;
    private float mZoomFrac = 1f;
    private float mFocusX = 0.5f, mFocusY = 0.5f;
    private float mCropFracX = 1f, mCropFracY = 1f;
    private int mToneModel;
    private float mToneSaturation = 1f, mToneContrast, mToneShadows, mToneBaseContrast;
    private float mToneHighlightRange = 1f;
    private float mTonemapX1, mTonemapX2, mTonemapX3;
    private float[] mToneMapCoeffs = {-2f, 3f, 0f, 0f};
    private float mToneSaturationRed;
    private float mAdaptiveWhitePoint = 1f;
    private float[] mBlackAdj = new float[3];
    private float[] mBlackFloor = new float[3];
    private float mHlClip;
    private float mExposureOn;
    private ManualModeConsole mManualModeConsole;

    // Texture uploads (pending, executed on render thread in doFrame).
    private float[] mPendingShading;
    private int mPendingShadingCols, mPendingShadingRows;
    private boolean mShadingValid;
    private float[] mPendingHsv;
    private int mPendingHsvW, mPendingHsvH;
    private boolean mHsvValid;
    private Bitmap mPendingLutBitmap;
    private int mPendingLutTiles;
    private boolean mLutValid;
    private int mLutTiles;
    private float[] mPendingCurve;
    private boolean mCurveValid;
    private float[] mPendingLlfLut;
    private float[] mUploadedLlfLut;
    private float[] mUploadedCurve;
    private boolean mLlfLutValid;

    // LLF / denoise (blit + pyramid)
    private boolean mLlfEnabled;
    private float mLlfEps = 1f / 4096f;
    private float mDenoiseAmt, mDenoiseSigma = 0.05f;
    private boolean mPyramidValid;
    private int mBuiltContentVersion = -1;
    private long mLastNativeGen;
    private long mBuiltFusedGen = -1;
    private boolean mBuiltHalfStart;
    private int mBuiltBaseW, mBuiltBaseH;
    private int mContentVersion;
    private volatile boolean mConfigDirty = true;
    private volatile boolean mBlitDirty = true;
    private boolean mHalfStart;
    private int mSentBaseW = -1, mSentBaseH = -1;
    private int mSentMaxW, mSentMaxH;

    // Governor (render scale ceiling = user slider ∩ ISO cap)
    private float mRenderScale = 1f;
    private float mScaleCeilTarget = 1f;
    private long mLastSlewMs;
    private float mUserScaleMax = 1f;
    private float mIsoScaleCap = 1f;
    private int mSlowWindows, mFastWindows;
    private long mPerfAccumNs;
    private int mPerfCount;

    // Pending frames
    private HardwareBuffer mPendingRawHb;
    private int mPendingRawW, mPendingRawH, mPendingRawFmt;
    private volatile int mLastRawW, mLastRawH;
    private boolean mHasRawOnce;
    private int mRawFailCount;
    private boolean mRawFailNotified;
    private HardwareBuffer mPendingHalHb;
    private android.media.Image mPendingHalImg;
    private int mPendingHalW, mPendingHalH, mPendingHalFmt;
    private boolean mHasHalOnce;
    private boolean mHalFailNotified;

    // HAL
    private boolean mHalEnabled;

    // Sharp rect / corners / backdrop
    private boolean mSharpRectSet;
    private int mSharpX, mSharpY, mSharpW, mSharpH;
    private boolean mRoundCorners;
    private float mCornerRadiusPx = 40f;
    private boolean mEdgeBlurEnabled;
    private float mEdgeBlurRadiusPx = 32f;
    private float mScrimR, mScrimG, mScrimB, mScrimA = 0.4f;
    private List<VulkanPreview.PanelBlurSpec> mPanelSpecs;
    private boolean mPanelsDirty = true;
    private boolean mBlurValid;

    // Snapshot
    private volatile float mSnapshotAlpha;
    private boolean mSnapshotWanted;
    private boolean mSnapshotPending;
    private boolean mSnapshotValid;

    // Analysis / linear
    private LinearFrameCallback mLinearCb;
    private AnalysisCallback mPendingAnalysisCb;
    private long mLastLinearMs;
    private boolean mLinearDue;

    // Settle tracking (ISZ switch mask)
    private final IszSettleCounter mSettleCounter = new IszSettleCounter(10);
    private volatile boolean mSettleTracking;
    private Runnable mSettleListener;

    private final Choreographer.FrameCallback mFrameCb = (long frameTimeNanos) -> {
        mFrameCbPending = false;
        doFrame();
    };

    VulkanVfRenderer(VulkanPreview view, Handler mainHandler) {
        mView = view;
        mMainHandler = mainHandler;
        mThread = new HandlerThread("VulkanVf");
        mThread.start();
        mHandler = new Handler(mThread.getLooper());
    }

    void setListener(Listener listener) {
        mListener = listener;
    }

    private void post(Handler h, Runnable r) {
        h.post(r);
    }

    private void requestFrame() {
        if (mPaused || !mSurfaceAlive) return;
        mHandler.post(() -> {
            if (!mFrameCbPending && mSurfaceAlive && !mPaused) {
                mFrameCbPending = true;
                Choreographer.getInstance().postFrameCallback(mFrameCb);
            }
        });
    }

    // ---------- lifecycle (posted from view callbacks) ----------

    void onSurfaceCreated(Surface surface, int w, int h) {
        mHandler.post(() -> {
            mSurface = surface;
            mSurfW = w; mSurfH = h;
            mSurfaceAlive = true;
            ensureNative();
            if (mHandle != 0 && !mHalProbed) {
                mHalProbed = true;
                mHalReady = nativeProbeImport(mHandle, 1280, 720, AHARDWAREBUFFER_FORMAT_Y8Cb8Cr8_420,
                        USAGE_GPU_SAMPLED | 0x3);
            }
            if (mMode != 0) trySetWindow();
            fireReady();
            requestFrame();
        });
    }

    void onSurfaceChanged(int w, int h) {
        mHandler.post(() -> {
            if (w != mSurfW || h != mSurfH) mBlurValid = false;
            mSurfW = w; mSurfH = h;
            if (mSwapchainReady && mHandle != 0 && mSurface != null) {
                mSwapchainReady = nativeSetWindow(mHandle, mSurface, w, h);
            }
            mDirty = true;
            final Listener l = mListener;
            if (l != null) mMainHandler.post(() -> l.onResized(w, h));
            requestFrame();
        });
    }

    void onSurfaceDestroyed() {
        mHandler.post(() -> {
            mSurfaceAlive = false;
            if (mHandle != 0 && mSwapchainReady) {
                nativeReleaseWindow(mHandle);
                mSwapchainReady = false;
            }
            mSurface = null;
            final Listener l = mListener;
            if (l != null) mMainHandler.post(l::onDestroyed);
        });
    }

    void onResume() {
        mHandler.post(() -> {
            mPaused = false;
            requestFrame();
        });
    }

    void onPause() {
        mHandler.post(() -> {
            mPaused = true;
            final Listener l = mListener;
            if (l != null) mMainHandler.post(l::onDestroyed);
        });
    }

    private volatile long mHandle;

    private void ensureNative() {
        if (mNativeTried) return;
        mNativeTried = true;
        try {
            String cache = mView.getContext().getCacheDir().getAbsolutePath();
            mHandle = nativeCreate(cache);
        } catch (Throwable t) {
            Log.w(TAG, "native create failed", t);
            mHandle = 0;
        }
        if (mHandle == 0) Log.w(TAG, "Vulkan VF native unavailable; direct-surface fallback");
    }

    private void fireReady() {
        final Listener l = mListener;
        if (l != null) {
            final int w = mSurfW, h = mSurfH;
            mMainHandler.post(() -> l.onReady(w, h));
        }
    }

    private boolean trySetWindow() {
        if (mHandle == 0 || mSurface == null) return false;
        boolean ok = nativeSetWindow(mHandle, mSurface, mSurfW, mSurfH);
        mSwapchainReady = ok;
        return ok;
    }

    boolean isAvailable() {
        return mSurfaceAlive;
    }

    boolean isVulkanHalReady() {
        return mHalReady;
    }

    boolean isNativeReady() {
        return mHandle != 0;
    }

    boolean isVulkanHalActive() {
        return mHalEnabled && mHalReady && mMode == 2;
    }

    // ---------- setters (any thread; posted to render thread) ----------

    private void postSetter(Runnable r) {
        mHandler.post(() -> {
            r.run();
            mDirty = true;
            requestFrame();
        });
    }

    void setMirror(boolean mirror) {
        postSetter(() -> { mMirror = mirror; mConfigDirty = true; });
    }

    void setOrientation(int or) {
        // HAL present rotation is derived from sensor orientation + display
        // rotation at frame time (see doFrame); stored for parity with the
        // old GL path's setOrientation entry point.
        postSetter(() -> mSensorOrientation = or);
    }
    private int mSensorOrientation;

    void setManualModeConsole(ManualModeConsole console) {
        postSetter(() -> mManualModeConsole = console);
    }

    void setCornerRadiusPx(float px) {
        mHandler.post(() -> { mCornerRadiusPx = px; mBlitDirty = true; });
    }

    void setEdgeDefaults(float radiusPx, float r, float g, float b, float a) {
        mHandler.post(() -> {
            mEdgeBlurRadiusPx = radiusPx; mScrimR = r; mScrimG = g; mScrimB = b; mScrimA = a;
        });
    }

    void setRawHwViewfinder(boolean enabled, int phaseByte, float black, float white,
                            float[] wb, int rotationDeg, int binFactor) {
        postSetter(() -> {
            if (enabled && !mRawEnabled) {
                mRawFailCount = 0;
                mRawFailNotified = false;
            }
            mRawEnabled = enabled;
            mRawPhase = phaseByte;
            mRawBin = Math.max(1, binFactor);
            mBlack3 = new float[]{black, black, black};
            mBlack4 = new float[]{black, black, black, black};
            mWhite = white;
            Log.i("RawVfWhiteLvl", "white=" + white + " black=" + black + " bin=" + binFactor);
            if (wb != null && wb.length >= 3) mNeutral = wb.clone();
            mRotationDeg = ((rotationDeg % 360) + 360) % 360;
            mConfigDirty = true;
        });
    }

    void setRawHwWhitePoint(float[] neutral) {
        postSetter(() -> {
            if (neutral != null && neutral.length >= 3) mNeutral = neutral.clone();
            mConfigDirty = true;
        });
    }

    void setRawHwTone(int model, float saturation, float contrast, float shadows,
                      float baseContrast, float highlightRange,
                      float tonemapX1, float tonemapX2, float tonemapX3,
                      float saturationRed, float toneMix) {
        postSetter(() -> {
            mToneModel = model;
            mToneSaturation = saturation;
            mToneContrast = contrast;
            mToneShadows = shadows;
            mToneBaseContrast = baseContrast;
            mToneHighlightRange = highlightRange;
            mTonemapX1 = tonemapX1; mTonemapX2 = tonemapX2; mTonemapX3 = tonemapX3;
            mToneSaturationRed = saturationRed;
            mToneMapCoeffs = new float[]{-2f + 2f * toneMix, 3f - 3f * toneMix, toneMix, 0f};
            mConfigDirty = true;
        });
    }

    void setRawHwHighlightInpaint(float hlClipThreshold) {
        postSetter(() -> { mHlClip = hlClipThreshold; mConfigDirty = true; });
    }

    void setRawHwFocus(float focusX, float focusY) {
        postSetter(() -> {
            mFocusX = Math.max(0f, Math.min(1f, focusX));
            mFocusY = Math.max(0f, Math.min(1f, focusY));
            mConfigDirty = true;
        });
    }

    void setRawHwZoomFrac(float frac) {
        postSetter(() -> { mZoomFrac = Math.max(0.05f, Math.min(1f, frac)); mConfigDirty = true; });
    }

    void setRawHwHsv(float[] rgb, int w, int h) {
        postSetter(() -> {
            mPendingHsv = rgb;
            mPendingHsvW = w; mPendingHsvH = h;
            mConfigDirty = true;
        });
    }

    void setRawHwPostLut(Bitmap bmp, int tiles) {
        postSetter(() -> {
            mPendingLutBitmap = bmp;
            mPendingLutTiles = tiles;
            mConfigDirty = true;
        });
    }

    void setRawHwExposureCurve(float[] curve1024, float adaptiveWhitePoint, float[] blackAdjRaw) {
        postSetter(() -> {
            if (curve1024 == null || curve1024.length < 1024) return;
            mPendingCurve = curve1024;
            mAdaptiveWhitePoint = Math.max(1e-4f, adaptiveWhitePoint);
            if (blackAdjRaw != null && blackAdjRaw.length >= 3) {
                for (int c = 0; c < 3; c++) {
                    float b = blackAdjRaw[c];
                    mBlackAdj[c] = Float.isFinite(b) ? Math.max(0f, b) : 0f;
                }
            }
            mExposureOn = 1f;
            mConfigDirty = true;
        });
    }

    void setRawHwLinearCallback(LinearFrameCallback callback) {
        mHandler.post(() -> mLinearCb = callback);
    }

    void setRawHwUserScale(float frac) {
        postSetter(() -> {
            float v = Math.max(0.4f, Math.min(1f, frac));
            mUserScaleMax = v;
            mScaleCeilTarget = rawHwScaleCeiling();
        });
    }

    void setRawHwIsoScaleCap(float frac) {
        postSetter(() -> {
            float v = Math.max(0.4f, Math.min(1f, frac));
            mIsoScaleCap = v;
            mScaleCeilTarget = rawHwScaleCeiling();
        });
    }

    private float rawHwScaleCeiling() {
        return Math.min(mUserScaleMax, mIsoScaleCap);
    }

    void setRawQuadHwColor(float[] black3, float[] ccmColumnMajor) {
        postSetter(() -> {
            if (black3 != null && black3.length >= 3) mBlack3 = black3.clone();
            if (ccmColumnMajor != null && ccmColumnMajor.length >= 9) mCcm = ccmColumnMajor.clone();
            mConfigDirty = true;
        });
    }

    void setRawHwBlack4(float[] black4) {
        postSetter(() -> {
            if (black4 != null && black4.length >= 4) {
                mBlack4 = black4.clone();
                mConfigDirty = true;
            }
        });
    }

    void setRawHwBlackFloor(float[] floor3) {
        postSetter(() -> {
            if (floor3 != null && floor3.length >= 3) {
                mBlackFloor = new float[]{
                        Math.max(0f, floor3[0]), Math.max(0f, floor3[1]), Math.max(0f, floor3[2])};
                mConfigDirty = true;
            }
        });
    }

    void setRawHwDenoise(float amt, float sigma) {
        postSetter(() -> {
            mDenoiseAmt = Math.max(0f, Math.min(1f, amt));
            mDenoiseSigma = Math.max(0.005f, Math.min(0.3f, sigma));
            mBlitDirty = true;
        });
    }

    void setRawHwLlfEps(float eps) {
        postSetter(() -> {
            mLlfEps = Math.max(1f / 4096f, Math.min(0.015f, eps));
            mBlitDirty = true;
        });
    }

    void setRawHwLlf(boolean enabled, float[] lut512x24) {
        postSetter(() -> {
            mLlfEnabled = enabled;
            if (enabled && lut512x24 != null && lut512x24.length >= 512 * 24
                    && !Arrays.equals(lut512x24, mUploadedLlfLut)
                    && !Arrays.equals(lut512x24, mPendingLlfLut)) {
                mPendingLlfLut = lut512x24;
            }
            mConfigDirty = true;
        });
    }

    void queueShadingMap(float[] rgbaGains, int cols, int rows) {
        postSetter(() -> {
            mPendingShading = rgbaGains;
            mPendingShadingCols = cols;
            mPendingShadingRows = rows;
            mConfigDirty = true;
        });
    }

    void setQuadColorFix(boolean enabled, float[] columnMajorMatrix) {
        postSetter(() -> {
            mQuadFixEnabled = enabled;
            if (columnMajorMatrix != null && columnMajorMatrix.length >= 9) {
                mQuadFixMatrix = columnMajorMatrix.clone();
            }
            mBlitDirty = true;
        });
    }
    private boolean mQuadFixEnabled;
    private float[] mQuadFixMatrix = {1, 0, 0, 0, 1, 0, 0, 0, 1};

    void setSharpRect(android.graphics.Rect rect) {
        postSetter(() -> {
            boolean changed = (rect == null) == mSharpRectSet;
            if (!changed && rect != null) {
                changed = rect.left != mSharpX || rect.top != mSharpY
                        || rect.width() != mSharpW || rect.height() != mSharpH;
            }
            if (rect == null) {
                mSharpRectSet = false;
            } else {
                mSharpX = rect.left;
                mSharpY = rect.top;
                mSharpW = Math.max(1, rect.width());
                mSharpH = Math.max(1, rect.height());
                mSharpRectSet = true;
            }
            if (changed) mBlurValid = false;
            mDirty = true;
        });
    }

    void setEdgeBlurEnabled(boolean enabled) {
        postSetter(() -> { mEdgeBlurEnabled = enabled; mDirty = true; });
    }

    void setRoundCorners(boolean enabled) {
        postSetter(() -> { mRoundCorners = enabled; mBlitDirty = true; });
    }

    void setPanelBlur(java.util.List<VulkanPreview.PanelBlurSpec> specs) {
        postSetter(() -> {
            mPanelSpecs = specs != null ? new java.util.ArrayList<>(specs) : null;
            mPanelsDirty = true;
        });
    }

    void setHalPresentationEnabled(boolean enabled) {
        mHandler.post(() -> {
            mHalEnabled = enabled;
            mDirty = true;
            requestFrame();
        });
    }

    // Deferred-close ownership for RAW Images: the caller must not close
    // the Image until the GPU has finished sampling it (closing releases
    // the BufferQueue slot and the HAL may overwrite the buffer mid-read,
    // tearing frames). Images retire 3 presented frames after consumption
    // (past their slot fence wait).
    private android.media.Image mPendingRawImg;
    private final java.util.ArrayDeque<Object[]> mRetireRawImages = new java.util.ArrayDeque<>();
    // Guards pending frame handoff (caller threads -> render thread).
    // Assignment under lock on the caller thread; the Choreographer
    // registration still hops via the handler (thread affinity), but the
    // frame data itself no longer waits in the handler queue.
    private final Object mPendingLock = new Object();
    private long mPresentCount;

    private static void closeImageQuietly(android.media.Image img) {
        if (img == null) return;
        try { img.close(); } catch (Throwable ignored) {}
    }

    void queueRawImage(android.media.Image img, int width, int height, int shaderFmt) {
        synchronized (mPendingLock) {
            if (mSettleTracking && !mSettleCounter.onFrame()) {
                closeImageQuietly(img);
                return;
            }
            if (mSettleTracking) finishSettleLocked();
            HardwareBuffer hb = null;
            try { hb = img.getHardwareBuffer(); } catch (Throwable ignored) {}
            if (hb == null) { closeImageQuietly(img); return; }
            if (mPendingRawImg != null) closeImageQuietly(mPendingRawImg);
            if (mPendingRawHb != null) closeQuietly(mPendingRawHb);
            mPendingRawImg = img;
            mPendingRawHb = hb;
            mPendingRawW = width; mPendingRawH = height; mPendingRawFmt = shaderFmt;
            mLastRawW = width; mLastRawH = height;
            mDirty = true;
        }
        requestFrame();
    }

    private void retireRawImages() {
        while (!mRetireRawImages.isEmpty()) {
            Object[] e = mRetireRawImages.peekFirst();
            if ((Long) e[1] + 3 <= mPresentCount) {
                mRetireRawImages.pollFirst();
                closeImageQuietly((android.media.Image) e[0]);
            } else {
                break;
            }
        }
    }

    void flushImportCache() {
        mHandler.post(() -> { if (mHandle != 0) nativeFlushImportCache(mHandle); });
    }

    void queueRawHardwareBuffer(HardwareBuffer hb, int width, int height, int shaderFmt) {
        synchronized (mPendingLock) {
            if (mSettleTracking && !mSettleCounter.onFrame()) {
                closeQuietly(hb);
                return;
            }
            if (mSettleTracking) finishSettleLocked();
            if (mPendingRawHb != null) closeQuietly(mPendingRawHb);
            mPendingRawHb = hb;
            mPendingRawW = width; mPendingRawH = height; mPendingRawFmt = shaderFmt;
            mLastRawW = width; mLastRawH = height;
            mDirty = true;
        }
        requestFrame();
    }

    boolean presentHalImage(android.media.Image img) {
        if (!mHalReady || img == null) return false;
        HardwareBuffer hb = img.getHardwareBuffer();
        if (hb == null) return false;
        final int w = img.getWidth(), h = img.getHeight(), fmt = img.getFormat();
        mHandler.post(() -> {
            if (mSettleTracking && !mSettleCounter.onFrame()) {
                return;
            }
            if (mSettleTracking) finishSettleLocked();
            if (mPendingHalHb != null) closeQuietly(mPendingHalHb);
            mPendingHalHb = hb;
            mPendingHalW = w; mPendingHalH = h; mPendingHalFmt = fmt;
            mDirty = true;
            requestFrame();
        });
        return true;
    }

    void queueHalImage(android.media.Image img, int w, int h, int fmt) {
        synchronized (mPendingLock) {
            if (mSettleTracking && !mSettleCounter.onFrame()) {
                closeImageQuietly(img);
                return;
            }
            if (mSettleTracking) finishSettleLocked();
            HardwareBuffer hb = null;
            try { hb = img.getHardwareBuffer(); } catch (Throwable ignored) {}
            if (hb == null) { closeImageQuietly(img); return; }
            if (mPendingHalImg != null) closeImageQuietly(mPendingHalImg);
            if (mPendingHalHb != null) closeQuietly(mPendingHalHb);
            mPendingHalImg = img;
            mPendingHalHb = hb;
            mPendingHalW = w; mPendingHalH = h; mPendingHalFmt = fmt;
            mDirty = true;
        }
        requestFrame();
    }

    void queueHalFrame(HardwareBuffer hb, int w, int h, int fmt) {
        synchronized (mPendingLock) {
            if (mSettleTracking && !mSettleCounter.onFrame()) {
                closeQuietly(hb);
                return;
            }
            if (mSettleTracking) finishSettleLocked();
            if (mPendingHalHb != null) closeQuietly(mPendingHalHb);
            mPendingHalHb = hb;
            mPendingHalW = w; mPendingHalH = h; mPendingHalFmt = fmt;
            mDirty = true;
        }
        requestFrame();
    }

    private void finishSettleLocked() {
        mSettleTracking = false;
        Runnable l = mSettleListener;
        mSettleListener = null;
        if (l != null) mView.post(l);
    }

    void beginSettleTracking() {
        mHandler.post(() -> {
            mSettleCounter.reset();
            mSettleTracking = true;
        });
    }

    void beginSettleTracking(Runnable onSettled, int frames) {
        mHandler.post(() -> {
            synchronized (mPendingLock) { mSettleCounter.reset(frames); }
            mSettleListener = onSettled;
            mSettleTracking = true;
        });
    }

    void requestSnapshot() {
        mHandler.post(() -> {
            mSnapshotWanted = true;
            requestFrame();
        });
    }

    void setSnapshotAlpha(float alpha) {
        mHandler.post(() -> {
            float clamped = Math.max(0f, Math.min(1f, alpha));
            if (Math.abs(clamped - mSnapshotAlpha) < 0.003f) return;
            mSnapshotAlpha = clamped;
            if (clamped <= 0.003f) mSnapshotValid = false;
            mBlitDirty = true;
            requestFrame();
        });
    }

    void requestAnalysis(AnalysisCallback callback) {
        if (callback == null) return;
        mHandler.post(() -> {
            mPendingAnalysisCb = callback;
            requestFrame();
        });
    }

    private static void closeQuietly(HardwareBuffer hb) {
        try { hb.close(); } catch (Exception ignored) {}
    }

    private int getPeakEnabled() {
        int focusPeakSetting = PhotonCamera.getSettings().focusPeak;
        if (focusPeakSetting == 1) {
            return 1;
        } else if (focusPeakSetting == 2) {
            if (mManualModeConsole != null) {
                return (mManualModeConsole.isManualFocusModeActive() || mManualModeConsole.isFocusParameterSelected()) ? 1 : 0;
            }
            return 0;
        }
        return 0;
    }

    // ---------- frame loop (render thread) ----------

    private void uploadPendingTextures() {
        if (mPendingShading != null) {
            mShadingValid = nativeUploadShading(mHandle, mPendingShading, mPendingShadingCols, mPendingShadingRows);
            mPendingShading = null;
        }
        if (mPendingHsv != null) {
            mHsvValid = nativeUploadHsv(mHandle, mPendingHsv, mPendingHsvW, mPendingHsvH);
            mPendingHsv = null;
        }
        if (mPendingLutBitmap != null) {
            Bitmap lut = mPendingLutBitmap;
            mPendingLutBitmap = null;
            try {
                int[] pixels = new int[lut.getWidth() * lut.getHeight()];
                lut.getPixels(pixels, 0, lut.getWidth(), 0, 0, lut.getWidth(), lut.getHeight());
                byte[] rgba = new byte[pixels.length * 4];
                for (int i = 0, o = 0; i < pixels.length; i++, o += 4) {
                    rgba[o] = (byte) (pixels[i] >> 16);
                    rgba[o + 1] = (byte) (pixels[i] >> 8);
                    rgba[o + 2] = (byte) pixels[i];
                    rgba[o + 3] = (byte) (pixels[i] >>> 24);
                }
                mLutValid = nativeUploadPostLut(mHandle, rgba, lut.getWidth(), lut.getHeight());
                mLutTiles = mPendingLutTiles;
            } catch (Throwable t) {
                Log.w("RawVf", "post LUT upload failed", t);
                mLutValid = false;
            } finally {
                if (!lut.isRecycled()) lut.recycle();
            }
        }
        if (mPendingCurve != null) {
            float[] curve = mPendingCurve;
            mPendingCurve = null;
            boolean curveUnchanged = false;
            if (mUploadedCurve != null && mUploadedCurve.length == curve.length) {
                double maxDiff = 0;
                for (int i = 0; i < curve.length; i++) {
                    double d = Math.abs(curve[i] - mUploadedCurve[i]);
                    if (d > maxDiff) maxDiff = d;
                }
                // Sub-LSB curve changes are invisible; skipping the upload
                // avoids a synchronous fence wait on the render thread.
                curveUnchanged = maxDiff < 0.004;
            }
            if (curveUnchanged) {
                mCurveValid = true;
            } else {
                mUploadedCurve = curve;
                byte[] rgba = new byte[1024 * 4];
                for (int i = 0; i < 1024; i++) {
                    byte v = (byte) Math.round(Math.max(0f, Math.min(1f, curve[i])) * 255f);
                    rgba[i * 4] = v; rgba[i * 4 + 1] = v; rgba[i * 4 + 2] = v; rgba[i * 4 + 3] = (byte) 255;
                }
                mCurveValid = nativeUploadCurve(mHandle, rgba);
            }
        }
        if (mPendingLlfLut != null) {
            float[] lut = mPendingLlfLut;
            mPendingLlfLut = null;
            mLlfLutValid = nativeUploadLlfLut(mHandle, lut);
            if (mLlfLutValid) mUploadedLlfLut = lut;
        }
    }

    private void adaptRenderScale(double avgMs) {
        float ceil = rawHwScaleCeiling();
        float prevScale = mRenderScale;
        boolean prevHalf = mHalfStart;
        if (avgMs > 22.0) {
            mFastWindows = 0;
            float floor = Math.min(0.5f, ceil);
            if (++mSlowWindows >= 3 && mRenderScale > floor) {
                mRenderScale = Math.max(floor, mRenderScale * 0.85f);
                mSlowWindows = 0;
                if (mRenderScale <= 0.75f) mHalfStart = true;
            }
        } else if (avgMs < 11.0) {
            mSlowWindows = 0;
            if (++mFastWindows >= 16 && mRenderScale < ceil) {
                mRenderScale = Math.min(ceil, mRenderScale * 1.15f);
                mFastWindows = 0;
                if (mRenderScale >= ceil) mHalfStart = false;
            }
        } else {
            mSlowWindows = 0;
            mFastWindows = 0;
        }
        if (mRenderScale != prevScale || mHalfStart != prevHalf) {
            Log.i(TAG, "renderScale " + prevScale + " -> " + mRenderScale + " half=" + mHalfStart
                    + " avgMs=" + avgMs + " ceil=" + ceil);
        }
    }

    private final float[] mFusedFloats = new float[72];
    private final int[] mFusedInts = new int[4];
    private final float[] mBlitPush = new float[28];
    private final float[] mFrameFloats = new float[10];

    private void doFrame() {
        if (mPaused || !mSurfaceAlive) return;
        ensureNative();
        // Mode transitions (swapchain lifecycle follows mode).
        int wantMode = mRawEnabled ? 1 : (mHalEnabled ? 2 : 0);
        if (wantMode != mMode) {
            if (wantMode == 0) {
                if (mSwapchainReady && mHandle != 0) {
                    nativeReleaseWindow(mHandle);
                    mSwapchainReady = false;
                }
            } else if (!mSwapchainReady && mSurface != null) {
                if (mHandle != 0) mSwapchainReady = nativeSetWindow(mHandle, mSurface, mSurfW, mSurfH);
                if (!mSwapchainReady) {
                    notifyFailure(wantMode);
                    mMode = 0;
                    return;
                }
            }
            if (mHandle != 0) nativeSetMode(mHandle, wantMode);
            mMode = wantMode;
            mDirty = true;
        }
        if (mMode == 0) return;
        if (!mSwapchainReady) {
            if (mHandle == 0 || mSurface == null) return;
            mSwapchainReady = nativeSetWindow(mHandle, mSurface, mSurfW, mSurfH);
            if (!mSwapchainReady) { notifyFailure(mMode); return; }
        }

        uploadPendingTextures();

        boolean consumedNew = false;
        HardwareBuffer rawHbSnap = null;
        android.media.Image rawImgSnap = null;
        int rawWSnap = 0, rawHSnap = 0, rawFmtSnap = 0;
        synchronized (mPendingLock) {
            rawHbSnap = mPendingRawHb; rawImgSnap = mPendingRawImg;
            rawWSnap = mPendingRawW; rawHSnap = mPendingRawH; rawFmtSnap = mPendingRawFmt;
            mPendingRawHb = null; mPendingRawImg = null;
        }
        if (mMode == 1 && rawHbSnap != null) {
            HardwareBuffer hb = rawHbSnap;
            boolean ok = nativeQueueRawFrame(mHandle, hb, rawWSnap, rawHSnap, rawFmtSnap);
            closeQuietly(hb);
            if (rawImgSnap != null) {
                mRetireRawImages.addLast(new Object[]{rawImgSnap, mPresentCount});
            }
            if (ok) {
                consumedNew = true;
                mRawFailCount = 0;
                mHasRawOnce = true;
            } else if (++mRawFailCount >= 3 && !mRawFailNotified) {
                mRawFailNotified = true;
                notifyFailure(1);
            }
        }
        HardwareBuffer halHbSnap = null;
        android.media.Image halImgSnap = null;
        int halWSnap = 0, halHSnap = 0, halFmtSnap = 0;
        synchronized (mPendingLock) {
            halHbSnap = mPendingHalHb; halImgSnap = mPendingHalImg;
            halWSnap = mPendingHalW; halHSnap = mPendingHalH; halFmtSnap = mPendingHalFmt;
            mPendingHalHb = null; mPendingHalImg = null;
        }
        if (mMode == 2 && halHbSnap != null) {
            HardwareBuffer hb = halHbSnap;
            boolean ok = nativeQueueHalFrame(mHandle, hb, halWSnap, halHSnap, halFmtSnap);
            closeQuietly(hb);
            if (halImgSnap != null) {
                mRetireRawImages.addLast(new Object[]{halImgSnap, mPresentCount});
            }
            if (ok) {
                consumedNew = true;
                mHasHalOnce = true;
            } else {
                notifyFailure(2);
            }
        }

        final boolean configDirty = mConfigDirty;
        final boolean linearDue = mMode == 1 && mLinearCb != null && mToneModel != 0 && mHasRawOnce
                && (System.currentTimeMillis() - mLastLinearMs > 200);
        final boolean snapshotWantedNow = mSnapshotWanted;
        final boolean analysisWanted = mPendingAnalysisCb != null;
        if (!consumedNew && !configDirty && !linearDue && !snapshotWantedNow && !analysisWanted
                && !mBlitDirty && !mPanelsDirty) {
            scheduleWakeup();
            return;
        }

        final int viewW = Math.max(1, mSurfW), viewH = Math.max(1, mSurfH);
        final int sharpLeft = mSharpRectSet ? mSharpX : 0;
        final int sharpTop = mSharpRectSet ? mSharpY : 0;
        final int sharpW = mSharpRectSet ? Math.max(1, mSharpW) : viewW;
        final int sharpH = mSharpRectSet ? Math.max(1, mSharpH) : viewH;
        final int sharpBottomGL = viewH - (sharpTop + sharpH);
        // Slew toward the ceiling instead of instant-clamping: ISO-cap
        // band crossings mid-pan then ease over ~1s instead of stepping.
        {
            long nowMsSlew = System.currentTimeMillis();
            if (mRenderScale > mScaleCeilTarget) {
                float maxDrop = 0.4f * Math.max(0, nowMsSlew - mLastSlewMs) / 1000f;
                mRenderScale = Math.max(mScaleCeilTarget, mRenderScale - Math.max(maxDrop, 0.002f));
            }
            mLastSlewMs = nowMsSlew;
        }
        final float scale = Math.max(0.25f, Math.min(1f, mRenderScale));
        final int fusedW = Math.max(2, Math.round(sharpW * scale));
        final int fusedH = Math.max(2, Math.round(sharpH * scale));

        // Crop geometry (mirror of the GL path).
        float cropCenterX = 0, cropCenterY = 0, cropSizeX = 0, cropSizeY = 0;
        if (mMode == 1 && mLastRawW > 0) {
            int bin = Math.max(1, mRawBin);
            int macroFullW = Math.max(2, mLastRawW / bin);
            int macroFullH = Math.max(2, mLastRawH / bin);
            float srcAspect = macroFullW / (float) Math.max(1, macroFullH);
            float dstAspectDisplay = sharpH > 0 ? sharpW / (float) sharpH : srcAspect;
            boolean rotOdd = (((mRotationDeg / 90) & 1) == 1);
            float dstAspectSensor = rotOdd ? 1f / Math.max(dstAspectDisplay, 1e-3f) : dstAspectDisplay;
            float cfX = srcAspect > dstAspectSensor ? dstAspectSensor / srcAspect : 1f;
            float cfY = srcAspect > dstAspectSensor ? 1f : srcAspect / Math.max(dstAspectSensor, 1e-3f);
            float zoom = Math.max(0.05f, Math.min(1f, mZoomFrac));
            float cfX2 = cfX * zoom, cfY2 = cfY * zoom;
            float cropWpx = mLastRawW * cfX2;
            float cropHpx = mLastRawH * cfY2;
            cropCenterX = Math.max(cropWpx * 0.5f, Math.min(mLastRawW - cropWpx * 0.5f, mFocusX * mLastRawW));
            cropCenterY = Math.max(cropHpx * 0.5f, Math.min(mLastRawH - cropHpx * 0.5f, mFocusY * mLastRawH));
            cropSizeX = cropWpx;
            cropSizeY = cropHpx;
        }

        if (consumedNew || configDirty) mContentVersion++;

        // LLF pyramid sizing / staleness.
        final int baseW = mHalfStart ? Math.max(2, (fusedW + 1) / 2) : fusedW;
        final int baseH = mHalfStart ? Math.max(2, (fusedH + 1) / 2) : fusedH;
        if (baseW != mSentBaseW || baseH != mSentBaseH || sharpW != mSentMaxW || sharpH != mSentMaxH) {
            int[] ws = new int[8], hs = new int[8];
            int n = 0;
            int cw = Math.max(1, baseW), ch = Math.max(1, baseH);
            while (true) {
                ws[n] = cw; hs[n] = ch; n++;
                if (n >= 8 || Math.max(cw, ch) <= 24) break;
                int nw = Math.max(1, (cw + 1) / 2), nh = Math.max(1, (ch + 1) / 2);
                if (nw == cw && nh == ch) break;
                cw = nw; ch = nh;
            }
            nativeSetLlfLevels(mHandle, Arrays.copyOf(ws, n), Arrays.copyOf(hs, n), n, sharpW, sharpH);
            mSentBaseW = baseW; mSentBaseH = baseH;
            mSentMaxW = sharpW; mSentMaxH = sharpH;
            mLlfLevelCount = n;
        }
        final boolean pyramidStale = !mPyramidValid || mBuiltContentVersion != mContentVersion
                || mBuiltHalfStart != mHalfStart || mBuiltBaseW != baseW || mBuiltBaseH != baseH;
        final boolean llfUsable = mLlfEnabled && mLlfLutValid && mLlfLevelCount > 0;
        // Force rebuild on every present: generation/stale gating missed
        // fused-updating presents and reintroduced stale-gain flicker
        // (measured twice). Native additionally rebuilds iff fused was
        // dispatched (didSource) as a backstop.
        final boolean needPyramid = llfUsable && mMode == 1 && mHasRawOnce;

        boolean anyPanel = false;
        float panelBlurRadius = mEdgeBlurRadiusPx;
        if (mPanelSpecs != null) {
            for (VulkanPreview.PanelBlurSpec s : mPanelSpecs) {
                if (s != null && s.enabled) { anyPanel = true; panelBlurRadius = s.blurRadius; break; }
            }
        }
        final boolean needBlur = (mEdgeBlurEnabled || anyPanel) && (consumedNew || configDirty || !mBlurValid) && mMode != 0;
        final boolean blurReady = needBlur || mBlurValid;
        final boolean needBackdrop = mEdgeBlurEnabled && blurReady;
        final boolean needPanels = anyPanel && blurReady;

        if (snapshotWantedNow) {
            nativeRequestSnapshot(mHandle);
            mSnapshotWanted = false;
        }
        if (analysisWanted) nativeRequestAnalysis(mHandle);

        // Fused params (RAW path; packed every frame — 76 floats).
        if (mMode == 1) {
            float[] f = mFusedFloats;
            Arrays.fill(f, 0f);
            f[0] = mLastRawW; f[1] = mLastRawH;
            f[4] = mPendingRawFmt == 2 ? mLastRawW : mLastRawW * 1.25f; f[5] = mLastRawH;
            f[8] = mBlack4[0]; f[9] = mBlack4[1]; f[10] = mBlack4[2]; f[11] = mBlack4[3];
            // CCM columns (column-major input).
            f[12] = mCcm[0]; f[13] = mCcm[1]; f[14] = mCcm[2];
            f[16] = mCcm[3]; f[17] = mCcm[4]; f[18] = mCcm[5];
            f[20] = mCcm[6]; f[21] = mCcm[7]; f[22] = mCcm[8];
            f[24] = mPendingShadingCols; f[25] = mPendingShadingRows;
            f[26] = mShadingValid ? 1f : 0f;
            f[28] = cropCenterX; f[29] = cropCenterY;
            f[32] = cropSizeX; f[33] = cropSizeY;
            f[36] = fusedW; f[37] = fusedH;
            f[40] = mNeutral[0]; f[41] = mNeutral[1]; f[42] = mNeutral[2];
            f[43] = getPeakEnabled();
            f[44] = mBlackAdj[0]; f[45] = mBlackAdj[1]; f[46] = mBlackAdj[2];
            f[47] = mHlClip;
            f[48] = mBlackFloor[0]; f[49] = mBlackFloor[1]; f[50] = mBlackFloor[2];
            f[51] = mWhite;
            f[52] = mTonemapX1; f[53] = mTonemapX2; f[54] = mTonemapX3;
            f[55] = mExposureOn;
            f[56] = mToneMapCoeffs[0]; f[57] = mToneMapCoeffs[1];
            f[58] = mToneMapCoeffs[2]; f[59] = mToneMapCoeffs[3];
            f[60] = mToneSaturation; f[61] = mToneContrast; f[62] = mToneShadows; f[63] = mToneBaseContrast;
            f[64] = mToneHighlightRange; f[65] = mToneSaturationRed;
            f[66] = mAdaptiveWhitePoint; f[67] = mHsvValid ? 1f : 0f;
            f[68] = mLutValid ? 1f : 0f;
            f[69] = (float) (mLutTiles * mLutTiles);
            f[70] = Math.max(1, mLutTiles);
            f[71] = mMirror ? 1f : 0f;
            mFusedInts[0] = mRawPhase;
            mFusedInts[1] = Math.max(1, mRawBin);
            mFusedInts[2] = (mRotationDeg / 90) & 3;
            mFusedInts[3] = mToneModel;
            nativeSetFusedParams(mHandle, f, mFusedInts);
        }

        // Blit push.
        {
            float[] p = mBlitPush;
            Arrays.fill(p, 0f);
            p[0] = mRoundCorners ? mCornerRadiusPx : 0f;
            p[2] = sharpLeft; p[3] = sharpBottomGL;
            p[4] = sharpW; p[5] = sharpH;
            boolean llfOn = llfUsable && (needPyramid || mPyramidValid);
            p[6] = llfOn ? 1f : 0f;
            p[7] = mSnapshotAlpha;
            p[8] = mDenoiseAmt; p[9] = mDenoiseSigma; p[10] = mLlfEps;
            if (mQuadFixEnabled && mQuadFixMatrix != null && mQuadFixMatrix.length >= 9) {
                p[12] = mQuadFixMatrix[0]; p[13] = mQuadFixMatrix[1]; p[14] = mQuadFixMatrix[2];
                p[16] = mQuadFixMatrix[3]; p[17] = mQuadFixMatrix[4]; p[18] = mQuadFixMatrix[5];
                p[20] = mQuadFixMatrix[6]; p[21] = mQuadFixMatrix[7]; p[22] = mQuadFixMatrix[8];
                p[24] = 1f;
            }
            p[25] = getPeakEnabled();
            nativeSetBlitPush(mHandle, p);
        }
        if (mPanelsDirty) {
            packPanels(viewW, viewH, sharpLeft, sharpBottomGL, sharpW, sharpH);
            mPanelsDirty = false;
        }

        final int blurW = Math.max(1, Math.round(viewW * 0.125f));
        final int blurH = Math.max(1, Math.round(viewH * 0.125f));
        float[] ff = mFrameFloats;
        ff[0] = panelBlurRadius * (blurW / (float) Math.max(1, viewW));
        ff[1] = panelBlurRadius * (blurH / (float) Math.max(1, viewH));
        ff[2] = mScrimR; ff[3] = mScrimG; ff[4] = mScrimB; ff[5] = mScrimA;
        ff[6] = halRotQuarter(); ff[7] = mMirror ? 1f : 0f;
        ff[8] = blurW; ff[9] = blurH;

        int flags = 0;
        if (linearDue) { flags |= 1; mLastLinearMs = System.currentTimeMillis(); }
        if (needPyramid) flags |= 2;
        if (needBlur) flags |= 4;
        if (needBackdrop) flags |= 8;
        if (needPanels) flags |= 16;
        if (mHalfStart) flags |= 32;
        if (consumedNew || configDirty) flags |= 64;

        // During lens-switch settle, don't present recomputed frames from
        // the previous lens (wrong-crop flash): hold the last good frame.
        if (mMode == 1 && mSettleTracking && !consumedNew) {
            scheduleWakeup();
            return;
        }

        long submitNs = nativeRenderFrame(mHandle, flags, fusedW, fusedH, sharpW, sharpH,
                sharpLeft, sharpBottomGL, viewW, viewH, ff);
        mConfigDirty = false;
        mBlitDirty = false;
        mDirty = false;
        if (submitNs > 0) {
            mPresentCount++;
            retireRawImages();
            long nativeGen = submitNs >>> 32;
            boolean genChanged = nativeGen != mLastNativeGen;
            mLastNativeGen = nativeGen;
            submitNs = submitNs & 0xffffffffL;
            if (needPyramid) {
                mPyramidValid = true;
                mBuiltContentVersion = mContentVersion;
                mBuiltHalfStart = mHalfStart;
                mBuiltBaseW = baseW; mBuiltBaseH = baseH;
            }
            if (needPyramid || genChanged) mBuiltFusedGen = nativeGen;
            if (needBlur) mBlurValid = true;
            if (snapshotWantedNow) mSnapshotValid = true;
            mPerfAccumNs += submitNs;
            if (++mPerfCount >= 30) {
                adaptRenderScale((mPerfAccumNs / 1e6) / mPerfCount);
                mPerfAccumNs = 0;
                mPerfCount = 0;
            }
        }

        short[] lin = nativeHarvestLinear(mHandle);
        if (lin != null && mLinearCb != null) {
            try { mLinearCb.onLinearFrame(lin, null, LINEAR_W, LINEAR_H); } catch (Throwable ignored) {}
        }
        byte[] ana = nativeHarvestAnalysis(mHandle);
        if (ana != null && mPendingAnalysisCb != null) {
            AnalysisCallback cb = mPendingAnalysisCb;
            mPendingAnalysisCb = null;
            try { cb.onAnalysisFrame(ana, 480, Math.max(1, (480 * viewH + viewW / 2) / Math.max(1, viewW))); } catch (Throwable ignored) {}
        }
        scheduleWakeup();
    }

    private int mLlfLevelCount = -1;
    private boolean mBlurValidDummy;

    private float halRotQuarterCache = 1f;

    private float halRotQuarter() {
        // Sensor orientation (setOrientation) minus display rotation, in
        // quarter turns. Display rotation from the view's context window.
        int disp = 0;
        try {
            android.view.Display d = mView.getDisplay();
            if (d != null) disp = d.getRotation() * 90;
        } catch (Throwable ignored) {}
        int q = (((mSensorOrientation - disp) / 90) % 4 + 4) % 4;
        return q;
    }

    private void packPanels(int viewW, int viewH, int sharpLeft, int sharpBottomGL, int sharpW, int sharpH) {
        if (mPanelSpecs == null || mPanelSpecs.isEmpty()) {
            nativeSetPanels(mHandle, new float[0], 0, new float[4], new float[]{viewW, viewH, 0, 0});
            mPanelsCountSent = 0;
            return;
        }
        int n = Math.min(8, mPanelSpecs.size());
        float[] packed = new float[n * 12];
        for (int i = 0; i < n; i++) {
            VulkanPreview.PanelBlurSpec s = mPanelSpecs.get(i);
            float[] o = packed;
            int b = i * 12;
            o[b] = s.centerX;
            o[b + 1] = viewH - s.centerY;
            o[b + 2] = s.halfW;
            o[b + 3] = s.halfH;
            o[b + 4] = (float) Math.toRadians(-s.angle);
            o[b + 5] = s.cornerRadius;
            o[b + 6] = s.alpha;
            o[b + 7] = s.pillTop;
            o[b + 8] = s.domeHeight;
            o[b + 9] = s.shoulderRadius;
            o[b + 10] = s.enabled ? 1f : 0f;
        }
        float vw = Math.max(1f, viewW), vh = Math.max(1f, viewH);
        float[] smm = {sharpLeft / vw, sharpBottomGL / vh, (sharpLeft + sharpW) / vw, (sharpBottomGL + sharpH) / vh};
        nativeSetPanels(mHandle, packed, n, smm, new float[]{viewW, viewH, 0, 0});
        mPanelsCountSent = n;
    }
    private int mPanelsCountSent;

    private void scheduleWakeup() {
        if (mPaused || !mSurfaceAlive) return;
        boolean hasPending;
        synchronized (mPendingLock) { hasPending = mPendingRawHb != null || mPendingHalHb != null; }
        if (hasPending || mDirty || mBlitDirty || mConfigDirty
                || mPendingAnalysisCb != null || mSnapshotWanted) {
            requestFrame();
            return;
        }
        if (mLinearCb != null && mRawEnabled && mHasRawOnce) {
            long dueIn = 200 - (System.currentTimeMillis() - mLastLinearMs);
            if (dueIn <= 0) {
                requestFrame();
            } else {
                mHandler.postDelayed(this::requestFrame, dueIn);
            }
        }
    }

    private void notifyFailure(int mode) {
        final Listener l = mListener;
        if (l == null) return;
        mMainHandler.post(() -> {
            if (mode == 1) l.onRawFailed();
            else if (mode == 2) l.onHalFailed();
        });
    }

    // ---------- natives ----------

    private native long nativeCreate(String cacheDir);
    private native void nativeDestroy(long handle);
    private native boolean nativeSetWindow(long handle, Surface surface, int w, int h);
    private native void nativeReleaseWindow(long handle);
    private native boolean nativeProbeImport(long handle, int w, int h, int ahbFormat, int usage);
    private native void nativeFlushImportCache(long handle);
    private native void nativeSetMode(long handle, int mode);
    private native boolean nativeQueueRawFrame(long handle, HardwareBuffer hb, int w, int h, int fmt);
    private native boolean nativeQueueHalFrame(long handle, HardwareBuffer hb, int w, int h, int fmt);
    private native void nativeSetFusedParams(long handle, float[] floats, int[] ints);
    private native void nativeSetBlitPush(long handle, float[] floats);
    private native void nativeSetPanels(long handle, float[] packed, int count, float[] sampleMinMax, float[] viewSize);
    private native boolean nativeUploadShading(long handle, float[] rgba, int cols, int rows);
    private native boolean nativeUploadHsv(long handle, float[] rgb, int w, int h);
    private native boolean nativeUploadPostLut(long handle, byte[] rgba, int w, int h);
    private native boolean nativeUploadCurve(long handle, byte[] rgba1024);
    private native boolean nativeUploadLlfLut(long handle, float[] lut512x24);
    private native void nativeSetLlfLevels(long handle, int[] widths, int[] heights, int count, int maxBaseW, int maxBaseH);
    private native void nativeRequestSnapshot(long handle);
    private native void nativeRequestAnalysis(long handle);
    private native long nativeRenderFrame(long handle, int flags, int fusedW, int fusedH,
                                          int sharpW, int sharpH, int sharpLeft, int sharpBottomGL,
                                          int viewW, int viewH, float[] frameFloats);
    private native short[] nativeHarvestLinear(long handle);
    private native byte[] nativeHarvestAnalysis(long handle);
}
