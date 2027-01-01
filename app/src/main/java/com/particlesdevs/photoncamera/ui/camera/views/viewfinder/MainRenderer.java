package com.particlesdevs.photoncamera.ui.camera.views.viewfinder;

import android.animation.ValueAnimator;
import android.graphics.Color;
import android.graphics.Rect;
import android.graphics.RectF;
import android.graphics.SurfaceTexture;
import android.opengl.GLES11Ext;
import android.opengl.GLES20;
import android.opengl.GLES30;
import android.opengl.GLSurfaceView;
import com.particlesdevs.photoncamera.util.Log;

import androidx.annotation.NonNull;
import androidx.core.content.ContextCompat;

import com.particlesdevs.photoncamera.R;
import com.particlesdevs.photoncamera.app.PhotonCamera;
import com.particlesdevs.photoncamera.capture.CaptureController;
import com.particlesdevs.photoncamera.circularbarlib.api.ManualModeConsole;
import com.particlesdevs.photoncamera.circularbarlib.util.Motion;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.util.List;
import java.util.Arrays;

import javax.microedition.khronos.egl.EGLConfig;
import javax.microedition.khronos.opengles.GL10;

public class MainRenderer implements GLSurfaceView.Renderer, SurfaceTexture.OnFrameAvailableListener {

    private int[] hTex;
    private final FloatBuffer pVertex;
    private final FloatBuffer pTexCoord;
    private final float[] mTexRotateMatrix = new float[] { 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1 };

    private SurfaceTexture mSTexture;

    private boolean mGLInit = false;
    private boolean mUpdateST = false;
    private volatile boolean mMirrorPreview;

    /**
     * Transform queued by {@link #setOrientation(int)}/{@link #setMirror(boolean)}
     * and applied on the GL thread only once the frame it belongs to has been
     * latched. Applying it earlier would re-draw the previous camera's frozen
     * frame with the new camera's rotation/mirror (the 180 degree flash on a
     * facing flip) and would write {@link #mTexRotateMatrix} while the GL
     * thread is reading it.
     */
    private volatile int mPendingOrientation;
    private volatile boolean mOrientationPending;
    private volatile boolean mPendingMirror;
    private volatile boolean mMirrorPending;

    /**
     * Live frosted-glass region (quick settings bar, lens/zoom pills, manual
     * bar, knob wheel). Set from the UI thread; read on the GL thread every
     * frame. {@code null} or an empty list means "no panel blur".
     */
    public static final class PanelBlurSpec {
        public final boolean enabled;
        /** Panel centre in view pixels (Android convention: origin top-left). */
        public final float centerX;
        public final float centerY;
        /** Half extents in view pixels, including the panel's scale. */
        public final float halfW;
        public final float halfH;
        /** On-screen panel rotation in degrees (Android convention, clockwise). */
        public final float angle;
        /** Panel corner radius in px (for the rounded mask). */
        public final float cornerRadius;
        /** Blur kernel radius in px. */
        public final float blurRadius;
        /** Panel alpha, so the backdrop fades with the panel. */
        public final float alpha;
        /**
         * Manual-palette blob mode: when {@code pillTop} is non-zero the region
         * is the palette bubble (its rect starts {@code pillTop} below the
         * panel's top — the reserved, usually empty dome zone above it is never
         * blurred), optionally with the wheel dome of {@code domeHeight} grown
         * out of its top, blended in through shoulder arcs of
         * {@code shoulderRadius} (mirrors ManualPaletteBackground). Zero
         * pillTop draws the plain rounded rect over the whole panel rect.
         */
        public final float pillTop;
        public final float domeHeight;
        public final float shoulderRadius;
        /** Edge-light strength multiplier (1 = default look). */
        public final float rim;
        /** Exterior drop-shadow strength multiplier (1 = default look). */
        public final float shadow;
        /** Gradient scrim strength multiplier (1 = default look). */
        public final float scrim;

        public PanelBlurSpec(boolean enabled, float centerX, float centerY,
                             float halfW, float halfH, float angle,
                             float cornerRadius, float blurRadius, float alpha) {
            this(enabled, centerX, centerY, halfW, halfH, angle, cornerRadius,
                    blurRadius, alpha, 0f, 0f, 0f, 1f, 1f, 1f);
        }

        public PanelBlurSpec(boolean enabled, float centerX, float centerY,
                             float halfW, float halfH, float angle,
                             float cornerRadius, float blurRadius, float alpha,
                             float pillTop, float domeHeight, float shoulderRadius) {
            this(enabled, centerX, centerY, halfW, halfH, angle, cornerRadius,
                    blurRadius, alpha, pillTop, domeHeight, shoulderRadius, 1f, 1f, 1f);
        }

        public PanelBlurSpec(boolean enabled, float centerX, float centerY,
                             float halfW, float halfH, float angle,
                             float cornerRadius, float blurRadius, float alpha,
                             float pillTop, float domeHeight, float shoulderRadius,
                             float rim, float shadow, float scrim) {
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
            this.rim = rim;
            this.shadow = shadow;
            this.scrim = scrim;
        }
    }

    private volatile List<PanelBlurSpec> mPanelBlurSpecs;

    public void setPanelBlurSpecs(List<PanelBlurSpec> specs) {
        mPanelBlurSpecs = specs;
        mView.requestRender();
    }

    /** Draws the blurred backdrop around the sharp rect when true. */
    private volatile boolean mEdgeBlurEnabled;
    /** Sharp (viewfinder) rect in surface pixels, Android top-left convention. */
    private volatile boolean mSharpRectSet;
    private volatile int mSharpX;
    private volatile int mSharpY;
    private volatile int mSharpW = 1;
    private volatile int mSharpH = 1;
    private float mEdgeScrimR;
    private float mEdgeScrimG;
    private float mEdgeScrimB;
    private volatile float mEdgeScrimA = 0.4f;
    private float mEdgeBlurRadiusPx = 32f;

    public void setEdgeBlurEnabled(boolean enabled) {
        mEdgeBlurEnabled = enabled;
        mView.requestRender();
    }

    /** Main-viewfinder background tint opacity (0..1); panels unaffected. */
    public void setEdgeScrimAlpha(float alpha) {
        mEdgeScrimA = Math.max(0f, Math.min(1f, alpha));
        mView.requestRender();
    }

    /** Selfie illumination amount (0..1), animated on the UI thread. */
    private volatile float mIllum;
    private ValueAnimator illuminationAnimator;

    private float illuminationTarget;

    /** Animates the warm-white selfie illumination surround on/off. */
    public void setIllumination(boolean on) {
        float target = on ? 1f : 0f;
        // Refresh paths call this repeatedly; don't restart the animator
        // when the target hasn't changed (visible pulsing otherwise).
        if (target == illuminationTarget) return;
        illuminationTarget = target;
        if (illuminationAnimator != null) illuminationAnimator.cancel();
        if (Math.abs(mIllum - target) < 0.001f) {
            mView.requestRender();
            return;
        }
        illuminationAnimator = ValueAnimator.ofFloat(mIllum, target);
        illuminationAnimator.setDuration(Motion.durationMedium2(mView.getContext()));
        illuminationAnimator.setInterpolator(Motion.emphasized(mView.getContext()));
        illuminationAnimator.addUpdateListener(animation -> {
            mIllum = (float) animation.getAnimatedValue();
            mView.requestRender();
        });
        illuminationAnimator.start();
    }

    /**
     * Rounds the sharp preview's corners (when the round-edges option is on) so
     * the blurred backdrop shows through the cut corners.
     */
    public void setRoundCorners(boolean enabled) {
        mRoundCorners = enabled;
        mView.requestRender();
    }

    public void setSharpRect(Rect rect) {
        if (rect == null) {
            mSharpRectSet = false;
        } else {
            mSharpX = rect.left;
            mSharpY = rect.top;
            mSharpW = Math.max(1, rect.width());
            mSharpH = Math.max(1, rect.height());
            mSharpRectSet = true;
        }
        mView.requestRender();
    }

    /**
     * Downscale factor of the blur render targets relative to the surface.
     * Both targets are created with GL_LINEAR filtering, so the blurred copy is
     * upsampled smoothly wherever it is composited; an eighth-resolution copy is
     * indistinguishable under the blur while quartering the target storage and
     * the fullscreen blur passes' fragment work.
     */
    private static final float BLUR_SCALE = 0.125f;

    /** Frames between retries of a failed program build (~2s at 30fps). */
    private static final int PROGRAM_RETRY_FRAMES = 60;
    private int mProgramRetryCountdown = PROGRAM_RETRY_FRAMES;

    /** Rounds the sharp preview's corners so the backdrop shows through. */
    private volatile boolean mRoundCorners;
    private float mRoundCornerRadiusPx = 40f;

    private int mSharpProgram;
    private int mBlurOesProgram;
    private int mBlur2dProgram;
    private int mPanelBlurProgram;
    private int mEdgeBlurProgram;
    private int mAnalysisProgram;
    private int uCornerRadius;
    private int uSharpOrigin;
    private int uSnapshotAlpha;
    private int uSnapshotSampler;
    private int uSharpHdrSurface;
    private int uSharpPqScale;
    private int uEdgeViewSize;
    private int uEdgeSharpOrigin;
    private int uEdgeSharpSize;
    private int uEdgeCornerRadius;
    private int uEdgeScrimColor;
    private int uEdgeScrimAlpha;
    private int uEdgeHdrSurface;
    private int uEdgePqScale;
    /** Blur-pass uniform locations, resolved once per program build. */
    private int uOesViewSize;
    private int uOesFboSize;
    private int uOesOffsetPx;
    private int uOesSharpOrigin;
    private int uOesSharpSize;
    private int uOesCos;
    private int uOesSin;
    private int uOesMirror;
    private int u2dFboSize;
    private int u2dOffsetPx;
    private int u2dClampMin;
    private int u2dClampMax;
    private int uPanelViewSize;
    private int uPanelSampleMin;
    private int uPanelSampleMax;
    private int uPanelCenter;
    private int uPanelHalfSize;
    private int uPanelAngle;
    private int uPanelRadius;
    private int uPanelAlpha;
    private int uPanelPillTop;
    private int uPanelDomeHeight;
    private int uPanelShoulderRadius;
    private int uPanelHdrSurface;
    private int uPanelPqScale;
    private int uPanelRim;
    private int uPanelShadow;
    private int uPanelScrim;
    private int uEdgeIllum;
    /** Clamp rect for the separable blur passes, in FBO UV space. */
    private float mBlurClampMinX;
    private float mBlurClampMinY = 1f;
    private float mBlurClampMaxX = 1f;
    private float mBlurClampMaxY = 1f;

    private int mFboA;
    private int mFboB;
    private int mBlurTexA;
    private int mBlurTexB;
    private int mBlurW;
    private int mBlurH;
    private int mViewW = 1;
    private int mViewH = 1;

    /**
     * Snapshot of the previous camera's rendered frame, used to crossfade a
     * mode/aspect switch between the old and the new capture. Taken with a
     * GPU-side framebuffer copy inside a rendered frame; alpha 1 shows it,
     * 0 shows the live preview.
     */
    private int mSnapshotTex;
    private int mSnapshotFbo;
    private int mSnapshotW, mSnapshotH;
    // Small downscale target for readback (thumbnail use only): reading the
    // full sharp rect stalled the GL thread for ~500ms on quad taps.
    private int mSnapshotSmallTex;
    private int mSnapshotSmallFbo;
    private int mSnapshotSmallW, mSnapshotSmallH;
    private static final int SNAPSHOT_READBACK_MAX_DIM = 480;
    // GL-thread only: readback waiting for the next captured snapshot.
    private java.util.function.Consumer<android.graphics.Bitmap> mPendingSnapshotCallback;
    private volatile boolean mSnapshotRequested;
    private volatile boolean mSnapshotValid;
    private volatile float mSnapshotAlpha;
    private volatile long mSnapshotSetMs;
    private volatile long mSnapshotLastUpdateMs;
    private volatile boolean mSnapshotExpired;

    /** Queues a snapshot of the next rendered frame (GPU-side, no bitmap). */
    public void requestSnapshot() {
        mSnapshotRequested = true;
        mSnapshotExpired = false;
        mView.requestRender();
    }

    /** Hard-clear any held snapshot layer (capture start / lens switch hedge). */
    public void clearSnapshotLayer() {
        mSnapshotAlpha = 0f;
        mSnapshotValid = false;
        mSnapshotExpired = true;
        mView.requestRender();
    }

    /**
     * Snapshot crossfade progress: 1 shows the snapshot (the previous capture),
     * 0 the live preview. Reaching 0 invalidates the snapshot.
     */
    public void setSnapshotAlpha(float alpha) {
        float clamped = Math.max(0f, Math.min(1f, alpha));
        if (Math.abs(clamped - mSnapshotAlpha) < 0.003f) {
            return;
        }
        // Expiry latch: once decayed, a lingering animator must not
        // resurrect the layer by writing stale animated values.
        if (mSnapshotExpired && clamped > mSnapshotAlpha) return;
        if (clamped > 0.5f && mSnapshotAlpha <= 0.5f) mSnapshotSetMs = System.currentTimeMillis();
        mSnapshotAlpha = clamped;
        mSnapshotLastUpdateMs = System.currentTimeMillis();
        if (clamped <= 0.003f) {
            mSnapshotValid = false;
        }
        mView.requestRender();
    }

    /**
     * Pre-peaking analysis target used by the histogram/waveform scopes. The
     * camera texture is sampled once into this small offscreen buffer so the
     * scopes never see the focus-peaking overlay baked into the sharp pass.
     */
    public static final int ANALYSIS_WIDTH = 256;
    public static final int ANALYSIS_HEIGHT = 192;
    private int mAnalysisFbo;
    private int mAnalysisTex;
    private ByteBuffer mAnalysisBuffer;
    private int uAnalysisTexRotateMatrix;
    private int uAnalysisMirror;
    private AnalysisCallback mPendingAnalysis;

    public interface AnalysisCallback {
        void onAnalysisFrame(byte[] rgba, int width, int height);
    }

    public interface ScanCallback {
        void onScanFrame(byte[] rgba, int width, int height,
                         int sharpLeft, int sharpBottom, int sharpW, int sharpH,
                         int surfaceW, int surfaceH);
    }

    private ScanCallback mPendingScan;
    private int mScanFbo, mScanTex;
    private int mScanTexW, mScanTexH;
    private ByteBuffer mScanBuffer;
    private int mLastSharpLeft, mLastSharpBottom, mLastSharpW, mLastSharpH;

    /** Queues one scan-mode readback (GL thread); a newer request replaces an unserviced one. */
    public void requestScan(ScanCallback callback) {
        if (callback == null) return;
        mPendingScan = callback;
        mView.requestRender();
    }

    /**
     * Queues one analysis readback (GL thread). The callback receives a copy of
     * the RGBA bytes for the frame rendered after the request and runs on the
     * GL thread; a newer request replaces an unserviced one.
     */
    public void requestAnalysis(AnalysisCallback callback) {
        if (callback == null) return;
        mPendingAnalysis = callback;
        mView.requestRender();
    }

    /**
     * Frames to observe before an ISZ lens transition is considered settled.
     * ~10 frames at 30fps covers the sensor's readout-mode switch latency.
     */
    public static final int ISZ_SETTLE_FRAMES = 10;

    /**
     * While true, newly arrived frames are counted toward the settle threshold
     * for ISZ sensor-mode transitions. Every frame is still latched (on the GL
     * thread, without rendering) so the camera pipeline keeps flowing, while
     * the SurfaceView keeps presenting the frozen pre-switch frame until the
     * sensor has settled. Latching without rendering can never stall the
     * pipeline, so this mask cannot wedge the preview.
     */
    private volatile boolean mSettleTracking;
    private final IszSettleCounter mSettleCounter = new IszSettleCounter(ISZ_SETTLE_FRAMES);

    /**
     * One-shot listener posted to the view once settle tracking completes, so
     * callers can sequence work on the newly live preview (e.g. the aspect
     * switch fade reveal). Re-arming replaces a listener that has not fired.
     */
    private volatile Runnable mSettleListener;

    /**
     * Begins settle tracking with an explicit frame threshold, reporting
     * completion on the view's thread once live rendering resumes. Safe to call
     * from any thread.
     */
    public void beginSettleTracking(Runnable onSettled, int frames) {
        mSettleCounter.reset(frames);
        mSettleListener = onSettled;
        mSettleTracking = true;
    }

    /**
     * Begins settle tracking for an ISZ lens-switch mask. Tracking stops on its
     * own at the threshold; a stuck flag with no frames is inert. Safe to call
     * from any thread.
     */
    public void beginSettleTracking() {
        mSettleCounter.reset();
        mSettleTracking = true;
    }

    private final GLPreview mView;
    private ManualModeConsole mManualModeConsole;

    public void setManualModeConsole(ManualModeConsole console) {
        this.mManualModeConsole = console;
    }

    MainRenderer(GLPreview view) {
        mView = view;
        mRoundCornerRadiusPx = view.getResources().getDimension(R.dimen.viewfinder_round_corner_radius);
        pVertex = ByteBuffer.allocateDirect(8 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer();
        float[] vtmp = { 1.0f, -1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f };
        pVertex.put(vtmp);
        pVertex.position(0);
        pTexCoord = ByteBuffer.allocateDirect(8 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer();
        float[] ttmp = { 1.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f };
        pTexCoord.put(ttmp);
        pTexCoord.position(0);
        setOrientation(180);
    }

    public void onDrawFrame(GL10 unused) {
        if (!mGLInit)
            return;
        {
            long nowNs = System.nanoTime();
            if (mVfLastDrawNs > 0) {
                mVfIntervalAccumNs += nowNs - mVfLastDrawNs;
                mVfIntervalCount++;
            }
            mVfLastDrawNs = nowNs;
        }
        // Hard bound on snapshot hold: a stuck animator must never pin the
        // frozen layer over the live finder (embossed ghost layer).
        if ((mSnapshotAlpha > 0.5f && System.currentTimeMillis() - mSnapshotSetMs > 900)
                || (mSnapshotAlpha > 0.02f && System.currentTimeMillis() - mSnapshotLastUpdateMs > 1200)) {
            mSnapshotAlpha = 0f;
            mSnapshotValid = false;
            mSnapshotExpired = true;
        }
        // Always start from the window framebuffer: a skipped pass must never
        // leave the blur FBO bound across frames.
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0);

        // A program can fail to build (unreadable asset, driver hiccup); retry
        // rarely so the pipeline can heal itself without hammering the GL thread.
        if (mSharpProgram == 0 || mBlurOesProgram == 0 || mBlur2dProgram == 0
                || mPanelBlurProgram == 0 || mEdgeBlurProgram == 0
                || mAnalysisProgram == 0) {
            if (--mProgramRetryCountdown <= 0) {
                ensureGlPrograms();
                mProgramRetryCountdown = PROGRAM_RETRY_FRAMES;
            }
        }

        synchronized (this) {
            if (mUpdateST) {
                mSTexture.updateTexImage();
                mUpdateST = false;
                // A fresh frame is on the texture, so it is safe to apply a
                // transform queued for the camera that produced it. Renders
                // before this keep the previous frame's transform, which is
                // what stops the frozen viewfinder frame from flashing 180
                // degrees (and mirrored) while a facing flip opens.
                applyPendingTransform();
            }
        }

        // Scopes sample the camera texture before the peaking shader runs.
        if (mPendingAnalysis != null) {
            runAnalysisPass();
        }
        if (mPendingScan != null) {
            runScanPass();
        }

        // Sharp preview, letterboxed into the viewfinder rect when the surface
        // is full-bleed (edge blur enabled). Without a sharp rect the whole
        // surface is the viewfinder, exactly as before.
        int sharpLeft = mSharpRectSet ? Math.max(0, mSharpX) : 0;
        int sharpWidth = mSharpRectSet ? Math.min(mSharpW, mViewW - sharpLeft) : mViewW;
        int sharpBottom = mSharpRectSet ? Math.max(0, mViewH - (mSharpY + mSharpH)) : 0;
        int sharpHeight = mSharpRectSet ? Math.min(mSharpH, mViewH - sharpBottom) : mViewH;
        sharpWidth = Math.max(1, sharpWidth);
        sharpHeight = Math.max(1, sharpHeight);
        mLastSharpLeft = sharpLeft;
        mLastSharpBottom = sharpBottom;
        mLastSharpW = sharpWidth;
        mLastSharpH = sharpHeight;
        // The blurred backdrop is drawn whenever the option is on: it fills the
        // letterbox areas and shows through the rounded-corner cutouts.
        boolean hwRendered = false;
        if (mRawHwEnabled) {
            int bin = Math.max(1, mRawHwBin);
            int macroFullW = mPendingHwW > 0 ? Math.max(2, mPendingHwW / bin) : sharpWidth;
            int macroFullH = mPendingHwH > 0 ? Math.max(2, mPendingHwH / bin) : sharpHeight;
            // Centre-crop the sensor frame to the sharp-rect aspect (in
            // sensor space, accounting for the quarter-turn), then zoom.
            float srcAspect = macroFullW / (float) Math.max(1, macroFullH);
            float dstAspectDisplay = sharpHeight > 0 ? sharpWidth / (float) sharpHeight : srcAspect;
            boolean rotOdd = (((mRawHwRotationDeg / 90) & 1) == 1);
            float dstAspectSensor = rotOdd ? 1f / Math.max(dstAspectDisplay, 1e-3f) : dstAspectDisplay;
            float cfX = srcAspect > dstAspectSensor ? dstAspectSensor / srcAspect : 1f;
            float cfY = srcAspect > dstAspectSensor ? 1f : srcAspect / Math.max(dstAspectSensor, 1e-3f);
            float zoom = Math.max(0.05f, Math.min(1f, mRawHwZoomFrac));
            mHwCropFracX = cfX * zoom;
            mHwCropFracY = cfY * zoom;
            // Fused path renders at sharp-rect resolution; the legacy
            // two-pass fallback keeps macro-res dims (aspect crop only, so
            // pinch zoom does not realloc the target per frame).
            boolean fusedReady = false;
            if (mPendingHwFmt >= 0) {
                try { fusedReady = ensureFusedProgram(mPendingHwFmt); } catch (Throwable t) { fusedReady = false; }
            }
            int fboW, fboH;
            if (fusedReady) {
                float sc = Math.max(0.25f, Math.min(1f, mRawHwRenderScale));
                fboW = Math.max(2, Math.round(sharpWidth * sc));
                fboH = Math.max(2, Math.round(sharpHeight * sc));
            } else {
                int cropW = Math.max(2, (int) (macroFullW * cfX));
                int cropH = Math.max(2, (int) (macroFullH * cfY));
                fboW = rotOdd ? cropH : cropW;
                fboH = rotOdd ? cropW : cropH;
            }
            if (ensureHwFbo(fboW, fboH)) {
                try { hwRendered = renderRawHw(mHwFbo, fboW, fboH); } catch (Throwable t) { hwRendered = false; }
            }
        }
        mHwRendered = hwRendered;
        if (hwRendered && mLinearCallback != null && mToneModel != 0 && mFusedProgram != 0) {
            long nowMs = System.currentTimeMillis();
            // Quad full-res linear analysis is the expensive tier: run it
            // at a third of the cadence (estimator EMA covers the gap).
            if (nowMs - mLastLinearMs > (mRawHwBin == 2 ? 300 : 100)) {
                mLastLinearMs = nowMs;
                try { runLinearAnalysis(); } catch (Throwable t) {
                    android.util.Log.w("RawVf", "linear analysis failed", t);
                }
            }
        }
        boolean edgeBlur = mEdgeBlurEnabled;
        uploadPendingLlf();
        // LLF Tier-B pyramid runs at HwFbo (render-scale) resolution and
        // supersedes the Tier-A blur-as-average path (no forced blur passes
        // for LLF anymore; blur is only for panels/edge backdrop now).
        boolean llfActive = mLlfEnabled && hwRendered && mLlfTex != 0;
        boolean llfDone = false;
        long pyrNs = 0;
        if (llfActive) {
            // Skip the rebuild when the pyramid still matches the current
            // FBO content (renderRawHw short-circuits cached frames; the
            // pyramid textures are still valid in that case).
            int expectBaseW = mLlfHalfStart ? Math.max(2, (mHwFboW + 1) / 2) : mHwFboW;
            int expectBaseH = mLlfHalfStart ? Math.max(2, (mHwFboH + 1) / 2) : mHwFboH;
            boolean pyramidStale = !mLlfPyramidValid
                    || mLlfBuiltContentVersion != mHwContentVersion
                    || mLlfBuiltHalfStart != mLlfHalfStart
                    || mLlfBaseW != expectBaseW || mLlfBaseH != expectBaseH;
            if (!pyramidStale) {
                llfDone = true;
            } else {
                long pyrT0 = System.nanoTime();
                try { llfDone = runLlfPyramid(); } catch (Throwable t) {
                    android.util.Log.w("RawVf", "LLF pyramid failed", t);
                    llfDone = false;
                }
                pyrNs = System.nanoTime() - pyrT0;
                if (llfDone) {
                    mLlfPyramidValid = true;
                    mLlfBuiltContentVersion = mHwContentVersion;
                    mLlfBuiltHalfStart = mLlfHalfStart;
                } else {
                    mLlfPyramidValid = false;
                }
            }
        }

        // Blur first: both the panel backdrops and the edge backdrop sample it.
        List<PanelBlurSpec> blur = mPanelBlurSpecs;
        boolean hasPanels = blur != null && !blur.isEmpty();
        boolean blurReady = false;
        long blurNs = 0;
        if ((hasPanels || edgeBlur)
                && mBlurOesProgram != 0 && mBlur2dProgram != 0
                && ensureBlurTargets()) {
            float blurRadius = hasPanels ? blur.get(0).blurRadius : mEdgeBlurRadiusPx;
            long blurT0 = System.nanoTime();
            blurReady = runBlurPasses(blurRadius, sharpLeft, sharpBottom, sharpWidth, sharpHeight);
            blurNs = System.nanoTime() - blurT0;
        }

        // Governor now covers the whole HW section (fused/legacy render +
        // LLF pyramid + blur), not just the fused pass: the pyramid
        // previously ran unmeasured and could overrun the frame budget
        // invisibly to adaptRenderScale. (CPU submission times; they stall
        // under GPU backpressure, which is what the windows react to.)
        if (hwRendered && mLastHwPassNs > 0) {
            mPerfAccumNs += mLastHwPassNs + pyrNs + blurNs;
            if (++mPerfCount >= 30) {
                double cpuAvgMs = (mPerfAccumNs / 1e6) / mPerfCount;
                mVfIntervalAvgMs = mVfIntervalCount > 0
                        ? mVfIntervalAccumNs / (double) mVfIntervalCount / 1e6 : 0;
                // Feed/GPU-bound slowdown the CPU signal cannot see: force
                // the slow path when frames actually arrive slowly.
                double effectiveAvgMs = mVfIntervalAvgMs > 26.0 ? 23.0 : cpuAvgMs;
                adaptRenderScale(effectiveAvgMs);
                mPerfAccumNs = 0;
                mPerfCount = 0;
                mVfIntervalAccumNs = 0;
                mVfIntervalCount = 0;
            }
        }

        // Every frame starts from black: the sharp pass is the only
        // fullscreen paint, so without this clear any skipped/degenerate
        // sharp draw would leave recycled EGL garbage on screen. The blur
        // passes leave a blur FBO bound, so the window framebuffer is bound
        // back first.
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0);
        GLES30.glViewport(0, 0, mViewW, mViewH);
        GLES20.glClearColor(0f, 0f, 0f, 1f);
        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT);

        // Full-bleed blurred backdrop under the sharp preview.
        if (blurReady && edgeBlur) {
            drawEdgeBackdrop(sharpLeft, sharpBottom, sharpWidth, sharpHeight);
        }

        // Sharp preview, letterboxed into the viewfinder rect when the surface
        // is full-bleed (edge blur enabled). Without a sharp rect the whole
        // surface is the viewfinder, exactly as before.
        setViewportClamped(sharpLeft, sharpBottom, sharpWidth, sharpHeight, mViewW, mViewH);
        GLES20.glDisable(GLES20.GL_BLEND);
        boolean drewHw = false;
        if (hwRendered && ensureBlitProgram()) {
            GLES20.glUseProgram(mBlitProgram);
            GLES20.glUniform1i(uBlitTex, 0);
            GLES20.glUniform1f(uBlitCornerRadius, mRoundCorners ? mRoundCornerRadiusPx : 0f);
            GLES20.glUniform2f(uBlitSharpOrigin, sharpLeft, sharpBottom);
            GLES20.glUniform2f(uBlitResolution, sharpWidth, sharpHeight);
            boolean blitSnapshot = mSnapshotValid && mSnapshotTex != 0 && mSnapshotAlpha > 0.003f;
            GLES20.glUniform1f(uBlitSnapshotAlpha, blitSnapshot ? mSnapshotAlpha : 0f);
            if (blitSnapshot) {
                GLES20.glUniform1i(uBlitSnapshot, 2);
                GLES20.glActiveTexture(GLES30.GL_TEXTURE2);
                GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, mSnapshotTex);
                GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
            }
            boolean llfOn = llfActive && llfDone;
            GLES20.glUniform1f(uBlitLlfOn, llfOn ? 1f : 0f);
            GLES20.glUniform1f(uBlitHdrSurface, mHdrSurfaceActive ? 1f : 0f);
            GLES20.glUniform1f(uBlitPqScale, mPqScale);
            // Upload pending tone textures (incl. the inverse curve) before
            // the LLF binds below clobber units 3/5; normally already done
            // by the fused pass, this also covers the legacy render path.
            uploadPendingToneTextures();
            if (mHdrSurfaceActive && mLastHdrBlitLogMs + 1000 < System.currentTimeMillis()) {
                mLastHdrBlitLogMs = System.currentTimeMillis();
                android.util.Log.i("HdrPreview", "blit llfOn=" + llfOn + " llfActive=" + llfActive
                        + " llfDone=" + llfDone + " llfEnabled=" + mLlfEnabled
                        + " llfTex=" + (mLlfTex != 0) + " gainMax=" + mGainMax
                        + " anchor=" + mGainAnchor + " invTex=" + (mInvCurveTex != 0)
                        + " awp=" + mAdaptiveWhitePoint + " srf=" + mHdrSurfaceActive);
            }
            GLES20.glUniform1f(uBlitDenoiseAmt, llfOn || hwRendered ? mDenoiseAmt : 0f);
            GLES20.glUniform1f(uBlitDenoiseSigma, mDenoiseSigma);
            int g0Tex = 0;
            if (llfOn) {
                GLES20.glUniform1i(uBlitLlfRecon, 1);
                GLES20.glActiveTexture(GLES30.GL_TEXTURE1);
                GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, mLlfReconTexArr[0]);
                // Gain denominator: pyramid level-1 luma (binomial-filtered,
                // denoised). Falls back to recon itself (gain 1) if the
                // pyramid has a single level.
                int g1Tex = (mLlfLevels >= 2 && mLlfGTex != null && mLlfGTex[1] != 0)
                        ? mLlfGTex[1] : mLlfReconTexArr[0];
                GLES20.glUniform1i(uBlitLlfG1, 3);
                GLES20.glActiveTexture(GLES30.GL_TEXTURE3);
                GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, g1Tex);
                int g2Tex = (mLlfLevels >= 3 && mLlfGTex != null && mLlfGTex[2] != 0)
                        ? mLlfGTex[2] : g1Tex;
                GLES20.glUniform1i(uBlitLlfG2, 5);
                GLES20.glActiveTexture(GLES30.GL_TEXTURE5);
                GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, g2Tex);
                // Full-res luma for Ultra HDR gain localization (speculars).
                g0Tex = (mLlfLevels >= 1 && mLlfGTex != null && mLlfGTex[0] != 0)
                        ? mLlfGTex[0] : 0;
                if (g0Tex != 0) {
                    GLES20.glUniform1i(uBlitLlfG0, 6);
                    GLES20.glActiveTexture(GLES30.GL_TEXTURE6);
                    GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, g0Tex);
                }
                GLES20.glUniform1f(uBlitLlfEps, mLlfEps);
                GLES20.glUniform1f(uBlitLlfPreserve, mLlfPreserve ? 1f : 0f);
                GLES20.glUniform1f(uBlitLlfChromaCap, mLlfChromaCap);
                GLES20.glUniform1f(uBlitLlfChromaFade, mLlfChromaFade);
                GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
            }
            // Ultra HDR gain: independent of LLF (the shader falls back to
            // the sampled luma when no pyramid denominator is available).
            if (mHdrSurfaceActive && mInvCurveTex != 0) {
                GLES20.glUniform1f(uBlitAdaptiveWP, mAdaptiveWhitePoint);
                GLES20.glUniform1f(uBlitGainAnchor, mGainAnchor);
                GLES20.glUniform1f(uBlitGainMax, mGainMax);
                GLES20.glUniform1f(uBlitPqScale, mPqScale);
                GLES20.glUniform1f(uBlitGainOn, mGainMax > 0.001f ? 1f : 0f);
                GLES20.glUniform1f(uBlitGainG0, g0Tex != 0 ? 1f : 0f);
                GLES20.glUniform1i(uBlitInvCurve, 4);
                GLES20.glActiveTexture(GLES30.GL_TEXTURE4);
                GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, mInvCurveTex);
                GLES20.glActiveTexture(GLES30.GL_TEXTURE0);
            } else {
                GLES20.glUniform1f(uBlitGainOn, 0f);
                GLES20.glUniform1f(uBlitGainMax, 0f);
                GLES20.glUniform1f(uBlitGainG0, 0f);
            }
            bindQuadAttributes(mBlitProgram);
            GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, mHwFboTex);
            GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4);
            drewHw = true;
        }
        if (!drewHw) {
        GLES20.glUseProgram(mSharpProgram);
        GLES20.glUniformMatrix4fv(uTexRotateMatrix, 1, false, mTexRotateMatrix, 0);
        GLES20.glUniform1i(enablePeak, getPeakEnabled());
        GLES20.glUniform1i(mirror, mMirrorPreview ? 1 : 0);
        GLES20.glUniform1f(uQuadFixEnabled, mQuadFixEnabled ? 1f : 0f);
        if (uSharpHdrSurface >= 0) GLES20.glUniform1f(uSharpHdrSurface, mHdrSurfaceActive ? 1f : 0f);
        if (uSharpPqScale >= 0) GLES20.glUniform1f(uSharpPqScale, mPqScale);
        if (mQuadFixEnabled && uQuadFix >= 0) {
            GLES20.glUniformMatrix3fv(uQuadFix, 1, false, mQuadFixMatrix, 0);
        }
        GLES20.glUniform2f(resolution, sharpWidth, sharpHeight);
        GLES20.glUniform1f(uCornerRadius, mRoundCorners ? mRoundCornerRadiusPx : 0f);
        GLES20.glUniform2f(uSharpOrigin, sharpLeft, sharpBottom);
        // Mode/aspect switch crossfade: the previous capture's snapshot is
        // mixed over the live preview until its alpha reaches zero.
        boolean snapshot = mSnapshotValid && mSnapshotTex != 0 && mSnapshotAlpha > 0.003f;
        GLES20.glUniform1f(uSnapshotAlpha, snapshot ? mSnapshotAlpha : 0f);
        if (snapshot) {
            GLES20.glUniform1i(uSnapshotSampler, 1);
            GLES20.glActiveTexture(GLES20.GL_TEXTURE1);
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, mSnapshotTex);
            GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        }
        bindQuadAttributes(mSharpProgram);
        // The blur passes bind 2D textures to unit 0; re-bind the camera texture.
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, hTex[0]);
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4);
        }
        // GLES20.glFlush();

        // Snapshot the just-drawn sharp preview for the mode/aspect switch
        // crossfade. It must happen inside the frame (the back buffer is
        // undefined after the swap) and before the panels, so the snapshot is
        // exactly the camera capture without any frosted backdrops.
        if (mSnapshotRequested) {
            captureSnapshot(sharpLeft, sharpBottom, sharpWidth, sharpHeight);
        }

        // Live frosted-glass backdrops behind the visible camera panels.
        if (blurReady && hasPanels) {
            compositePanels(blur, sharpLeft, sharpBottom, sharpWidth, sharpHeight);
        }
    }

    /** Creates the snapshot texture once (GL thread only). */
    private boolean ensureSnapshotTarget() {
        if (mSnapshotTex != 0) {
            return true;
        }
        int[] tex = new int[1];
        GLES20.glGenTextures(1, tex, 0);
        if (tex[0] == 0) {
            return false;
        }
        mSnapshotTex = tex[0];
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, mSnapshotTex);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR);
        return true;
    }

    /**
     * Copies the sharp rect of the current framebuffer (the just-drawn
     * preview) into the snapshot texture, so the crossfade samples exactly the
     * previous capture. Runs on the GL thread.
     */
    private void captureSnapshot(int sharpLeft, int sharpBottom, int sharpWidth, int sharpHeight) {
        mSnapshotRequested = false;
        if (!ensureSnapshotTarget()) {
            mSnapshotValid = false;
            fulfilPendingSnapshot(null);
            return;
        }
        try {
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, mSnapshotTex);
            GLES20.glCopyTexImage2D(GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGB,
                    Math.max(0, sharpLeft), Math.max(0, sharpBottom),
                    Math.max(1, sharpWidth), Math.max(1, sharpHeight), 0);
        } catch (Exception e) {
            android.util.Log.w("MainRenderer", "snapshot capture failed", e);
            mSnapshotValid = false;
            fulfilPendingSnapshot(null);
            return;
        }
        mSnapshotValid = true;
        mSnapshotW = Math.max(1, sharpWidth);
        mSnapshotH = Math.max(1, sharpHeight);
        fulfilPendingSnapshot(true);
    }

    /** GL-thread only: hands a deferred readback its just-captured bitmap. */
    private void fulfilPendingSnapshot(Boolean captured) {
        java.util.function.Consumer<android.graphics.Bitmap> callback = mPendingSnapshotCallback;
        if (callback == null) {
            return;
        }
        mPendingSnapshotCallback = null;
        if (Boolean.TRUE.equals(captured)) {
            // Requested is already consumed, so this reads back now.
            readSnapshotBitmap(callback);
        } else {
            deliverSnapshot(callback, null);
        }
    }

    /**
     * GL-thread only: read back the last captured snapshot texture as a
     * Bitmap (top-row-first), delivered on the UI thread. If a capture is
     * in flight (or nothing valid is held), the readback is deferred until
     * the next capture lands.
     */
    public void readSnapshotBitmap(java.util.function.Consumer<android.graphics.Bitmap> callback) {
        if (mSnapshotRequested || !mSnapshotValid || mSnapshotTex == 0) {
            if (!mSnapshotRequested) {
                // Nothing valid held and no capture in flight — e.g. the
                // surface was recreated (lens switch) after a draw consumed
                // the request but before this readback ran. Request a fresh
                // capture and defer instead of delivering null.
                mSnapshotRequested = true;
                mView.requestRender();
            }
            // The capture draw has not run yet; captureSnapshot() fulfils
            // this when it lands. Latest readback wins (a stale callback
            // is dropped, matching the caller's shot token).
            mPendingSnapshotCallback = callback;
            return;
        }
        int w = mSnapshotW, h = mSnapshotH;
        if (w <= 0 || h <= 0) {
            deliverSnapshot(callback, null);
            return;
        }
        if (mSnapshotFbo == 0) {
            int[] fbo = new int[1];
            GLES20.glGenFramebuffers(1, fbo, 0);
            mSnapshotFbo = fbo[0];
        }
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, mSnapshotFbo);
        GLES20.glFramebufferTexture2D(GLES20.GL_FRAMEBUFFER, GLES20.GL_COLOR_ATTACHMENT0,
                GLES20.GL_TEXTURE_2D, mSnapshotTex, 0);
        if (GLES20.glCheckFramebufferStatus(GLES20.GL_FRAMEBUFFER) != GLES20.GL_FRAMEBUFFER_COMPLETE) {
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0);
            deliverSnapshot(callback, null);
            return;
        }
        // Downscale into a small target first (thumbnail use only): a
        // full-rect readback stalled this thread ~500ms on quad taps
        // (pipeline drain + multi-MB CPU swizzle/flip + allocation churn).
        int rw = w, rh = h;
        boolean downscaled = false;
        if (Math.max(w, h) > SNAPSHOT_READBACK_MAX_DIM) {
            float s = SNAPSHOT_READBACK_MAX_DIM / (float) Math.max(w, h);
            rw = Math.max(1, Math.round(w * s));
            rh = Math.max(1, Math.round(h * s));
            downscaled = blitSnapshotDown(rw, rh);
            if (!downscaled) {
                rw = w; rh = h;
                GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, mSnapshotFbo);
            }
        }
        java.nio.ByteBuffer pixels = java.nio.ByteBuffer.allocateDirect(rw * rh * 4)
                .order(java.nio.ByteOrder.nativeOrder());
        GLES20.glReadPixels(0, 0, rw, rh, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, pixels);
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0);
        // Flip/swizzle/Bitmap creation happen on the UI thread in
        // deliverSnapshotPixels; the GL thread only reads pixels here.
        deliverSnapshotPixels(callback, pixels, rw, rh);
    }

    /** GL-thread only: blits the snapshot FBO to the small target. False on any failure. */
    private boolean blitSnapshotDown(int rw, int rh) {
        if (mSnapshotSmallTex == 0 || mSnapshotSmallW != rw || mSnapshotSmallH != rh) {
            if (mSnapshotSmallTex != 0) {
                int[] tex = new int[]{mSnapshotSmallTex};
                GLES20.glDeleteTextures(1, tex, 0);
                mSnapshotSmallTex = 0;
            }
            if (mSnapshotSmallFbo == 0) {
                int[] fbo = new int[1];
                GLES20.glGenFramebuffers(1, fbo, 0);
                mSnapshotSmallFbo = fbo[0];
            }
            int[] tex = new int[1];
            GLES20.glGenTextures(1, tex, 0);
            mSnapshotSmallTex = tex[0];
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, mSnapshotSmallTex);
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR);
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR);
            GLES20.glTexImage2D(GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGBA, rw, rh, 0,
                    GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, null);
            mSnapshotSmallW = rw;
            mSnapshotSmallH = rh;
        }
        GLES30.glBindFramebuffer(GLES30.GL_DRAW_FRAMEBUFFER, mSnapshotSmallFbo);
        GLES20.glFramebufferTexture2D(GLES20.GL_FRAMEBUFFER, GLES20.GL_COLOR_ATTACHMENT0,
                GLES20.GL_TEXTURE_2D, mSnapshotSmallTex, 0);
        if (GLES20.glCheckFramebufferStatus(GLES20.GL_FRAMEBUFFER) != GLES20.GL_FRAMEBUFFER_COMPLETE) {
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0);
            return false;
        }
        GLES20.glGetError(); // drain stale errors so the blit check is meaningful
        GLES30.glBlitFramebuffer(0, 0, mSnapshotW, mSnapshotH, 0, 0, rw, rh,
                GLES30.GL_COLOR_BUFFER_BIT, GLES20.GL_LINEAR);
        if (GLES20.glGetError() != GLES20.GL_NO_ERROR) {
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0);
            return false;
        }
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, mSnapshotSmallFbo);
        return true;
    }

    /** UI thread: RGBA bytes -> ARGB Bitmap (GL rows flipped), then callback. */
    private void deliverSnapshotPixels(java.util.function.Consumer<android.graphics.Bitmap> callback,
                                       java.nio.ByteBuffer pixels, int rw, int rh) {
        // With the Ultra HDR preview surface active the snapshot holds
        // PQ-encoded BT2020 pixels; decode back to encoded BT709 here so
        // the gallery thumbnail is not washed out.
        final boolean hdr = mHdrSurfaceActive;
        final float pqScale = mPqScale;
        mView.post(() -> {
            int[] argb = new int[rw * rh];
            pixels.asIntBuffer().get(argb);
            int[] flipped = new int[rw * rh];
            for (int y = 0; y < rh; y++) {
                int srcRow = (rh - 1 - y) * rw;
                int dstRow = y * rw;
                for (int x = 0; x < rw; x++) {
                    int px = argb[srcRow + x];
                    if (hdr) {
                        // Little-endian RGBA int: R is the low byte.
                        double r2020 = pqDecodeNits(px & 0xFF) / pqScale;
                        double g2020 = pqDecodeNits((px >>> 8) & 0xFF) / pqScale;
                        double b2020 = pqDecodeNits((px >>> 16) & 0xFF) / pqScale;
                        int r = srgbEncodeByte(Math.max(0.0,
                                1.660490 * r2020 - 0.587641 * g2020 - 0.072850 * b2020));
                        int g = srgbEncodeByte(Math.max(0.0,
                                -0.124550 * r2020 + 1.132900 * g2020 - 0.008349 * b2020));
                        int b = srgbEncodeByte(Math.max(0.0,
                                -0.018150 * r2020 - 0.100579 * g2020 + 1.118730 * b2020));
                        flipped[dstRow + x] = 0xFF000000 | (r << 16) | (g << 8) | b;
                    } else {
                        flipped[dstRow + x] = (px & 0xFF000000) | ((px & 0xFF) << 16) | (px & 0xFF00) | ((px >>> 16) & 0xFF);
                    }
                }
            }
            android.graphics.Bitmap bmp = android.graphics.Bitmap.createBitmap(flipped, rw, rh,
                    android.graphics.Bitmap.Config.ARGB_8888);
            callback.accept(bmp);
        });
    }

    /** PQ EOTF for an 8-bit code value, returns absolute nits. */
    private static double pqDecodeNits(int code8) {
        double e = code8 / 255.0;
        double lm = Math.pow(Math.max(e, 0.0), 1.0 / 78.84375);
        double l = Math.pow(Math.max((lm - 0.8359375) / 18.8515625, 0.0), 1.0 / 0.1593017578125);
        return l * 10000.0;
    }

    /** Linear BT709 -> sRGB-encoded byte (clamped). */
    private static int srgbEncodeByte(double lin) {
        double v = lin <= 0.0031308 ? lin * 12.92 : 1.055 * Math.pow(lin, 1.0 / 2.4) - 0.055;
        int b = (int) Math.round(Math.max(0.0, Math.min(1.0, v)) * 255.0);
        return Math.max(0, Math.min(255, b));
    }

    private void deliverSnapshot(java.util.function.Consumer<android.graphics.Bitmap> callback,
                                 android.graphics.Bitmap bmp) {
        mView.post(() -> callback.accept(bmp));
    }

    /**
     * Full-bleed blurred backdrop drawn under the sharp preview. Each letterbox
     * band samples the same frame strip the mirrored bands used (the strip of
     * the viewfinder adjacent to that edge) with the frame's own orientation,
     * so the content is blurred but not flipped. Inside the sharp rect the
     * exact preview position is kept, which is what shows through the
     * rounded-corner cutouts. Blends the shared panel scrim so the bands read
     * as the same glass treatment.
     */
    private void drawEdgeBackdrop(int sharpLeft, int sharpBottom, int sharpWidth, int sharpHeight) {
        if (mEdgeBlurProgram == 0) {
            return;
        }
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0);
        GLES30.glViewport(0, 0, mViewW, mViewH);
        GLES20.glDisable(GLES20.GL_BLEND);
        GLES20.glUseProgram(mEdgeBlurProgram);
        GLES20.glUniform2f(uEdgeViewSize, mViewW, mViewH);
        GLES20.glUniform2f(uEdgeSharpOrigin, sharpLeft, sharpBottom);
        GLES20.glUniform2f(uEdgeSharpSize, sharpWidth, sharpHeight);
        GLES20.glUniform1f(uEdgeCornerRadius, mRoundCorners ? mRoundCornerRadiusPx : 0f);
        GLES20.glUniform3f(uEdgeScrimColor, mEdgeScrimR, mEdgeScrimG, mEdgeScrimB);
        GLES20.glUniform1f(uEdgeScrimAlpha, mEdgeScrimA);
        if (uEdgeIllum >= 0) GLES20.glUniform1f(uEdgeIllum, mIllum);
        if (uEdgeHdrSurface >= 0) GLES20.glUniform1f(uEdgeHdrSurface, mHdrSurfaceActive ? 1f : 0f);
        if (uEdgePqScale >= 0) GLES20.glUniform1f(uEdgePqScale, mPqScale);
        bindQuadAttributes(mEdgeBlurProgram);
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, mBlurTexB);
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4);
    }

    /**
     * Renders one downsampled, separable-blurred copy of the preview into
     * {@code mBlurTexB}. Runs entirely on the GL thread.
     */
    private boolean runBlurPasses(float blurRadius, int sharpLeft, int sharpBottom,
                                  int sharpWidth, int sharpHeight) {
        // Screen-space kernel: the camera pass offsets in view pixels, the FBO
        // passes in FBO pixels. The blurred copy is letterboxed into the sharp
        // rect exactly like the sharp pass, so the offsets stay the plain
        // screen-space radius (identity placement when the rect is full-surface).
        float fboScaleX = (float) mBlurW / (float) Math.max(1, mViewW);
        float fboScaleY = (float) mBlurH / (float) Math.max(1, mViewH);
        float fboOffsetX = blurRadius * fboScaleX;
        float fboOffsetY = blurRadius * fboScaleY;
        // Separable passes sample clamped to the sharp rect (FBO UV space).
        mBlurClampMinX = sharpLeft * fboScaleX / Math.max(1, mBlurW);
        mBlurClampMinY = sharpBottom * fboScaleY / Math.max(1, mBlurH);
        mBlurClampMaxX = (sharpLeft + sharpWidth) * fboScaleX / Math.max(1, mBlurW);
        mBlurClampMaxY = (sharpBottom + sharpHeight) * fboScaleY / Math.max(1, mBlurH);

        // Pass A: horizontal blur of the camera texture into FBO A, inside the
        // sharp rect only.
        GLES20.glDisable(GLES20.GL_BLEND);
        if (mHwRendered) {
            int dstX = Math.round(sharpLeft * fboScaleX);
            int dstY = Math.round(sharpBottom * fboScaleY);
            int dstW = Math.round(sharpWidth * fboScaleX);
            int dstH = Math.round(sharpHeight * fboScaleY);
            GLES30.glBindFramebuffer(GLES30.GL_READ_FRAMEBUFFER, mHwFbo);
            GLES30.glBindFramebuffer(GLES30.GL_DRAW_FRAMEBUFFER, mFboA);
            GLES20.glDisable(GLES20.GL_SCISSOR_TEST);
            GLES30.glBlitFramebuffer(0, 0, mHwFboW, mHwFboH,
                    dstX, dstY, dstX + dstW, dstY + dstH,
                    GLES30.GL_COLOR_BUFFER_BIT, GLES30.GL_LINEAR);
            GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, mFboA);
            // Skip the OES pass below by jumping to pass B via flag.
        } else {
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, mFboA);
        setViewportClamped(Math.round(sharpLeft * fboScaleX), Math.round(sharpBottom * fboScaleY),
                Math.round(sharpWidth * fboScaleX), Math.round(sharpHeight * fboScaleY),
                mBlurW, mBlurH);
        GLES20.glUseProgram(mBlurOesProgram);
        GLES20.glUniform2f(uOesViewSize, mViewW, mViewH);
        GLES20.glUniform2f(uOesFboSize, mBlurW, mBlurH);
        GLES20.glUniform2f(uOesOffsetPx, blurRadius, 0f);
        GLES20.glUniform2f(uOesSharpOrigin, sharpLeft, sharpBottom);
        GLES20.glUniform2f(uOesSharpSize, sharpWidth, sharpHeight);
        GLES20.glUniform1f(uOesCos, mTexRotateMatrix[0]);
        GLES20.glUniform1f(uOesSin, mTexRotateMatrix[1]);
        GLES20.glUniform1i(uOesMirror, mMirrorPreview ? 1 : 0);
        bindQuadAttributes(mBlurOesProgram);
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, hTex[0]);
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4);
        }

        // Pass B: vertical blur of FBO A into FBO B.
        drawFboBlur(mFboB, mBlurTexA, 0f, fboOffsetY);

        // Second H+V iteration smooths the widely spread taps of the 32dp kernel.
        drawFboBlur(mFboA, mBlurTexB, fboOffsetX, 0f);
        drawFboBlur(mFboB, mBlurTexA, 0f, fboOffsetY);
        return true;
    }

    /**
     * Composites the blurred preview over the sharp frame once per visible
     * panel, each masked to its own rounded/circular region. Sampling is clamped
     * to the sharp rect, so a panel over a letterbox band sees the same blurred
     * edge content as the backdrop (identity when the rect is the whole surface).
     */
    private void compositePanels(List<PanelBlurSpec> specs, int sharpLeft, int sharpBottom,
                                 int sharpWidth, int sharpHeight) {
        if (mPanelBlurProgram == 0) {
            return;
        }
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0);
        GLES30.glViewport(0, 0, mViewW, mViewH);
        GLES20.glEnable(GLES20.GL_BLEND);
        GLES20.glBlendFunc(GLES20.GL_SRC_ALPHA, GLES20.GL_ONE_MINUS_SRC_ALPHA);
        GLES20.glUseProgram(mPanelBlurProgram);
        GLES20.glUniform2f(uPanelViewSize, mViewW, mViewH);
        float viewW = Math.max(1f, mViewW);
        float viewH = Math.max(1f, mViewH);
        GLES20.glUniform2f(uPanelSampleMin, sharpLeft / viewW, sharpBottom / viewH);
        GLES20.glUniform2f(uPanelSampleMax,
                (sharpLeft + sharpWidth) / viewW, (sharpBottom + sharpHeight) / viewH);
        if (uPanelHdrSurface >= 0) GLES20.glUniform1f(uPanelHdrSurface, mHdrSurfaceActive ? 1f : 0f);
        if (uPanelPqScale >= 0) GLES20.glUniform1f(uPanelPqScale, mPqScale);
        bindQuadAttributes(mPanelBlurProgram);
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, mBlurTexB);
        for (PanelBlurSpec spec : specs) {
            if (!spec.enabled) {
                continue;
            }
            GLES20.glUniform2f(uPanelCenter, spec.centerX, mViewH - spec.centerY);
            GLES20.glUniform2f(uPanelHalfSize, spec.halfW, spec.halfH);
            // Android rotates clockwise in y-down space; GL is y-up, so negate.
            GLES20.glUniform1f(uPanelAngle, (float) Math.toRadians(-spec.angle));
            GLES20.glUniform1f(uPanelRadius, spec.cornerRadius);
            GLES20.glUniform1f(uPanelAlpha, spec.alpha);
            GLES20.glUniform1f(uPanelPillTop, spec.pillTop);
            GLES20.glUniform1f(uPanelDomeHeight, spec.domeHeight);
            GLES20.glUniform1f(uPanelShoulderRadius, spec.shoulderRadius);
            if (uPanelRim >= 0) GLES20.glUniform1f(uPanelRim, spec.rim);
            if (uPanelShadow >= 0) GLES20.glUniform1f(uPanelShadow, spec.shadow);
            if (uPanelScrim >= 0) GLES20.glUniform1f(uPanelScrim, spec.scrim);
            GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4);
        }
        GLES20.glDisable(GLES20.GL_BLEND);
    }

    /** Runs one 2D blur pass from {@code srcTexture} into {@code fbo}. */
    private void drawFboBlur(int fbo, int srcTexture, float offsetX, float offsetY) {
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, fbo);
        setViewportClamped(0, 0, mBlurW, mBlurH, mBlurW, mBlurH);
        GLES20.glUseProgram(mBlur2dProgram);
        GLES20.glUniform2f(u2dFboSize, mBlurW, mBlurH);
        GLES20.glUniform2f(u2dOffsetPx, offsetX, offsetY);
        GLES20.glUniform2f(u2dClampMin, mBlurClampMinX, mBlurClampMinY);
        GLES20.glUniform2f(u2dClampMax, mBlurClampMaxX, mBlurClampMaxY);
        bindQuadAttributes(mBlur2dProgram);
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, srcTexture);
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4);
    }

    /**
     * Sets a viewport that is guaranteed to be a non-empty sub-rect of the
     * current framebuffer: a zero/oversized viewport silently kills a pass.
     */
    private void setViewportClamped(int x, int y, int width, int height, int maxW, int maxH) {
        maxW = Math.max(1, maxW);
        maxH = Math.max(1, maxH);
        x = Math.max(0, Math.min(x, maxW - 1));
        y = Math.max(0, Math.min(y, maxH - 1));
        width = Math.max(1, Math.min(width, maxW - x));
        height = Math.max(1, Math.min(height, maxH - y));
        GLES30.glViewport(x, y, width, height);
    }

    private void bindQuadAttributes(int program) {
        int pos = GLES20.glGetAttribLocation(program, "vPosition");
        int tex = GLES20.glGetAttribLocation(program, "vTexCoord");
        if (pos >= 0) {
            GLES20.glEnableVertexAttribArray(pos);
            GLES20.glVertexAttribPointer(pos, 2, GLES20.GL_FLOAT, false, 4 * 2, pVertex);
        }
        if (tex >= 0) {
            GLES20.glEnableVertexAttribArray(tex);
            GLES20.glVertexAttribPointer(tex, 2, GLES20.GL_FLOAT, false, 4 * 2, pTexCoord);
        }
    }

    private int uTexRotateMatrix;
    private int vPosition;
    private int vTexCoord;
    private int enablePeak;
    private int mirror;
    private int resolution;

    // HAL preview color correction for QUAD CFA modes (all four phases):
    // the HAL demosaics quad streams as Bayer, leaving a phase-dependent cast.
    private volatile boolean mQuadFixEnabled;
    private volatile float[] mQuadFixMatrix = new float[]{1, 0, 0, 0, 1, 0, 0, 0, 1};
    private int uQuadFixEnabled;
    private int uQuadFix;

    // Meitu-style RAW viewfinder: zero-copy AHardwareBuffer -> EGLImage texture,
    // GPU unpack + 2x2 quad reduction + Bayer demosaic at display resolution.
    static {
        try { System.loadLibrary("ncnnMl"); } catch (Throwable ignored) {}
    }
    private native int nativeTextureFromHardwareBuffer(android.hardware.HardwareBuffer hb, int existingTex);
    private native void nativeClearRawHwImportCache();
    private volatile boolean mRawHwEnabled;
    private volatile int mRawHwPhase;
    private volatile int mRawHwBin = 2; // 1 native Bayer, 2 quad 2x2
    private volatile float mRawHwZoomFrac = 1f; // centre-crop fraction from digital zoom
    private float mHwCropFracX = 1f, mHwCropFracY = 1f; // per-frame, GL thread
    private int mRawHwFailCount;
    private boolean mRawHwFailNotified;
    private volatile float mRawHwBlack = 64f;
    private volatile float mRawHwWhite = 1023f;
    private volatile float[] mRawHwWB = new float[]{1f, 1f, 1f};
    private volatile float[] mRawHwNeutral = new float[]{1f, 1f, 1f}; // peaking luma only
    private float mRawHwRenderScale = 1f; // fused FBO scale vs sharp rect (governor-adapted)
    private float mRawHwUserScaleMax = 1f; // user ceiling from General settings slider
    private volatile float mRawHwIsoScaleMax = 1f; // ISO ceiling (finder is noise-limited at high ISO)
    private int mFusedProgram;
    private int mFusedFmt = -1;
    private int mFusedFailCount;
    private int mFusedDisabledFmt = -1;
    // Linear analysis (exposure curve) + adaptive render scale.
    public interface LinearFrameCallback {
        /** Buffers are renderer-owned and reused; copy if retaining asynchronously.
         *  maxpool may be null until the first max-pooled frame lands. */
        void onLinearFrame(short[] halfRgba, short[] maxpoolRgba, int width, int height);
    }
    private volatile LinearFrameCallback mLinearCallback;
    private int mFusedLinearProgram;
    private int mFusedLinearFmt = -1;
    private int mFusedLinearMaxProgram;
    private int mFusedLinearMaxFmt = -1;
    private int mLinearFbo, mLinearTex;
    private int mLinearMaxFbo, mLinearMaxTex;
    private short[] mLinearMaxBuffer;
    private java.nio.ByteBuffer mLinearMaxByteBuffer;
    private short[] mLinearMaxLatest;
    private short[] mLinearBuffer;
    private int[] mLinearPbos;
    private long[] mLinearFences;
    private boolean[] mLinearPending;
    private int mLinearNextSlot;
    private long mLastLinearMs;
    private int mRawHwSlowWindows, mRawHwFastWindows;
    private static final int LINEAR_W = 512, LINEAR_H = 384;
    private int uFusedRaw, uFusedRawSize, uFusedTexSize, uFusedPhase, uFusedBin, uFusedBlack, uFusedWhite,
            uFusedCCM, uFusedShading, uFusedShadingOn, uFusedShadingGrid, uFusedRot, uFusedMirror,
            uFusedCropCenter, uFusedCropSize, uFusedOutSize, uFusedNeutral, uFusedPeak;
    // Tone trunk state (fused pass only; legacy two-pass keeps ACES).
    private volatile int mToneModel = 1;
    private volatile float mToneSaturation = 1f, mToneContrast, mToneShadows, mToneHighlights;
    private volatile float mToneBaseContrast, mToneHighlightRange = 1f;
    private volatile float mTonemapX1, mTonemapX2 = 2.125f, mTonemapX3 = -1.333f;
    private volatile float mToneSaturationRed = 1f;
    private volatile float[] mToneMapCoeffs = new float[]{0f, 2.625f, 0.5f, 0f};
    private volatile float mRawHwFocusX = 0.5f, mRawHwFocusY = 0.5f; // pinch focus, sensor UV
    private volatile float mHlClip; // constrained-lite highlight rail, WP units (0 = off)
    private int uFusedHlClip;
    private volatile float mExposureOn;
    private volatile float mAdaptiveWhitePoint = 1f;
    private final float[] mBlackAdj = new float[3]; // ABLC offsets, raw domain
    private int uFusedBlackAdj;
    private int uFusedBlackFloor;
    private volatile float[] mBlackFloor = new float[]{0f, 0f, 0f};
    private int uFusedToneModel, uFusedExposureCurve, uFusedExposureOn, uFusedAdaptiveWP,
            uFusedSaturation, uFusedContrast, uFusedShadows, uFusedHighlights, uFusedBaseContrast, uFusedHighlightRange,
            uFusedTonemapX, uFusedToneMapCoeffs, uFusedSaturationRed,
            uFusedHSVMap, uFusedHsvOn, uFusedPostLut, uFusedLutOn, uFusedPostLutSize, uFusedPostLutTiles;
    private int mCurveTex, mHsvTex, mLutTex, mInvCurveTex;
    private volatile float[] mPendingHsv;
    private volatile int mPendingHsvW, mPendingHsvH;
    private volatile android.graphics.Bitmap mPendingLutBitmap;
    private volatile int mPendingLutTiles;
    private volatile float[] mPendingCurve;
    private volatile float[] mPendingInvCurve;
    private volatile int mLutTiles;
    private volatile float[] mRawHwBlack3 = new float[]{64f, 64f, 64f};
    private volatile float[] mRawHwBlack4 = new float[]{64f, 64f, 64f, 64f};
    private volatile float[] mRawHwCCM = new float[]{1,0,0, 0,1,0, 0,0,1};
    private volatile int mRawHwRotationDeg;
    private volatile android.hardware.HardwareBuffer mPendingHwBuffer;
    private volatile int mPendingHwW, mPendingHwH, mPendingHwFmt = -1;
    private int mRawHwTex;
    private int mRawHwProgram;
    private int mRawHwProgramFmt = -1;
    private int uVfRaw, uVfRawSize, uVfTexSize, uVfPhase, uVfBlack, uVfWhite, uVfWB, uVfRot, uVfMirror, uVfCCM;
    private int uVfShading, uVfShadingOn, uVfShadingGrid;
    private int mBayerFbo, mBayerTex, mBayerW, mBayerH;
    private int mReduceProgram, mReduceFmt = -1;
    private int uRedRaw, uRedRawSize, uRedTexSize, uRedPhase, uRedBlack, uRedWhite, uRedWB, uRedBin, uRedNeutral;
    private int uVfBayer, uVfBayerSize, uVfCropFrac, uVfCropCenterUv;
    private volatile int mHwConfigVersion;
    private int mRenderedConfigVersion = -1;
    private boolean mHwFboValid;
    // LLF pyramid cache key: the pyramid is a pure function of the FBO
    // content (+ LUT via config version, + half-start mode, + base size).
    // Rebuilding it every vsync even when nothing changed wastes GPU in
    // preview (and saturates it while stills process, when draws are
    // driven only by the linear-analysis tone-push loop).
    private int mHwContentVersion;
    private int mLlfBuiltContentVersion = -1;
    private boolean mLlfBuiltHalfStart;
    private boolean mLlfPyramidValid;
    private int mRawHwTexFmt = -1;
    private long mPerfAccumNs;
    private int mPerfCount;
    // Governor frame-interval signal: CPU submission time alone misses
    // GPU/feed-bound slowdowns (quad measured 28ms intervals at ~1ms CPU).
    private long mVfLastDrawNs, mVfIntervalAccumNs;
    private int mVfIntervalCount;
    private double mVfIntervalAvgMs;
    private int mShadingTex;
    private volatile float[] mPendingShading;
    private volatile int mPendingShadingCols, mPendingShadingRows;
    private int mHwFbo, mHwFboTex, mHwFboW, mHwFboH;
    private int mBlitProgram, uBlitTex, uBlitCornerRadius, uBlitSharpOrigin, uBlitResolution,
            uBlitSnapshot, uBlitSnapshotAlpha, uBlitLlfRecon, uBlitLlfG1, uBlitLlfG2, uBlitLlfEps, uBlitLlfOn,
            uBlitLlfPreserve, uBlitLlfChromaCap, uBlitLlfChromaFade,
            uBlitInvCurve, uBlitGainAnchor, uBlitGainMax, uBlitGainOn, uBlitHdrSurface, uBlitAdaptiveWP, uBlitPqScale,
            uBlitLlfG0, uBlitGainG0,
            uBlitDenoiseAmt, uBlitDenoiseSigma;
    private volatile float mLlfEps = 1f / 4096f;
    private volatile float mGainAnchor = 1f;
    private volatile float mPqScale = 203f;
    private volatile float mGainMax;
    private volatile boolean mHdrSurfaceActive;
    private long mLastHdrBlitLogMs;
    private volatile boolean mLlfPreserve;
    private volatile float mLlfChromaCap = 4f;
    private volatile float mLlfChromaFade = 0.02f;
    private volatile float mDenoiseAmt;
    private volatile float mDenoiseSigma = 0.05f;
    private volatile boolean mLlfEnabled;
    private int mLlfTex; // remap LUT texture (RGBA16F)
    private volatile float[] mPendingLlfLut;
    // LLF Tier-B pyramid state (GL thread only). Levels are half-float
    // targets (R16F when color-renderable, else RGBA16F fallback).
    private int mLlfLumaProg, mLlfDownProg, mLlfRemapProg, mLlfExpandProg;
    private int uLlfLumaTex, uLlfLumaMode, uLlfLumaOutSize;
    private boolean mLlfHalfStart;
    private long mLastHwPassNs;
    private int uLlfDownTex, uLlfDownInSize, uLlfDownStage;
    private int uLlfRemapCoarse, uLlfRemapFine, uLlfRemapRecon, uLlfRemapLut, uLlfRemapFineSize;
    private int uLlfExpandSrc, uLlfExpandFine, uLlfExpandCoarseSize;
    private int[] mLlfGTex, mLlfGFbo, mLlfSTex, mLlfSFbo, mLlfReconTexArr, mLlfReconFboArr;
    private int[] mLlfLevelW, mLlfLevelH;
    private int mLlfLevels, mLlfBaseW, mLlfBaseH;
    private int mLlfScratchTex, mLlfScratchFbo;
    private boolean mLlfUseR16F = true;
    private boolean mLlfTargetsBroken;
    private boolean mHwRendered;

    @Override
    public void onSurfaceCreated(GL10 gl, EGLConfig config) {
        // The EGL context is fresh: drop any GL resources from the previous one.
        releaseBlurTargets();
        releaseAnalysisTarget();
        releaseScanTarget();
        mSnapshotTex = 0;
        mSnapshotSmallTex = 0;
        mSnapshotSmallFbo = 0;
        mSnapshotSmallW = 0;
        mSnapshotSmallH = 0;
        mSnapshotValid = false;

        initTex();
        mSTexture = new SurfaceTexture(hTex[0]);
        mSTexture.setOnFrameAvailableListener(this);

        // Program names are context-local; the old ones died with the context.
        mSharpProgram = 0;
        mRawHwTex = 0;
        mShadingTex = 0;
        mHwFbo = 0; mHwFboTex = 0; mHwFboW = 0; mHwFboH = 0; mBlitProgram = 0;
        mBayerFbo = 0; mBayerTex = 0; mBayerW = 0; mBayerH = 0; mReduceProgram = 0; mReduceFmt = -1;
        mHwFboValid = false; mRenderedConfigVersion = -1; mRawHwTexFmt = -1;
        mLlfPyramidValid = false; mLlfBuiltContentVersion = -1;
        mRawHwProgram = 0;
        mRawHwProgramFmt = -1;
        mFusedProgram = 0; mFusedFmt = -1; mFusedFailCount = 0; mFusedDisabledFmt = -1;
        mFusedLinearProgram = 0; mFusedLinearFmt = -1; mLinearFbo = 0; mLinearTex = 0;
        mFusedLinearMaxProgram = 0; mFusedLinearMaxFmt = -1; mLinearMaxFbo = 0; mLinearMaxTex = 0;
        mLinearMaxLatest = null;
        mLinearPbos = null; mLinearFences = null; mLinearPending = null; mLinearNextSlot = 0;
        mCurveTex = 0; mHsvTex = 0; mLutTex = 0; mPendingHsv = null;
        mPendingLutBitmap = null; mPendingCurve = null; mExposureOn = 0;
        mInvCurveTex = 0; mPendingInvCurve = null;
        mBlurOesProgram = 0;
        mBlur2dProgram = 0;
        mPanelBlurProgram = 0;
        mEdgeBlurProgram = 0;
        mAnalysisProgram = 0;
        mLlfLumaProg = 0; mLlfDownProg = 0; mLlfRemapProg = 0; mLlfExpandProg = 0;
        mLlfTex = 0; mUploadedLlfLut = null; mPendingLlfLut = null;
        mLlfGTex = null; mLlfGFbo = null; mLlfSTex = null; mLlfSFbo = null;
        mLlfReconTexArr = null; mLlfReconFboArr = null;
        mLlfLevelW = null; mLlfLevelH = null; mLlfLevels = 0; mLlfBaseW = 0; mLlfBaseH = 0;
        mLlfScratchTex = 0; mLlfScratchFbo = 0; mLlfTargetsBroken = false;
        mProgramRetryCountdown = PROGRAM_RETRY_FRAMES;
        ensureGlPrograms();

        mGLInit = true;
        mView.fireOnSurfaceTextureAvailable(mSTexture, 0, 0);
    }

    /**
     * Builds every program that is still missing. Called when the EGL context
     * is created and occasionally retried from the render loop, so a program
     * that failed to build (transient allocation failure, unreadable asset)
     * cannot permanently disable the blur pipeline.
     */
    private void ensureGlPrograms() {
        if (mSharpProgram == 0) {
            String vss_default = loadAsset("shaders/preview/main_vs.glsl");
            String fss_default = loadAsset("shaders/preview/main_fs.glsl");
            mSharpProgram = loadShader(vss_default, fss_default);
            if (mSharpProgram != 0) {
                GLES20.glUseProgram(mSharpProgram);
                uTexRotateMatrix = GLES20.glGetUniformLocation(mSharpProgram, "uTexRotateMatrix");
                GLES20.glUniformMatrix4fv(uTexRotateMatrix, 1, false, mTexRotateMatrix, 0);
                vPosition = GLES20.glGetAttribLocation(mSharpProgram, "vPosition");
                vTexCoord = GLES20.glGetAttribLocation(mSharpProgram, "vTexCoord");
                enablePeak = GLES20.glGetUniformLocation(mSharpProgram, "enablePeak");
                mirror = GLES20.glGetUniformLocation(mSharpProgram, "mirror");
                resolution = GLES20.glGetUniformLocation(mSharpProgram, "resolution");
                uCornerRadius = GLES20.glGetUniformLocation(mSharpProgram, "uCornerRadius");
                uSharpOrigin = GLES20.glGetUniformLocation(mSharpProgram, "uSharpOrigin");
                uSnapshotAlpha = GLES20.glGetUniformLocation(mSharpProgram, "uSnapshotAlpha");
                uSnapshotSampler = GLES20.glGetUniformLocation(mSharpProgram, "sSnapshot");
                uQuadFixEnabled = GLES20.glGetUniformLocation(mSharpProgram, "uQuadFixEnabled");
                uQuadFix = GLES20.glGetUniformLocation(mSharpProgram, "uQuadFix");
                uSharpHdrSurface = GLES20.glGetUniformLocation(mSharpProgram, "uHdrSurface");
                uSharpPqScale = GLES20.glGetUniformLocation(mSharpProgram, "uPqScale");
                // The snapshot sampler must live on its own texture unit: two
                // sampler types sharing a unit makes the driver reject the draw
                // (the sharp pass would silently stop rendering, leaving only
                // the blurred backdrop on screen).
                GLES20.glUniform1i(uSnapshotSampler, 1);
                GLES20.glVertexAttribPointer(vPosition, 2, GLES20.GL_FLOAT, false, 4 * 2, pVertex);
                GLES20.glVertexAttribPointer(vTexCoord, 2, GLES20.GL_FLOAT, false, 4 * 2, pTexCoord);
                GLES20.glEnableVertexAttribArray(vPosition);
                GLES20.glEnableVertexAttribArray(vTexCoord);
                GLES20.glUniform2f(resolution, mViewW, mViewH);
            }
        }

        // Panel blur programs share the preview vertex shader so their texture
        // coordinates line up with the sharp pass (including rotation/mirror).
        if (mBlurOesProgram == 0 || mBlur2dProgram == 0 || mPanelBlurProgram == 0) {
            String vss_quad = loadAsset("shaders/preview/quad_vs.glsl");
            if (mBlurOesProgram == 0) {
                mBlurOesProgram = loadShader(vss_quad, loadAsset("shaders/preview/blur_oes_fs.glsl"));
                if (mBlurOesProgram != 0) {
                    uOesViewSize = GLES20.glGetUniformLocation(mBlurOesProgram, "uViewSize");
                    uOesFboSize = GLES20.glGetUniformLocation(mBlurOesProgram, "uFboSize");
                    uOesOffsetPx = GLES20.glGetUniformLocation(mBlurOesProgram, "uOffsetPx");
                    uOesSharpOrigin = GLES20.glGetUniformLocation(mBlurOesProgram, "uSharpOrigin");
                    uOesSharpSize = GLES20.glGetUniformLocation(mBlurOesProgram, "uSharpSize");
                    uOesCos = GLES20.glGetUniformLocation(mBlurOesProgram, "uCos");
                    uOesSin = GLES20.glGetUniformLocation(mBlurOesProgram, "uSin");
                    uOesMirror = GLES20.glGetUniformLocation(mBlurOesProgram, "mirror");
                }
            }
            if (mBlur2dProgram == 0) {
                mBlur2dProgram = loadShader(vss_quad, loadAsset("shaders/preview/blur2d_fs.glsl"));
                if (mBlur2dProgram != 0) {
                    u2dFboSize = GLES20.glGetUniformLocation(mBlur2dProgram, "uFboSize");
                    u2dOffsetPx = GLES20.glGetUniformLocation(mBlur2dProgram, "uOffsetPx");
                    u2dClampMin = GLES20.glGetUniformLocation(mBlur2dProgram, "uClampMin");
                    u2dClampMax = GLES20.glGetUniformLocation(mBlur2dProgram, "uClampMax");
                }
            }
            if (mPanelBlurProgram == 0) {
                mPanelBlurProgram = loadShader(vss_quad, loadAsset("shaders/preview/panel_blur_fs.glsl"));
                if (mPanelBlurProgram != 0) {
                    uPanelViewSize = GLES20.glGetUniformLocation(mPanelBlurProgram, "uViewSize");
                    uPanelSampleMin = GLES20.glGetUniformLocation(mPanelBlurProgram, "uSampleMin");
                    uPanelSampleMax = GLES20.glGetUniformLocation(mPanelBlurProgram, "uSampleMax");
                    uPanelCenter = GLES20.glGetUniformLocation(mPanelBlurProgram, "uCenter");
                    uPanelHalfSize = GLES20.glGetUniformLocation(mPanelBlurProgram, "uHalfSize");
                    uPanelAngle = GLES20.glGetUniformLocation(mPanelBlurProgram, "uAngle");
                    uPanelRadius = GLES20.glGetUniformLocation(mPanelBlurProgram, "uRadius");
                    uPanelAlpha = GLES20.glGetUniformLocation(mPanelBlurProgram, "uAlpha");
                    uPanelPillTop = GLES20.glGetUniformLocation(mPanelBlurProgram, "uPillTop");
                    uPanelDomeHeight = GLES20.glGetUniformLocation(mPanelBlurProgram, "uDomeHeight");
                    uPanelShoulderRadius = GLES20.glGetUniformLocation(mPanelBlurProgram, "uShoulderRadius");
                    uPanelHdrSurface = GLES20.glGetUniformLocation(mPanelBlurProgram, "uHdrSurface");
                    uPanelPqScale = GLES20.glGetUniformLocation(mPanelBlurProgram, "uPqScale");
                    uPanelRim = GLES20.glGetUniformLocation(mPanelBlurProgram, "uRim");
                    uPanelShadow = GLES20.glGetUniformLocation(mPanelBlurProgram, "uShadow");
                    uPanelScrim = GLES20.glGetUniformLocation(mPanelBlurProgram, "uScrim");
                }
            }
        }

        if (mEdgeBlurProgram == 0) {
            String fss_edge = loadAsset("shaders/preview/edge_blur_fs.glsl");
            mEdgeBlurProgram = loadShader(loadAsset("shaders/preview/quad_vs.glsl"), fss_edge);
            if (mEdgeBlurProgram != 0) {
                uEdgeViewSize = GLES20.glGetUniformLocation(mEdgeBlurProgram, "uViewSize");
                uEdgeSharpOrigin = GLES20.glGetUniformLocation(mEdgeBlurProgram, "uSharpOrigin");
                uEdgeSharpSize = GLES20.glGetUniformLocation(mEdgeBlurProgram, "uSharpSize");
                uEdgeCornerRadius = GLES20.glGetUniformLocation(mEdgeBlurProgram, "uCornerRadius");
                uEdgeScrimColor = GLES20.glGetUniformLocation(mEdgeBlurProgram, "uScrimColor");
                uEdgeScrimAlpha = GLES20.glGetUniformLocation(mEdgeBlurProgram, "uScrimAlpha");
                uEdgeHdrSurface = GLES20.glGetUniformLocation(mEdgeBlurProgram, "uHdrSurface");
                uEdgePqScale = GLES20.glGetUniformLocation(mEdgeBlurProgram, "uPqScale");
                uEdgeIllum = GLES20.glGetUniformLocation(mEdgeBlurProgram, "uIllum");
                // Pure-black surround tint: at 100% opacity the bands are
                // entirely black (panel glass keeps its own scrims).
                mEdgeScrimR = 0f;
                mEdgeScrimG = 0f;
                mEdgeScrimB = 0f;
                mEdgeBlurRadiusPx = mView.getResources().getDimension(R.dimen.cam_panel_blur_radius);
            }
        }

        if (mAnalysisProgram == 0) {
            mAnalysisProgram = loadShader(loadAsset("shaders/preview/main_vs.glsl"),
                    loadAsset("shaders/preview/analysis_fs.glsl"));
            if (mAnalysisProgram != 0) {
                uAnalysisTexRotateMatrix =
                        GLES20.glGetUniformLocation(mAnalysisProgram, "uTexRotateMatrix");
                uAnalysisMirror = GLES20.glGetUniformLocation(mAnalysisProgram, "mirror");
            }
        }
    }

    public void onSurfaceChanged(GL10 unused, int width, int height) {
        mViewW = Math.max(1, width);
        mViewH = Math.max(1, height);
        GLES30.glViewport(0, 0, width, height);
        // Blur targets are sized from the surface; let them be recreated lazily.
        releaseBlurTargets();
        // The snapshot texture holds the sharp rect and is sampled relative to
        // the current rect, so a surface resize does not invalidate it.
    }

    private boolean ensureBlurTargets() {
        int w = Math.max(1, Math.round(mViewW * BLUR_SCALE));
        int h = Math.max(1, Math.round(mViewH * BLUR_SCALE));
        if (mBlurTexA != 0 && w == mBlurW && h == mBlurH) {
            return true;
        }
        releaseBlurTargets();
        mBlurW = w;
        mBlurH = h;
        mBlurTexA = createBlurTexture(w, h);
        mBlurTexB = createBlurTexture(w, h);
        mFboA = createBlurFramebuffer(mBlurTexA);
        mFboB = createBlurFramebuffer(mBlurTexB);
        if (mBlurTexA == 0 || mBlurTexB == 0 || mFboA == 0 || mFboB == 0) {
            releaseBlurTargets();
            return false;
        }
        return true;
    }

    private int createBlurTexture(int width, int height) {
        int[] tex = new int[1];
        GLES20.glGenTextures(1, tex, 0);
        if (tex[0] == 0) {
            return 0;
        }
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, tex[0]);
        GLES20.glTexImage2D(GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGBA, width, height, 0,
                GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, null);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR);
        return tex[0];
    }

    private int createBlurFramebuffer(int texture) {
        int[] fbo = new int[1];
        GLES30.glGenFramebuffers(1, fbo, 0);
        if (fbo[0] == 0) {
            return 0;
        }
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, fbo[0]);
        GLES30.glFramebufferTexture2D(GLES30.GL_FRAMEBUFFER, GLES30.GL_COLOR_ATTACHMENT0,
                GLES20.GL_TEXTURE_2D, texture, 0);
        boolean complete = GLES30.glCheckFramebufferStatus(GLES30.GL_FRAMEBUFFER)
                == GLES30.GL_FRAMEBUFFER_COMPLETE;
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0);
        if (!complete) {
            GLES30.glDeleteFramebuffers(1, fbo, 0);
            return 0;
        }
        return fbo[0];
    }

    private void releaseBlurTargets() {
        if (mFboA != 0 || mFboB != 0) {
            int[] fbos = new int[]{mFboA, mFboB};
            GLES30.glDeleteFramebuffers(2, fbos, 0);
            mFboA = 0;
            mFboB = 0;
        }
        if (mBlurTexA != 0 || mBlurTexB != 0) {
            int[] texs = new int[]{mBlurTexA, mBlurTexB};
            GLES20.glDeleteTextures(2, texs, 0);
            mBlurTexA = 0;
            mBlurTexB = 0;
        }
        mBlurW = 0;
        mBlurH = 0;
    }

    private boolean ensureAnalysisTarget() {
        if (mAnalysisFbo != 0 && mAnalysisTex != 0) {
            return true;
        }
        releaseAnalysisTarget();
        mAnalysisTex = createBlurTexture(ANALYSIS_WIDTH, ANALYSIS_HEIGHT);
        mAnalysisFbo = createBlurFramebuffer(mAnalysisTex);
        if (mAnalysisTex == 0 || mAnalysisFbo == 0) {
            releaseAnalysisTarget();
            return false;
        }
        return true;
    }

    private void releaseAnalysisTarget() {
        if (mAnalysisFbo != 0) {
            int[] fbo = new int[]{mAnalysisFbo};
            GLES30.glDeleteFramebuffers(1, fbo, 0);
            mAnalysisFbo = 0;
        }
        if (mAnalysisTex != 0) {
            int[] tex = new int[]{mAnalysisTex};
            GLES20.glDeleteTextures(1, tex, 0);
            mAnalysisTex = 0;
        }
        mAnalysisBuffer = null;
    }

    /**
     * Renders the camera texture into the analysis target and reads it back.
     * Mirrors the sharp pass's rotation/mirror so the scope's columns match the
     * displayed image, but applies no focus peaking. GL thread only.
     */
    private void runAnalysisPass() {
        AnalysisCallback callback = mPendingAnalysis;
        mPendingAnalysis = null;
        if (callback == null || mAnalysisProgram == 0 || !ensureAnalysisTarget()) {
            return;
        }
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, mAnalysisFbo);
        GLES30.glViewport(0, 0, ANALYSIS_WIDTH, ANALYSIS_HEIGHT);
        GLES20.glDisable(GLES20.GL_BLEND);
        if (mHwRendered && mHwFboTex != 0 && ensureBlitProgram()) {
            // RAW VF: scopes sample the already-oriented HW frame (blit flip
            // matches the presentation path), not the idle HAL texture.
            GLES20.glUseProgram(mBlitProgram);
            GLES20.glUniform1i(uBlitTex, 0);
            GLES20.glUniform1f(uBlitCornerRadius, 0f);
            // Program uniforms persist across draws: keep LLF/snapshot
            // crossfade out of the scope sample.
            GLES20.glUniform1f(uBlitLlfOn, 0f);
            GLES20.glUniform1f(uBlitDenoiseAmt, 0f);
            GLES20.glUniform1f(uBlitSnapshotAlpha, 0f);
            GLES20.glUniform1f(uBlitHdrSurface, 0f);
            bindQuadAttributes(mBlitProgram);
            GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, mHwFboTex);
        } else {
            GLES20.glUseProgram(mAnalysisProgram);
            GLES20.glUniformMatrix4fv(uAnalysisTexRotateMatrix, 1, false, mTexRotateMatrix, 0);
            GLES20.glUniform1i(uAnalysisMirror, mMirrorPreview ? 1 : 0);
            bindQuadAttributes(mAnalysisProgram);
            GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
            GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, hTex[0]);
        }
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4);

        int bytes = ANALYSIS_WIDTH * ANALYSIS_HEIGHT * 4;
        if (mAnalysisBuffer == null || mAnalysisBuffer.capacity() < bytes) {
            mAnalysisBuffer = ByteBuffer.allocateDirect(bytes).order(ByteOrder.nativeOrder());
        }
        mAnalysisBuffer.position(0);
        GLES20.glPixelStorei(GLES20.GL_PACK_ALIGNMENT, 1);
        GLES20.glReadPixels(0, 0, ANALYSIS_WIDTH, ANALYSIS_HEIGHT,
                GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, mAnalysisBuffer);

        byte[] copy = new byte[bytes];
        mAnalysisBuffer.position(0);
        mAnalysisBuffer.get(copy);

        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0);
        GLES30.glViewport(0, 0, mViewW, mViewH);
        callback.onAnalysisFrame(copy, ANALYSIS_WIDTH, ANALYSIS_HEIGHT);
    }

    /** Scan-mode frame readback: the oriented preview at scan resolution (GL thread). */
    private void runScanPass() {
        ScanCallback callback = mPendingScan;
        mPendingScan = null;
        if (callback == null) return;
        int sw = Math.max(1, mLastSharpW), sh = Math.max(1, mLastSharpH);
        int w = 1280;
        int h = Math.max(480, Math.min(1280, Math.round(1280f * sh / sw)));
        if (!ensureScanTarget(w, h)) return;
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, mScanFbo);
        GLES30.glViewport(0, 0, w, h);
        GLES20.glDisable(GLES20.GL_BLEND);
        if (mHwRendered && mHwFboTex != 0 && ensureBlitProgram()) {
            GLES20.glUseProgram(mBlitProgram);
            GLES20.glUniform1i(uBlitTex, 0);
            GLES20.glUniform1f(uBlitCornerRadius, 0f);
            GLES20.glUniform1f(uBlitLlfOn, 0f);
            GLES20.glUniform1f(uBlitDenoiseAmt, 0f);
            GLES20.glUniform1f(uBlitSnapshotAlpha, 0f);
            GLES20.glUniform1f(uBlitHdrSurface, 0f);
            bindQuadAttributes(mBlitProgram);
            GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, mHwFboTex);
        } else if (mAnalysisProgram != 0) {
            GLES20.glUseProgram(mAnalysisProgram);
            GLES20.glUniformMatrix4fv(uAnalysisTexRotateMatrix, 1, false, mTexRotateMatrix, 0);
            GLES20.glUniform1i(uAnalysisMirror, mMirrorPreview ? 1 : 0);
            bindQuadAttributes(mAnalysisProgram);
            GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
            GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, hTex[0]);
        } else {
            GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0);
            GLES30.glViewport(0, 0, mViewW, mViewH);
            return;
        }
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4);
        int bytes = w * h * 4;
        if (mScanBuffer == null || mScanBuffer.capacity() < bytes) {
            mScanBuffer = ByteBuffer.allocateDirect(bytes).order(ByteOrder.nativeOrder());
        }
        mScanBuffer.position(0);
        GLES20.glPixelStorei(GLES20.GL_PACK_ALIGNMENT, 1);
        GLES20.glReadPixels(0, 0, w, h, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, mScanBuffer);
        byte[] copy = new byte[bytes];
        mScanBuffer.position(0);
        mScanBuffer.get(copy);
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0);
        GLES30.glViewport(0, 0, mViewW, mViewH);
        callback.onScanFrame(copy, w, h, mLastSharpLeft, mLastSharpBottom,
                mLastSharpW, mLastSharpH, mViewW, mViewH);
    }

    private boolean ensureScanTarget(int w, int h) {
        if (mScanFbo != 0 && mScanTex != 0 && mScanTexW == w && mScanTexH == h) return true;
        releaseScanTarget();
        mScanTex = createBlurTexture(w, h);
        mScanFbo = createBlurFramebuffer(mScanTex);
        if (mScanTex == 0 || mScanFbo == 0) {
            releaseScanTarget();
            return false;
        }
        mScanTexW = w;
        mScanTexH = h;
        return true;
    }

    private void releaseScanTarget() {
        if (mScanFbo != 0) {
            int[] fbo = new int[]{mScanFbo};
            GLES30.glDeleteFramebuffers(1, fbo, 0);
            mScanFbo = 0;
        }
        if (mScanTex != 0) {
            int[] tex = new int[]{mScanTex};
            GLES20.glDeleteTextures(1, tex, 0);
            mScanTex = 0;
        }
        mScanTexW = 0;
        mScanTexH = 0;
        mScanBuffer = null;
    }

    public SurfaceTexture getmSTexture() {
        return mSTexture;
    }

    private void initTex() {
        hTex = new int[1];
        GLES20.glGenTextures(1, hTex, 0);
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, hTex[0]);
        // The camera texture is an OES texture: the parameters must be set on the
        // external target it is bound to. Setting them on GL_TEXTURE_2D left the
        // camera texture on the driver defaults (REPEAT wrap, mipmap min filter),
        // which point-sampled the downscaled preview into aliasing ("static")
        // while the multi-tap blur hid it.
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR);
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR);
    }

    public synchronized void onFrameAvailable(SurfaceTexture st) {
        if (mSettleTracking) {
            if (!mSettleCounter.onFrame()) {
                // Freeze: consume the frame on the GL thread (releasing its
                // buffer back to the camera pipeline) without rendering, so
                // the frozen pre-switch frame stays on screen.
                mView.queueEvent(() -> {
                    try {
                        if (mSettleTracking) {
                            st.updateTexImage();
                            // The latched frame belongs to the incoming
                            // camera; a render during the freeze must use its
                            // transform, not the frozen one's.
                            applyPendingTransform();
                        }
                    } catch (Exception ignored) {
                        // Surface gone mid-transition (e.g. paused): drop it.
                    }
                });
                return;
            }
            // Settled: fall through to live rendering of the newest frame.
            mSettleTracking = false;
            Runnable settled = mSettleListener;
            mSettleListener = null;
            if (settled != null) {
                mView.post(settled);
            }
        }
        mUpdateST = true;
        mView.requestRender();
    }

    private static String GetSupportedVersion() {
        return "#version 300 es";
    }

    /** Reads a shader asset safely; a missing asset must never kill the GL thread. */
    private String loadAsset(String name) {
        try {
            String source = PhotonCamera.getAssetLoader().getString(name);
            if (source != null && !source.isEmpty()) {
                return source;
            }
        } catch (RuntimeException e) {
            // Fall through to the direct AssetManager read below.
        }
        try (java.io.InputStream in = mView.getContext().getAssets().open(name)) {
            java.io.ByteArrayOutputStream out = new java.io.ByteArrayOutputStream();
            byte[] buffer = new byte[8 * 1024];
            int read;
            while ((read = in.read(buffer)) != -1) {
                out.write(buffer, 0, read);
            }
            return out.toString("UTF-8");
        } catch (java.io.IOException e) {
            android.util.Log.e("PhotonShader", "Could not read shader asset " + name);
            return "";
        }
    }

    private static int loadShader(String vss, String fss) {
        if (vss == null || vss.isEmpty() || fss == null || fss.isEmpty()) {
            Log.e("Shader", "Missing shader source, program not created");
            return 0;
        }
        String SupportedVersion = GetSupportedVersion();
        vss = SupportedVersion + "\n #line 1\n" + vss;
        fss = SupportedVersion + "\n #line 1\n" + fss;
        int vshader = GLES20.glCreateShader(GLES20.GL_VERTEX_SHADER);
        GLES20.glShaderSource(vshader, vss);
        GLES20.glCompileShader(vshader);
        int[] compiled = new int[1];
        GLES20.glGetShaderiv(vshader, GLES20.GL_COMPILE_STATUS, compiled, 0);
        if (compiled[0] == 0) {
            android.util.Log.e("PhotonShader",
                    "Could not compile vshader: " + GLES20.glGetShaderInfoLog(vshader));
            GLES20.glDeleteShader(vshader);
            vshader = 0;
        }

        int fshader = GLES20.glCreateShader(GLES20.GL_FRAGMENT_SHADER);
        GLES20.glShaderSource(fshader, fss);
        GLES20.glCompileShader(fshader);
        GLES20.glGetShaderiv(fshader, GLES20.GL_COMPILE_STATUS, compiled, 0);
        if (compiled[0] == 0) {
            android.util.Log.e("PhotonShader",
                    "Could not compile fshader: " + GLES20.glGetShaderInfoLog(fshader));
            GLES20.glDeleteShader(fshader);
            fshader = 0;
        }

        int program = GLES20.glCreateProgram();
        GLES20.glAttachShader(program, vshader);
        GLES20.glAttachShader(program, fshader);
        GLES20.glLinkProgram(program);
        int[] linkStatus = new int[1];
        GLES20.glGetProgramiv(program, GLES20.GL_LINK_STATUS, linkStatus, 0);
        if (vshader != 0) GLES20.glDeleteShader(vshader);
        if (fshader != 0) GLES20.glDeleteShader(fshader);
        if (linkStatus[0] == 0) {
            android.util.Log.e("PhotonShader",
                    "Could not link program: " + GLES20.glGetProgramInfoLog(program));
            GLES20.glDeleteProgram(program);
            return 0;
        }
        return program;
    }

    /** Enables the HAL quad color correction in the sharp preview pass. */
    public void setQuadColorFix(boolean enabled, float[] columnMajorMatrix) {
        mQuadFixEnabled = enabled;
        if (columnMajorMatrix != null && columnMajorMatrix.length >= 9) {
            mQuadFixMatrix = columnMajorMatrix.clone();
        }
    }

    /** Configures the zero-copy RAW viewfinder. binFactor 1 = native Bayer, 2 = quad. */
    public void setRawHwViewfinder(boolean enabled, int phaseByte, float black, float white,
                                   float[] wb, int rotationDeg, int binFactor) {
        if (enabled && !mRawHwEnabled) {
            mRawHwFailCount = 0;
            mRawHwFailNotified = false;
        }
        mRawHwEnabled = enabled;
        mRawHwPhase = phaseByte;
        mRawHwBin = Math.max(1, binFactor);
        mRawHwBlack = black;
        mRawHwWhite = white;
        android.util.Log.i("RawVfWhiteLvl", "white=" + white + " black=" + black + " bin=" + binFactor);
        if (wb != null && wb.length >= 3) mRawHwWB = wb.clone();
        mRawHwRotationDeg = ((rotationDeg % 360) + 360) % 360;
        mHwConfigVersion++;
    }

    /** GL-thread only (via GLPreview queueEvent): destroy cached EGLImage
     *  imports so their AHardwareBuffer refs drop before the RAW reader
     *  closes on session teardown (see HwBufferTex.cpp). */
    public void clearRawHwImportCache() {
        nativeClearRawHwImportCache();
        mRawHwTex = 0;
        mRawHwTexFmt = -1;
        mRawHwEnabled = false;
    }

    /** Neutral point for fused-pass peaking luma (not applied as WB). */
    public void setRawHwWhitePoint(float[] neutral) {
        if (neutral != null && neutral.length >= 3) mRawHwNeutral = neutral.clone();
        mHwConfigVersion++;
    }

    /** Tone trunk coefficients for the fused pass (stills Initial/Modern parity). */
    public void setRawHwTone(int model, float saturation, float contrast, float shadows, float highlights,
                             float baseContrast, float highlightRange,
                             float tonemapX1, float tonemapX2, float tonemapX3,
                             float saturationRed, float toneMix) {
        mToneModel = model;
        mToneSaturation = saturation;
        mToneContrast = contrast;
        mToneShadows = shadows;
        mToneHighlights = highlights;
        mToneBaseContrast = baseContrast;
        mToneHighlightRange = highlightRange;
        mTonemapX1 = tonemapX1;
        mTonemapX2 = tonemapX2;
        mTonemapX3 = tonemapX3;
        mToneSaturationRed = saturationRed;
        mToneMapCoeffs = new float[]{-2f + 2f * toneMix, 3f - 3f * toneMix, toneMix, 0f};
        mHwConfigVersion++;
    }

    /** Live viewfinder-slider trim (effective shadows/highlights, parameter
     *  space); cheaper than a full tone push and applied next frame. */
    public void setRawHwToneAdjust(float effectiveShadows, float highlights) {
        mToneShadows = effectiveShadows;
        mToneHighlights = highlights;
        mHwConfigVersion++;
    }

    /** Constrained-lite highlight rail for the fused RAW pass (0 = off). */
    public void setRawHwHighlightInpaint(float hlClipThreshold) {
        mHlClip = hlClipThreshold;
        mHwConfigVersion++;
    }

    /** Pinch-focus point (sensor UV) for the zoom crop centre. */
    public void setRawHwFocus(float focusX, float focusY) {
        mRawHwFocusX = Math.max(0f, Math.min(1f, focusX));
        mRawHwFocusY = Math.max(0f, Math.min(1f, focusY));
        mHwConfigVersion++;
    }

    /** DCP hue/saturation map (RGB float texels); uploaded on the GL thread. */
    public void setRawHwHsv(float[] rgb, int w, int h) {
        if (rgb == null || w <= 0 || h <= 0 || rgb.length < w * h * 3) return;
        mPendingHsv = rgb;
        mPendingHsvW = w;
        mPendingHsvH = h;
        mHwConfigVersion++;
    }

    /** Tiled CLUT bitmap (ownership transfers; recycled after GL upload). */
    public void setRawHwPostLut(android.graphics.Bitmap bmp, int tiles) {
        android.graphics.Bitmap old = mPendingLutBitmap;
        if (old != null && old != bmp && !old.isRecycled()) old.recycle();
        mPendingLutBitmap = bmp;
        mPendingLutTiles = tiles;
        mHwConfigVersion++;
    }

    /** Exposure-curve LUT (1024 samples, 0..1) + adaptive white point. */
    public void setRawHwExposureCurve(float[] curve1024, float adaptiveWhitePoint, float[] blackAdjRaw) {
        if (curve1024 == null || curve1024.length < 1024) return;
        mPendingCurve = curve1024;
        mAdaptiveWhitePoint = Math.max(1e-4f, adaptiveWhitePoint);
        if (blackAdjRaw != null && blackAdjRaw.length >= 3) {
            // Math.max propagates NaN: a non-finite offset would black the
            // fused shader (col - NaN). Drop to 0 instead.
            for (int c = 0; c < 3; c++) {
                float b = blackAdjRaw[c];
                mBlackAdj[c] = Float.isFinite(b) ? Math.max(0f, b) : 0f;
            }
        }
        mExposureOn = 1f;
        mHwConfigVersion++;
    }

    /** Inverse exposure-curve LUT for the Ultra HDR preview gain estimate. */
    public void setRawHwInvCurve(float[] inv1024) {
        if (inv1024 == null || inv1024.length < 1024) return;
        mPendingInvCurve = inv1024;
    }

    /** Ultra HDR preview gain parameters (anchor scale + max gain in EV). */
    public void setRawHwGainParams(float anchor, float maxGain) {
        mGainAnchor = Math.max(0.05f, Math.min(20f, anchor));
        mGainMax = Math.max(0f, Math.min(3f, maxGain));
    }

    /** True when the window surface was created as extended-range HDR. */
    public void setRawHwHdrSurfaceActive(boolean active) {
        mHdrSurfaceActive = active;
    }

    /** PQ encode scale (203 nits / display HDR/SDR ratio) for the blit. */
    public void setRawHwPqScale(float scale) {
        mPqScale = Math.max(1f, scale);
    }

    /** LLF remap LUT (512x24 floats) + enable flag for the Tier-B pyramid. */
    /** Shadow denoise-lite strength/sigma (0 = off). */
    public void setRawHwDenoise(float amt, float sigma) {
        mDenoiseAmt = Math.max(0f, Math.min(1f, amt));
        mDenoiseSigma = Math.max(0.005f, Math.min(0.3f, sigma));
    }

    /** LLF gain epsilon (noise-adaptive; guards near-black gain spikes). */
    public void setRawHwLlfEps(float eps) {
        mLlfEps = Math.max(1f / 4096f, Math.min(0.015f, eps));
    }

    /** LLF color-protection transfer (mirrors stills mode; see RawVfToneSettings). */
    public void setRawHwLlfMode(boolean preserveLuma, float chromaGainCap, float chromaFadeLuma) {
        mLlfPreserve = preserveLuma;
        mLlfChromaCap = Math.max(1f, Math.min(8f, chromaGainCap));
        mLlfChromaFade = Math.max(0.001f, Math.min(0.1f, chromaFadeLuma));
    }

    /** Stills-ABLC residual black floor (raw domain, per channel). */
    public void setRawHwBlackFloor(float[] floor3) {
        if (floor3 != null && floor3.length >= 3) {
            mBlackFloor = new float[]{
                    Math.max(0f, floor3[0]), Math.max(0f, floor3[1]), Math.max(0f, floor3[2])};
        }
    }

    public void setRawHwLlf(boolean enabled, float[] lut512x24) {
        mLlfEnabled = enabled;
        if (enabled && lut512x24 != null && lut512x24.length >= 512 * 24
                && !java.util.Arrays.equals(lut512x24, mUploadedLlfLut)
                && !java.util.Arrays.equals(lut512x24, mPendingLlfLut)) {
            mPendingLlfLut = lut512x24;
        }
        mHwConfigVersion++;
    }

    private float[] mUploadedLlfLut;

    private static short floatToHalfBits(float f) {
        int x = Float.floatToRawIntBits(f);
        int sign = (x >>> 16) & 0x8000;
        int exp = ((x >>> 23) & 0xff) - 112;
        int mant = x & 0x7fffff;
        if (exp <= 0) {
            if (exp < -10) return (short) sign;
            mant |= 0x800000;
            return (short) (sign | (mant >>> (14 - exp)));
        }
        if (exp >= 31) return (short) (sign | 0x7c00);
        return (short) (sign | (exp << 10) | (mant >>> 13));
    }

    private void uploadPendingLlf() {
        float[] lut = mPendingLlfLut;
        if (lut == null) return;
        mPendingLlfLut = null;
        if (mLlfTex == 0) {
            int[] tex = new int[1];
            GLES20.glGenTextures(1, tex, 0);
            mLlfTex = tex[0];
        }
        // RGBA16F: half-float LINEAR filtering is core ES3, unlike RGBA32F
        // (needs OES_texture_float_linear, absent on some Mali parts; an
        // incomplete texture would sample black and crush the finder).
        short[] rgba = new short[512 * 24 * 4];
        short one = floatToHalfBits(1f);
        for (int i = 0; i < 512 * 24; i++) {
            short v = floatToHalfBits(lut[i]);
            rgba[i * 4] = v;
            rgba[i * 4 + 1] = v;
            rgba[i * 4 + 2] = v;
            rgba[i * 4 + 3] = one;
        }
        java.nio.ByteBuffer buf = java.nio.ByteBuffer.allocateDirect(rgba.length * 2)
                .order(java.nio.ByteOrder.nativeOrder());
        buf.asShortBuffer().put(rgba);
        buf.position(0);
        GLES20.glActiveTexture(GLES30.GL_TEXTURE3);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, mLlfTex);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);
        GLES30.glTexImage2D(GLES20.GL_TEXTURE_2D, 0, GLES30.GL_RGBA16F, 512, 24, 0,
                GLES20.GL_RGBA, GLES30.GL_HALF_FLOAT, buf);
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        mUploadedLlfLut = lut;
    }

    // ---- LLF Tier-B pyramid ----
    // Optimized stills algorithm: separable binomial downsample (decimate
    // per axis), per-level remap hoisted to one anchor per coarse texel,
    // exact binomial expansion phases. Runs at HwFbo resolution; cost is
    // ~1/3-res-weighted and folds into the adaptive render-scale budget.

    private boolean ensureLlfPrograms() {
        String vs = null;
        if (mLlfLumaProg == 0) {
            if (vs == null) vs = loadAsset("shaders/preview/vfquad_vs.glsl");
            mLlfLumaProg = loadShader(vs, loadAsset("shaders/preview/llf_luma_fs.glsl"));
            if (mLlfLumaProg != 0) {
                uLlfLumaTex = GLES20.glGetUniformLocation(mLlfLumaProg, "uTex");
                uLlfLumaMode = GLES20.glGetUniformLocation(mLlfLumaProg, "uMode");
                uLlfLumaOutSize = GLES20.glGetUniformLocation(mLlfLumaProg, "uOutSize");
            }
        }
        if (mLlfDownProg == 0) {
            if (vs == null) vs = loadAsset("shaders/preview/vfquad_vs.glsl");
            mLlfDownProg = loadShader(vs, loadAsset("shaders/preview/llf_down_fs.glsl"));
            if (mLlfDownProg != 0) {
                uLlfDownTex = GLES20.glGetUniformLocation(mLlfDownProg, "uTex");
                uLlfDownInSize = GLES20.glGetUniformLocation(mLlfDownProg, "uInSize");
                uLlfDownStage = GLES20.glGetUniformLocation(mLlfDownProg, "uStage");
            }
        }
        if (mLlfRemapProg == 0) {
            if (vs == null) vs = loadAsset("shaders/preview/vfquad_vs.glsl");
            mLlfRemapProg = loadShader(vs, loadAsset("shaders/preview/llf_remap_fs.glsl"));
            if (mLlfRemapProg != 0) {
                uLlfRemapCoarse = GLES20.glGetUniformLocation(mLlfRemapProg, "uCoarse");
                uLlfRemapFine = GLES20.glGetUniformLocation(mLlfRemapProg, "uFine");
                uLlfRemapRecon = GLES20.glGetUniformLocation(mLlfRemapProg, "uRecon");
                uLlfRemapLut = GLES20.glGetUniformLocation(mLlfRemapProg, "uLut");
                uLlfRemapFineSize = GLES20.glGetUniformLocation(mLlfRemapProg, "uFineSize");
            }
        }
        if (mLlfExpandProg == 0) {
            if (vs == null) vs = loadAsset("shaders/preview/vfquad_vs.glsl");
            mLlfExpandProg = loadShader(vs, loadAsset("shaders/preview/llf_expand_fs.glsl"));
            if (mLlfExpandProg != 0) {
                uLlfExpandSrc = GLES20.glGetUniformLocation(mLlfExpandProg, "uSrc");
                uLlfExpandFine = GLES20.glGetUniformLocation(mLlfExpandProg, "uFine");
                uLlfExpandCoarseSize = GLES20.glGetUniformLocation(mLlfExpandProg, "uCoarseSize");
            }
        }
        return mLlfLumaProg != 0 && mLlfDownProg != 0 && mLlfRemapProg != 0 && mLlfExpandProg != 0;
    }

    private int llfInternalFormat() {
        return mLlfUseR16F ? GLES30.GL_R16F : GLES30.GL_RGBA16F;
    }

    private int createLlfTexture(int w, int h) {
        int[] tex = new int[1];
        GLES20.glGenTextures(1, tex, 0);
        if (tex[0] == 0) return 0;
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, tex[0]);
        GLES20.glTexImage2D(GLES20.GL_TEXTURE_2D, 0, llfInternalFormat(), w, h, 0,
                mLlfUseR16F ? GLES30.GL_RED : GLES20.GL_RGBA, GLES30.GL_HALF_FLOAT, null);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);
        // LINEAR: texelFetch passes ignore filtering; the level-0 recon is
        // sampled with texture() in blit (smooth gain map, and required for
        // the half-res pyramid start). No mipmaps generated/used.
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR);
        return tex[0];
    }

    private static void deleteTexFbos(int[] texs, int[] fbos) {
        if (texs != null) {
            for (int t : texs) if (t != 0) GLES20.glDeleteTextures(1, new int[]{t}, 0);
        }
        if (fbos != null) {
            for (int f : fbos) if (f != 0) GLES30.glDeleteFramebuffers(1, new int[]{f}, 0);
        }
    }

    private void releaseLlfTargets() {
        deleteTexFbos(mLlfGTex, mLlfGFbo);
        deleteTexFbos(mLlfSTex, mLlfSFbo);
        deleteTexFbos(mLlfReconTexArr, mLlfReconFboArr);
        mLlfGTex = null; mLlfGFbo = null; mLlfSTex = null; mLlfSFbo = null;
        mLlfReconTexArr = null; mLlfReconFboArr = null;
        if (mLlfScratchTex != 0) { GLES20.glDeleteTextures(1, new int[]{mLlfScratchTex}, 0); mLlfScratchTex = 0; }
        if (mLlfScratchFbo != 0) { GLES30.glDeleteFramebuffers(1, new int[]{mLlfScratchFbo}, 0); mLlfScratchFbo = 0; }
        mLlfLevels = 0; mLlfBaseW = 0; mLlfBaseH = 0;
    }

    private boolean ensureLlfTargets(int w, int h) {
        if (mLlfLevels > 0 && mLlfBaseW == w && mLlfBaseH == h) return true;
        if (mLlfTargetsBroken && mLlfBaseW == w && mLlfBaseH == h) return false;
        releaseLlfTargets();
        // Level sizes: halve (ceil) until <=24px or 8 levels.
        int[] ws = new int[8], hs = new int[8];
        int n = 0;
        int cw = Math.max(1, w), ch = Math.max(1, h);
        while (true) {
            ws[n] = cw; hs[n] = ch; n++;
            if (n >= 8 || Math.max(cw, ch) <= 24) break;
            int nw = Math.max(1, (cw + 1) / 2), nh = Math.max(1, (ch + 1) / 2);
            if (nw == cw && nh == ch) break;
            cw = nw; ch = nh;
        }
        for (int attempt = 0; attempt < 2; attempt++) {
            mLlfLevelW = ws; mLlfLevelH = hs; mLlfLevels = n;
            mLlfBaseW = w; mLlfBaseH = h;
            mLlfGTex = new int[n]; mLlfGFbo = new int[n];
            mLlfSTex = new int[n]; mLlfSFbo = new int[n];
            mLlfReconTexArr = new int[n]; mLlfReconFboArr = new int[n];
            boolean ok = true;
            for (int i = 0; i < n && ok; i++) {
                mLlfGTex[i] = createLlfTexture(ws[i], hs[i]);
                mLlfGFbo[i] = mLlfGTex[i] != 0 ? createBlurFramebuffer(mLlfGTex[i]) : 0;
                mLlfReconTexArr[i] = createLlfTexture(ws[i], hs[i]);
                mLlfReconFboArr[i] = mLlfReconTexArr[i] != 0 ? createBlurFramebuffer(mLlfReconTexArr[i]) : 0;
                if (mLlfGFbo[i] == 0 || mLlfReconFboArr[i] == 0) ok = false;
                if (ok && i >= 1) {
                    mLlfSTex[i] = createLlfTexture(ws[i], hs[i]);
                    mLlfSFbo[i] = mLlfSTex[i] != 0 ? createBlurFramebuffer(mLlfSTex[i]) : 0;
                    if (mLlfSFbo[i] == 0) ok = false;
                }
            }
            if (ok) {
                int sw = Math.max(1, (ws[0] + 1) / 2);
                mLlfScratchTex = createLlfTexture(sw, hs[0]);
                mLlfScratchFbo = mLlfScratchTex != 0 ? createBlurFramebuffer(mLlfScratchTex) : 0;
                if (mLlfScratchFbo == 0) ok = false;
            }
            if (ok) return true;
            releaseLlfTargets();
            mLlfBaseW = w; mLlfBaseH = h; // remember the failing size
            if (attempt == 0 && mLlfUseR16F) {
                // R16F not color-renderable on this driver: retry RGBA16F.
                mLlfUseR16F = false;
                continue;
            }
            mLlfTargetsBroken = true;
            return false;
        }
        return false;
    }

    private void bindLlfFbo(int fbo, int w, int h) {
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, fbo);
        GLES20.glViewport(0, 0, w, h);
    }

    private void llfBindTex(int unit, int tex) {
        GLES20.glActiveTexture(GLES30.GL_TEXTURE0 + unit);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, tex);
    }

    /** Runs the LLF pyramid over mHwFboTex; result in mLlfReconTexArr[0]. GL thread. */
    private boolean runLlfPyramid() {
        if (mHwFboTex == 0 || mHwFboW <= 0 || mHwFboH <= 0) return false;
        if (!ensureLlfPrograms()) return false;
        // Half-res start (governor pressure lever): pyramid base at HwFbo/2,
        // recon_0 upsampled by blit's texture() sampling. Costs 1/4 of the
        // full-res pyramid; only the finest detail band is lost.
        int bw = mLlfHalfStart ? Math.max(2, (mHwFboW + 1) / 2) : mHwFboW;
        int bh = mLlfHalfStart ? Math.max(2, (mHwFboH + 1) / 2) : mHwFboH;
        if (!ensureLlfTargets(bw, bh)) return false;
        int n = mLlfLevels;
        int last = n - 1;
        GLES20.glDisable(GLES20.GL_BLEND);
        // L0: luma extract HwFbo -> G0 (texel-for-texel correspondence so the
        // blit can sample recon with the same uv as the color texture).
        bindLlfFbo(mLlfGFbo[0], mLlfLevelW[0], mLlfLevelH[0]);
        GLES20.glUseProgram(mLlfLumaProg);
        GLES20.glUniform1i(uLlfLumaTex, 0);
        GLES20.glUniform1i(uLlfLumaMode, mLlfHalfStart ? 2 : 0);
        if (mLlfHalfStart) GLES20.glUniform2f(uLlfLumaOutSize, bw, bh);
        bindQuadAttributes(mLlfLumaProg);
        llfBindTex(0, mHwFboTex);
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4);
        // Gaussian pyramid: separable binomial, decimate per axis.
        for (int i = 1; i < n; i++) {
            int pw = mLlfLevelW[i - 1], ph = mLlfLevelH[i - 1];
            int cw = mLlfLevelW[i], ch = mLlfLevelH[i];
            GLES20.glUseProgram(mLlfDownProg);
            GLES20.glUniform1i(uLlfDownTex, 0);
            GLES20.glUniform1i(uLlfDownStage, 0);
            GLES20.glUniform2i(uLlfDownInSize, pw, ph);
            bindLlfFbo(mLlfScratchFbo, cw, ph);
            bindQuadAttributes(mLlfDownProg);
            llfBindTex(0, mLlfGTex[i - 1]);
            GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4);
            GLES20.glUniform1i(uLlfDownStage, 1);
            GLES20.glUniform2i(uLlfDownInSize, cw, ph);
            bindLlfFbo(mLlfGFbo[i], cw, ch);
            llfBindTex(0, mLlfScratchTex);
            GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4);
        }
        // recon_last = G_last.
        bindLlfFbo(mLlfReconFboArr[last], mLlfLevelW[last], mLlfLevelH[last]);
        GLES20.glUseProgram(mLlfLumaProg);
        GLES20.glUniform1i(uLlfLumaTex, 0);
        GLES20.glUniform1i(uLlfLumaMode, 1);
        bindQuadAttributes(mLlfLumaProg);
        llfBindTex(0, mLlfGTex[last]);
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4);
        // Coarse-to-fine: remap (hoisted) into S, expand into recon_i.
        for (int i = last - 1; i >= 0; i--) {
            int cw = mLlfLevelW[i + 1], ch = mLlfLevelH[i + 1];
            bindLlfFbo(mLlfSFbo[i + 1], cw, ch);
            GLES20.glUseProgram(mLlfRemapProg);
            GLES20.glUniform1i(uLlfRemapCoarse, 0);
            GLES20.glUniform1i(uLlfRemapFine, 1);
            GLES20.glUniform1i(uLlfRemapRecon, 2);
            GLES20.glUniform1i(uLlfRemapLut, 3);
            GLES20.glUniform2i(uLlfRemapFineSize, mLlfLevelW[i], mLlfLevelH[i]);
            bindQuadAttributes(mLlfRemapProg);
            llfBindTex(0, mLlfGTex[i + 1]);
            llfBindTex(1, mLlfGTex[i]);
            llfBindTex(2, mLlfReconTexArr[i + 1]);
            llfBindTex(3, mLlfTex);
            GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4);

            bindLlfFbo(mLlfReconFboArr[i], mLlfLevelW[i], mLlfLevelH[i]);
            GLES20.glUseProgram(mLlfExpandProg);
            GLES20.glUniform1i(uLlfExpandSrc, 0);
            GLES20.glUniform1i(uLlfExpandFine, 1);
            GLES20.glUniform2i(uLlfExpandCoarseSize, cw, ch);
            bindQuadAttributes(mLlfExpandProg);
            llfBindTex(0, mLlfSTex[i + 1]);
            llfBindTex(1, mLlfGTex[i]);
            GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4);
        }
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        return mLlfReconTexArr[0] != 0;
    }

    /** Centre-crop fraction (1/digitalZoom) applied after the aspect crop. */
    public void setRawHwZoomFrac(float frac) {
        mRawHwZoomFrac = Math.max(0.05f, Math.min(1f, frac));
        mHwConfigVersion++;
    }

    /** User render-scale ceiling (General settings slider, 0.4..1.0, default 1.0). */
    public void setRawHwUserScale(float frac) {
        float v = Math.max(0.4f, Math.min(1f, frac));
        if (Math.abs(v - mRawHwUserScaleMax) < 0.001f) return;
        mRawHwUserScaleMax = v;
        applyRawHwScaleCeiling();
    }

    /** Effective render-scale ceiling: user slider intersected with ISO cap. */
    private float rawHwScaleCeiling() {
        return Math.min(mRawHwUserScaleMax, mRawHwIsoScaleMax);
    }

    private void applyRawHwScaleCeiling() {
        float ceil = rawHwScaleCeiling();
        // No instant clamp (pan judder when the ISO/user ceiling steps):
        // adaptRenderScale slews the render scale down toward the ceiling.
        if (ceil >= 1f) mLlfHalfStart = false;
        mHwConfigVersion++;
    }

    /** ISO render-scale cap: at high ISO the finder is noise-limited, so a
     *  lower render scale averages more sensor pixels per display pixel and
     *  cuts noise with no temporal artifacts. 1.0 = uncapped. */
    public void setRawHwIsoScaleCap(float frac) {
        float v = Math.max(0.4f, Math.min(1f, frac));
        if (Math.abs(v - mRawHwIsoScaleMax) < 0.001f) return;
        mRawHwIsoScaleMax = v;
        applyRawHwScaleCeiling();
    }

    /** Per-channel black levels + CCM (column-major) for the RAW quad viewfinder. */
    public void setRawQuadHwColor(float[] black3, float[] ccmColumnMajor) {
        mHwConfigVersion++;
        if (black3 != null && black3.length >= 3) mRawHwBlack3 = black3.clone();
        if (ccmColumnMajor != null && ccmColumnMajor.length >= 9) mRawHwCCM = ccmColumnMajor.clone();
    }

    /** Per-position pattern blacks [TL,TR,BL,BR] for the fused pass. */
    public void setRawHwBlack4(float[] black4) {
        if (black4 != null && black4.length >= 4) {
            mRawHwBlack4 = black4.clone();
            mHwConfigVersion++;
        }
    }

    /** Queues a lens shading gain map (RGBA per texel, row-major) for upload. */
    public void queueShadingMap(float[] rgbaGains, int cols, int rows) {
        mHwConfigVersion++;
        mPendingShadingCols = cols;
        mPendingShadingRows = rows;
        mPendingShading = rgbaGains;
    }

    /** Queues a HardwareBuffer (ownership transfers; closed after EGL upload). */
    public void queueRawHardwareBuffer(android.hardware.HardwareBuffer hb, int width, int height, int shaderFmt) {
        android.hardware.HardwareBuffer old = mPendingHwBuffer;
        mPendingHwW = width;
        mPendingHwH = height;
        mPendingHwFmt = shaderFmt;
        mPendingHwBuffer = hb;
        if (old != null && old != hb) {
            try { old.close(); } catch (Throwable ignored) {}
        }
    }

    private boolean ensureHwFbo(int w, int h) {
        if (mHwFbo != 0 && mHwFboW == w && mHwFboH == h) return true;
        if (mHwFboTex != 0) { GLES20.glDeleteTextures(1, new int[]{mHwFboTex}, 0); mHwFboTex = 0; }
        if (mHwFbo != 0) { GLES20.glDeleteFramebuffers(1, new int[]{mHwFbo}, 0); mHwFbo = 0; }
        int[] tex = new int[1];
        GLES20.glGenTextures(1, tex, 0);
        mHwFboTex = tex[0];
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, mHwFboTex);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);
        GLES30.glTexImage2D(GLES20.GL_TEXTURE_2D, 0, GLES30.GL_RGBA8, w, h, 0,
                GLES30.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, null);
        int[] fbo = new int[1];
        GLES30.glGenFramebuffers(1, fbo, 0);
        mHwFbo = fbo[0];
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, mHwFbo);
        GLES30.glFramebufferTexture2D(GLES30.GL_FRAMEBUFFER, GLES30.GL_COLOR_ATTACHMENT0,
                GLES20.GL_TEXTURE_2D, mHwFboTex, 0);
        int status = GLES30.glCheckFramebufferStatus(GLES30.GL_FRAMEBUFFER);
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0);
        if (status != GLES30.GL_FRAMEBUFFER_COMPLETE) return false;
        mHwFboW = w; mHwFboH = h;
        mHwFboValid = false;
        return true;
    }

    private boolean ensureBlitProgram() {
        if (mBlitProgram != 0) return true;
        mBlitProgram = loadShader(loadAsset("shaders/preview/vfquad_vs.glsl"),
                loadAsset("shaders/preview/blit_fs.glsl"));
        if (mBlitProgram != 0) {
            uBlitTex = GLES20.glGetUniformLocation(mBlitProgram, "uTex");
            uBlitCornerRadius = GLES20.glGetUniformLocation(mBlitProgram, "uCornerRadius");
            uBlitSharpOrigin = GLES20.glGetUniformLocation(mBlitProgram, "uSharpOrigin");
            uBlitResolution = GLES20.glGetUniformLocation(mBlitProgram, "uResolution");
            uBlitSnapshot = GLES20.glGetUniformLocation(mBlitProgram, "uSnapshot");
            uBlitSnapshotAlpha = GLES20.glGetUniformLocation(mBlitProgram, "uSnapshotAlpha");
            uBlitLlfRecon = GLES20.glGetUniformLocation(mBlitProgram, "uLlfRecon");
            uBlitLlfG1 = GLES20.glGetUniformLocation(mBlitProgram, "uLlfG1");
            uBlitLlfG2 = GLES20.glGetUniformLocation(mBlitProgram, "uLlfG2");
            uBlitLlfEps = GLES20.glGetUniformLocation(mBlitProgram, "uLlfEps");
            uBlitLlfOn = GLES20.glGetUniformLocation(mBlitProgram, "uLlfOn");
            uBlitInvCurve = GLES20.glGetUniformLocation(mBlitProgram, "uInvCurve");
            uBlitGainAnchor = GLES20.glGetUniformLocation(mBlitProgram, "uGainAnchor");
            uBlitGainMax = GLES20.glGetUniformLocation(mBlitProgram, "uGainMax");
            uBlitGainOn = GLES20.glGetUniformLocation(mBlitProgram, "uGainOn");
            uBlitHdrSurface = GLES20.glGetUniformLocation(mBlitProgram, "uHdrSurface");
            uBlitAdaptiveWP = GLES20.glGetUniformLocation(mBlitProgram, "uAdaptiveWP");
            uBlitPqScale = GLES20.glGetUniformLocation(mBlitProgram, "uPqScale");
            uBlitLlfG0 = GLES20.glGetUniformLocation(mBlitProgram, "uLlfG0");
            uBlitGainG0 = GLES20.glGetUniformLocation(mBlitProgram, "uGainG0");
            uBlitLlfPreserve = GLES20.glGetUniformLocation(mBlitProgram, "uLlfPreserve");
            uBlitLlfChromaCap = GLES20.glGetUniformLocation(mBlitProgram, "uLlfChromaCap");
            uBlitLlfChromaFade = GLES20.glGetUniformLocation(mBlitProgram, "uLlfChromaFade");
            uBlitDenoiseAmt = GLES20.glGetUniformLocation(mBlitProgram, "uDenoiseAmt");
            uBlitDenoiseSigma = GLES20.glGetUniformLocation(mBlitProgram, "uDenoiseSigma");
        }
        return mBlitProgram != 0;
    }

    private boolean ensureReduceProgram(int fmt) {
        if (mReduceProgram != 0 && mReduceFmt == fmt) return true;
        if (mReduceProgram != 0) {
            GLES20.glDeleteProgram(mReduceProgram);
            mReduceProgram = 0;
        }
        String vs = loadAsset("shaders/preview/vfquad_vs.glsl");
        String fs = loadAsset("shaders/preview/vfquad_reduce_fs.glsl");
        if (fmt == 2) fs = "#define RAW16 1\n" + fs;
        mReduceProgram = loadShader(vs, fs);
        mReduceFmt = fmt;
        if (mReduceProgram == 0) return false;
        uRedRaw = GLES20.glGetUniformLocation(mReduceProgram, "uRaw");
        uRedRawSize = GLES20.glGetUniformLocation(mReduceProgram, "uRawSize");
        uRedTexSize = GLES20.glGetUniformLocation(mReduceProgram, "uTexSize");
        uRedPhase = GLES20.glGetUniformLocation(mReduceProgram, "uQuadPhase");
        uRedBlack = GLES20.glGetUniformLocation(mReduceProgram, "uBlack");
        uRedWhite = GLES20.glGetUniformLocation(mReduceProgram, "uWhite");
        uRedWB = GLES20.glGetUniformLocation(mReduceProgram, "uWB");
        uRedBin = GLES20.glGetUniformLocation(mReduceProgram, "uBin");
        uRedNeutral = GLES20.glGetUniformLocation(mReduceProgram, "uNeutral");
        return true;
    }

    private boolean ensureDemosaicProgram() {
        if (mRawHwProgram != 0) return true;
        mRawHwProgram = loadShader(loadAsset("shaders/preview/vfquad_vs.glsl"),
                loadAsset("shaders/preview/vfquad_fs.glsl"));
        if (mRawHwProgram == 0) return false;
        uVfBayer = GLES20.glGetUniformLocation(mRawHwProgram, "uBayer");
        uVfBayerSize = GLES20.glGetUniformLocation(mRawHwProgram, "uBayerSize");
        uVfCropFrac = GLES20.glGetUniformLocation(mRawHwProgram, "uCropFrac");
        uVfCropCenterUv = GLES20.glGetUniformLocation(mRawHwProgram, "uCropCenterUv");
        uVfPhase = GLES20.glGetUniformLocation(mRawHwProgram, "uQuadPhase");
        uVfCCM = GLES20.glGetUniformLocation(mRawHwProgram, "uCCM");
        uVfShading = GLES20.glGetUniformLocation(mRawHwProgram, "uShading");
        uVfShadingOn = GLES20.glGetUniformLocation(mRawHwProgram, "uShadingOn");
        uVfShadingGrid = GLES20.glGetUniformLocation(mRawHwProgram, "uShadingGrid");
        uVfRot = GLES20.glGetUniformLocation(mRawHwProgram, "uRot");
        uVfMirror = GLES20.glGetUniformLocation(mRawHwProgram, "uMirror");
        return true;
    }

    private boolean ensureBayerFbo(int w, int h) {
        if (mBayerFbo != 0 && mBayerW == w && mBayerH == h) return true;
        if (mBayerTex != 0) { GLES20.glDeleteTextures(1, new int[]{mBayerTex}, 0); mBayerTex = 0; }
        if (mBayerFbo != 0) { GLES20.glDeleteFramebuffers(1, new int[]{mBayerFbo}, 0); mBayerFbo = 0; }
        int[] tex = new int[1];
        GLES20.glGenTextures(1, tex, 0);
        mBayerTex = tex[0];
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, mBayerTex);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_NEAREST);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_NEAREST);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);
        GLES30.glTexImage2D(GLES20.GL_TEXTURE_2D, 0, GLES30.GL_RGBA16F, w, h, 0,
                GLES30.GL_RGBA, GLES30.GL_HALF_FLOAT, null);
        int[] fbo = new int[1];
        GLES30.glGenFramebuffers(1, fbo, 0);
        mBayerFbo = fbo[0];
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, mBayerFbo);
        GLES30.glFramebufferTexture2D(GLES30.GL_FRAMEBUFFER, GLES30.GL_COLOR_ATTACHMENT0,
                GLES20.GL_TEXTURE_2D, mBayerTex, 0);
        int status = GLES30.glCheckFramebufferStatus(GLES30.GL_FRAMEBUFFER);
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0);
        if (status != GLES30.GL_FRAMEBUFFER_COMPLETE) return false;
        mBayerW = w; mBayerH = h;
        return true;
    }

    /** Uploads a pending lens-shading map to TEXTURE1 (shared fused/legacy). GL thread. */
    private void uploadPendingShading() {
        float[] shading = mPendingShading;
        if (shading == null) return;
        mPendingShading = null;
        if (mShadingTex == 0) {
            int[] tex = new int[1];
            GLES20.glGenTextures(1, tex, 0);
            mShadingTex = tex[0];
        }
        GLES20.glActiveTexture(GLES30.GL_TEXTURE1);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, mShadingTex);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_NEAREST);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_NEAREST);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);
        java.nio.ByteBuffer buf = java.nio.ByteBuffer.allocateDirect(shading.length * 4)
                .order(java.nio.ByteOrder.nativeOrder());
        buf.asFloatBuffer().put(shading);
        buf.position(0);
        GLES30.glTexImage2D(GLES20.GL_TEXTURE_2D, 0, GLES30.GL_RGBA32F,
                mPendingShadingCols, mPendingShadingRows, 0,
                GLES30.GL_RGBA, GLES20.GL_FLOAT, buf);
    }

    private void disableFusedFor(int fmt) {
        if (mFusedProgram != 0) {
            GLES20.glDeleteProgram(mFusedProgram);
            mFusedProgram = 0;
        }
        mFusedDisabledFmt = fmt;
    }

    private boolean ensureFusedProgram(int fmt) {
        if (mFusedDisabledFmt == fmt) return false;
        if (mFusedProgram != 0 && mFusedFmt == fmt) return true;
        if (mFusedProgram != 0) {
            GLES20.glDeleteProgram(mFusedProgram);
            mFusedProgram = 0;
        }
        String vs = loadAsset("shaders/preview/vfquad_vs.glsl");
        String fs = loadAsset("shaders/preview/vfraw_fs.glsl");
        if (fmt == 2) fs = "#define RAW16 1\n" + fs;
        mFusedProgram = loadShader(vs, fs);
        mFusedFmt = fmt;
        if (mFusedProgram == 0) {
            if (++mFusedFailCount >= 3) mFusedDisabledFmt = fmt;
            return false;
        }
        uFusedRaw = GLES20.glGetUniformLocation(mFusedProgram, "uRaw");
        uFusedRawSize = GLES20.glGetUniformLocation(mFusedProgram, "uRawSize");
        uFusedTexSize = GLES20.glGetUniformLocation(mFusedProgram, "uTexSize");
        uFusedPhase = GLES20.glGetUniformLocation(mFusedProgram, "uPhase");
        uFusedBin = GLES20.glGetUniformLocation(mFusedProgram, "uBin");
        uFusedBlack = GLES20.glGetUniformLocation(mFusedProgram, "uBlack");
        uFusedWhite = GLES20.glGetUniformLocation(mFusedProgram, "uWhite");
        uFusedCCM = GLES20.glGetUniformLocation(mFusedProgram, "uCCM");
        uFusedShading = GLES20.glGetUniformLocation(mFusedProgram, "uShading");
        uFusedShadingOn = GLES20.glGetUniformLocation(mFusedProgram, "uShadingOn");
        uFusedShadingGrid = GLES20.glGetUniformLocation(mFusedProgram, "uShadingGrid");
        uFusedRot = GLES20.glGetUniformLocation(mFusedProgram, "uRot");
        uFusedMirror = GLES20.glGetUniformLocation(mFusedProgram, "uMirror");
        uFusedCropCenter = GLES20.glGetUniformLocation(mFusedProgram, "uCropCenter");
        uFusedCropSize = GLES20.glGetUniformLocation(mFusedProgram, "uCropSize");
        uFusedOutSize = GLES20.glGetUniformLocation(mFusedProgram, "uOutSize");
        uFusedNeutral = GLES20.glGetUniformLocation(mFusedProgram, "uNeutral");
        uFusedPeak = GLES20.glGetUniformLocation(mFusedProgram, "uPeak");
        uFusedHlClip = GLES20.glGetUniformLocation(mFusedProgram, "uHlClip");
        uFusedToneModel = GLES20.glGetUniformLocation(mFusedProgram, "uToneModel");
        uFusedExposureCurve = GLES20.glGetUniformLocation(mFusedProgram, "uExposureCurve");
        uFusedExposureOn = GLES20.glGetUniformLocation(mFusedProgram, "uExposureOn");
        uFusedAdaptiveWP = GLES20.glGetUniformLocation(mFusedProgram, "uAdaptiveWhitePoint");
        uFusedBlackAdj = GLES20.glGetUniformLocation(mFusedProgram, "uBlackAdj");
        uFusedBlackFloor = GLES20.glGetUniformLocation(mFusedProgram, "uBlackFloor");
        uFusedSaturation = GLES20.glGetUniformLocation(mFusedProgram, "uSaturation");
        uFusedContrast = GLES20.glGetUniformLocation(mFusedProgram, "uContrast");
        uFusedShadows = GLES20.glGetUniformLocation(mFusedProgram, "uShadows");
        uFusedHighlights = GLES20.glGetUniformLocation(mFusedProgram, "uHighlights");
        uFusedBaseContrast = GLES20.glGetUniformLocation(mFusedProgram, "uBaseContrast");
        uFusedHighlightRange = GLES20.glGetUniformLocation(mFusedProgram, "uHighlightRange");
        uFusedTonemapX = GLES20.glGetUniformLocation(mFusedProgram, "uTonemapX");
        uFusedToneMapCoeffs = GLES20.glGetUniformLocation(mFusedProgram, "uToneMapCoeffs");
        uFusedSaturationRed = GLES20.glGetUniformLocation(mFusedProgram, "uSaturationRed");
        uFusedHSVMap = GLES20.glGetUniformLocation(mFusedProgram, "uHSVMap");
        uFusedHsvOn = GLES20.glGetUniformLocation(mFusedProgram, "uHsvOn");
        uFusedPostLut = GLES20.glGetUniformLocation(mFusedProgram, "uPostLut");
        uFusedLutOn = GLES20.glGetUniformLocation(mFusedProgram, "uLutOn");
        uFusedPostLutSize = GLES20.glGetUniformLocation(mFusedProgram, "uPostLutSize");
        uFusedPostLutTiles = GLES20.glGetUniformLocation(mFusedProgram, "uPostLutTiles");
        return true;
    }

    /** Creates the identity exposure curve once (replaced by setRawHwExposureCurve). */
    private void ensureCurveTexture() {
        if (mCurveTex != 0) return;
        int[] tex = new int[1];
        GLES20.glGenTextures(1, tex, 0);
        mCurveTex = tex[0];
        GLES20.glActiveTexture(GLES30.GL_TEXTURE5);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, mCurveTex);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);
        byte[] identity = new byte[1024 * 4];
        for (int i = 0; i < 1024; i++) {
            byte v = (byte) Math.round(i * 255f / 1023f);
            identity[i * 4] = v; identity[i * 4 + 1] = v; identity[i * 4 + 2] = v; identity[i * 4 + 3] = (byte) 255;
        }
        java.nio.ByteBuffer buf = java.nio.ByteBuffer.wrap(identity);
        GLES20.glTexImage2D(GLES20.GL_TEXTURE_2D, 0, GLES30.GL_RGBA8, 1024, 1, 0,
                GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, buf);
    }

    /** Creates the identity inverse curve once (replaced by setRawHwInvCurve). */
    private void ensureInvCurveTexture() {
        if (mInvCurveTex != 0) return;
        int[] tex = new int[1];
        GLES20.glGenTextures(1, tex, 0);
        mInvCurveTex = tex[0];
        GLES20.glActiveTexture(GLES30.GL_TEXTURE4);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, mInvCurveTex);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);
        byte[] identity = new byte[1024 * 4];
        for (int i = 0; i < 1024; i++) {
            byte v = (byte) Math.round(i * 255f / 1023f);
            identity[i * 4] = v; identity[i * 4 + 1] = v; identity[i * 4 + 2] = v; identity[i * 4 + 3] = (byte) 255;
        }
        java.nio.ByteBuffer buf = java.nio.ByteBuffer.wrap(identity);
        GLES20.glTexImage2D(GLES20.GL_TEXTURE_2D, 0, GLES30.GL_RGBA8, 1024, 1, 0,
                GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, buf);
    }

    private void uploadPendingToneTextures() {
        float[] hsv = mPendingHsv;
        if (hsv != null) {
            mPendingHsv = null;
            if (mHsvTex == 0) {
                int[] tex = new int[1];
                GLES20.glGenTextures(1, tex, 0);
                mHsvTex = tex[0];
            }
            int w = mPendingHsvW, h = mPendingHsvH;
            float[] rgba = new float[w * h * 4];
            for (int i = 0, j = 0; i < w * h; i++, j += 4) {
                rgba[j] = hsv[i * 3]; rgba[j + 1] = hsv[i * 3 + 1]; rgba[j + 2] = hsv[i * 3 + 2]; rgba[j + 3] = 1f;
            }
            java.nio.ByteBuffer buf = java.nio.ByteBuffer.allocateDirect(rgba.length * 4)
                    .order(java.nio.ByteOrder.nativeOrder());
            buf.asFloatBuffer().put(rgba);
            buf.position(0);
            GLES20.glActiveTexture(GLES30.GL_TEXTURE3);
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, mHsvTex);
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR);
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR);
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);
            GLES30.glTexImage2D(GLES20.GL_TEXTURE_2D, 0, GLES30.GL_RGBA32F, w, h, 0,
                    GLES20.GL_RGBA, GLES20.GL_FLOAT, buf);
        }
        android.graphics.Bitmap lut = mPendingLutBitmap;
        if (lut != null) {
            mPendingLutBitmap = null;
            mLutTiles = mPendingLutTiles;
            try {
                if (mLutTex == 0) {
                    int[] tex = new int[1];
                    GLES20.glGenTextures(1, tex, 0);
                    mLutTex = tex[0];
                }
                GLES20.glActiveTexture(GLES30.GL_TEXTURE4);
                GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, mLutTex);
                GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR);
                GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR);
                GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
                GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);
                android.opengl.GLUtils.texImage2D(GLES20.GL_TEXTURE_2D, 0, lut, 0);
            } catch (Throwable t) {
                android.util.Log.w("RawVf", "post LUT upload failed", t);
                if (mLutTex != 0) { GLES20.glDeleteTextures(1, new int[]{mLutTex}, 0); mLutTex = 0; }
            } finally {
                if (!lut.isRecycled()) lut.recycle();
            }
        }
        float[] curve = mPendingCurve;
        if (curve != null) {
            mPendingCurve = null;
            ensureCurveTexture();
            byte[] rgba = new byte[1024 * 4];
            for (int i = 0; i < 1024; i++) {
                byte v = (byte) Math.round(Math.max(0f, Math.min(1f, curve[i])) * 255f);
                rgba[i * 4] = v; rgba[i * 4 + 1] = v; rgba[i * 4 + 2] = v; rgba[i * 4 + 3] = (byte) 255;
            }
            GLES20.glActiveTexture(GLES30.GL_TEXTURE5);
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, mCurveTex);
            GLES20.glTexSubImage2D(GLES20.GL_TEXTURE_2D, 0, 0, 0, 1024, 1,
                    GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, java.nio.ByteBuffer.wrap(rgba));
        }
        float[] invCurve = mPendingInvCurve;
        if (invCurve != null) {
            mPendingInvCurve = null;
            ensureInvCurveTexture();
            byte[] rgba = new byte[1024 * 4];
            for (int i = 0; i < 1024; i++) {
                byte v = (byte) Math.round(Math.max(0f, Math.min(1f, invCurve[i])) * 255f);
                rgba[i * 4] = v; rgba[i * 4 + 1] = v; rgba[i * 4 + 2] = v; rgba[i * 4 + 3] = (byte) 255;
            }
            GLES20.glActiveTexture(GLES30.GL_TEXTURE4);
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, mInvCurveTex);
            GLES20.glTexSubImage2D(GLES20.GL_TEXTURE_2D, 0, 0, 0, 1024, 1,
                    GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, java.nio.ByteBuffer.wrap(rgba));
        }
    }

    /** Single-pass fused render into the display-res target FBO. GL thread. */
    private boolean renderFusedPass(int targetFbo, int vw, int vh, int fmt) {
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, targetFbo);
        GLES20.glViewport(0, 0, vw, vh);
        GLES20.glDisable(GLES20.GL_BLEND);
        GLES20.glUseProgram(mFusedProgram);
        uploadPendingShading();
        uploadPendingToneTextures();
        ensureCurveTexture();
        GLES20.glUniform1i(uFusedRaw, 0);
        GLES20.glUniform2f(uFusedRawSize, mPendingHwW, mPendingHwH);
        float texW = fmt == 2 ? mPendingHwW : mPendingHwW * 1.25f;
        GLES20.glUniform2f(uFusedTexSize, texW, mPendingHwH);
        GLES20.glUniform1i(uFusedPhase, mRawHwPhase);
        GLES20.glUniform1i(uFusedBin, Math.max(1, mRawHwBin));
        float[] blk4 = mRawHwBlack4;
        GLES20.glUniform4f(uFusedBlack, blk4[0], blk4[1], blk4[2], blk4[3]);
        GLES20.glUniform1f(uFusedWhite, mRawHwWhite);
        if (uFusedCCM >= 0) GLES20.glUniformMatrix3fv(uFusedCCM, 1, false, mRawHwCCM, 0);
        GLES20.glUniform1i(uFusedRot, (mRawHwRotationDeg / 90) & 3);
        GLES20.glUniform1f(uFusedMirror, mMirrorPreview ? 1f : 0f);
        float cropWpx = mPendingHwW * mHwCropFracX;
        float cropHpx = mPendingHwH * mHwCropFracY;
        float ccx = Math.max(cropWpx * 0.5f, Math.min(mPendingHwW - cropWpx * 0.5f, mRawHwFocusX * mPendingHwW));
        float ccy = Math.max(cropHpx * 0.5f, Math.min(mPendingHwH - cropHpx * 0.5f, mRawHwFocusY * mPendingHwH));
        GLES20.glUniform2f(uFusedCropCenter, ccx, ccy);
        GLES20.glUniform2f(uFusedCropSize, mPendingHwW * mHwCropFracX, mPendingHwH * mHwCropFracY);
        GLES20.glUniform2f(uFusedOutSize, vw, vh);
        float[] neutral = mRawHwNeutral;
        GLES20.glUniform3f(uFusedNeutral, neutral[0], neutral[1], neutral[2]);
        GLES20.glUniform1f(uFusedPeak, getPeakEnabled());
        GLES20.glUniform1f(uFusedHlClip, mHlClip);
        GLES20.glUniform1i(uFusedToneModel, mToneModel);
        GLES20.glUniform1f(uFusedExposureOn, mToneModel != 0 ? mExposureOn : 0f);
        GLES20.glUniform1f(uFusedAdaptiveWP, mAdaptiveWhitePoint);
        GLES20.glUniform3f(uFusedBlackAdj, mBlackAdj[0], mBlackAdj[1], mBlackAdj[2]);
        if (uFusedBlackFloor >= 0) {
            float[] bf = mBlackFloor;
            GLES20.glUniform3f(uFusedBlackFloor, bf[0], bf[1], bf[2]);
        }
        GLES20.glUniform1f(uFusedSaturation, mToneSaturation);
        GLES20.glUniform1f(uFusedContrast, mToneContrast);
        GLES20.glUniform1f(uFusedShadows, mToneShadows);
        if (uFusedHighlights >= 0) GLES20.glUniform1f(uFusedHighlights, mToneHighlights);
        GLES20.glUniform1f(uFusedBaseContrast, mToneBaseContrast);
        GLES20.glUniform1f(uFusedHighlightRange, mToneHighlightRange);
        GLES20.glUniform3f(uFusedTonemapX, mTonemapX1, mTonemapX2, mTonemapX3);
        float[] tc = mToneMapCoeffs;
        GLES20.glUniform4f(uFusedToneMapCoeffs, tc[0], tc[1], tc[2], tc[3]);
        GLES20.glUniform1f(uFusedSaturationRed, mToneSaturationRed);
        GLES20.glUniform1f(uFusedHsvOn, mHsvTex != 0 ? 1f : 0f);
        GLES20.glUniform1f(uFusedLutOn, mLutTex != 0 ? 1f : 0f);
        if (uFusedLutOn >= 0 && mLutTex != 0) {
            GLES20.glUniform1f(uFusedPostLutSize, (float) (mLutTiles * mLutTiles));
            GLES20.glUniform1f(uFusedPostLutTiles, Math.max(1, mLutTiles));
        }
        if (uFusedHSVMap >= 0) GLES20.glUniform1i(uFusedHSVMap, 3);
        if (uFusedPostLut >= 0) GLES20.glUniform1i(uFusedPostLut, 4);
        if (uFusedExposureCurve >= 0) GLES20.glUniform1i(uFusedExposureCurve, 5);
        if (mShadingTex != 0) {
            GLES20.glUniform1f(uFusedShadingOn, 1f);
            GLES20.glUniform2f(uFusedShadingGrid, mPendingShadingCols, mPendingShadingRows);
        } else {
            GLES20.glUniform1f(uFusedShadingOn, 0f);
        }
        if (uFusedShading >= 0) GLES20.glUniform1i(uFusedShading, 1);
        bindQuadAttributes(mFusedProgram);
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, mRawHwTex);
        GLES20.glActiveTexture(GLES30.GL_TEXTURE1);
        if (mShadingTex != 0) GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, mShadingTex);
        GLES20.glActiveTexture(GLES30.GL_TEXTURE3);
        if (mHsvTex != 0) GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, mHsvTex);
        GLES20.glActiveTexture(GLES30.GL_TEXTURE4);
        if (mLutTex != 0) GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, mLutTex);
        GLES20.glActiveTexture(GLES30.GL_TEXTURE5);
        if (mCurveTex != 0) GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, mCurveTex);
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        if (mShadingTex == 0 && uFusedShadingOn >= 0) {
            // No shading texture: sampler would read stale unit-1 binding; the
            // shader short-circuits on uShadingOn before sampling, but keep the
            // binding deterministic anyway.
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, mRawHwTex);
        }
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4);
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0);
        return true;
    }

    public void setRawHwLinearCallback(LinearFrameCallback callback) {
        mLinearCallback = callback;
    }

    /** Steps the fused render scale down/up on sustained slow/fast windows. */
    private long mLastSlewMs = System.currentTimeMillis();

    private void adaptRenderScale(double avgMs) {
        float ceil = rawHwScaleCeiling();
        // Slew down toward the ceiling instead of instant-clamping: ISO-cap
        // band crossings mid-pan then ease over ~1s instead of stepping.
        {
            long nowMsSlew = System.currentTimeMillis();
            if (mRawHwRenderScale > ceil) {
                float maxDrop = 0.4f * Math.max(0, nowMsSlew - mLastSlewMs) / 1000f;
                float prevScale = mRawHwRenderScale;
                mRawHwRenderScale = Math.max(ceil, mRawHwRenderScale - Math.max(maxDrop, 0.002f));
                if (mRawHwRenderScale != prevScale) mHwFboValid = false;
            }
            mLastSlewMs = nowMsSlew;
        }
        if (avgMs > 22.0) {
            mRawHwFastWindows = 0;
            float floor = Math.min(0.5f, ceil);
            if (++mRawHwSlowWindows >= 2 && mRawHwRenderScale > floor) {
                mRawHwRenderScale = Math.max(floor, mRawHwRenderScale * 0.75f);
                mRawHwSlowWindows = 0;
                mHwFboValid = false;
                // Under sustained pressure, quarter the LLF pyramid cost
                // (half-res start) before giving up more finder resolution.
                if (mRawHwRenderScale <= 0.75f) mLlfHalfStart = true;
            }
        } else if (avgMs < 11.0 && mVfIntervalAvgMs < 22.0) {
            mRawHwSlowWindows = 0;
            if (++mRawHwFastWindows >= 10 && mRawHwRenderScale < ceil) {
                mRawHwRenderScale = Math.min(ceil, mRawHwRenderScale * 1.25f);
                mRawHwFastWindows = 0;
                mHwFboValid = false;
                if (mRawHwRenderScale >= ceil) mLlfHalfStart = false;
            }
        } else {
            mRawHwSlowWindows = 0;
            mRawHwFastWindows = 0;
        }
    }

    private boolean ensureFusedLinearProgram(int fmt) {
        if (mFusedLinearProgram != 0 && mFusedLinearFmt == fmt) return true;
        if (mFusedLinearProgram != 0) {
            GLES20.glDeleteProgram(mFusedLinearProgram);
            mFusedLinearProgram = 0;
        }
        String vs = loadAsset("shaders/preview/vfquad_vs.glsl");
        String fs = "#define OUTPUT_LINEAR 1\n"
                + (fmt == 2 ? "#define RAW16 1\n" : "")
                + loadAsset("shaders/preview/vfraw_fs.glsl");
        mFusedLinearProgram = loadShader(vs, fs);
        mFusedLinearFmt = fmt;
        return mFusedLinearProgram != 0;
    }

    /** Max-pooled linear variant (specular-preserving white search). */
    private boolean ensureFusedLinearMaxProgram(int fmt) {
        if (mFusedLinearMaxProgram != 0 && mFusedLinearMaxFmt == fmt) return true;
        if (mFusedLinearMaxProgram != 0) {
            GLES20.glDeleteProgram(mFusedLinearMaxProgram);
            mFusedLinearMaxProgram = 0;
        }
        String vs = loadAsset("shaders/preview/vfquad_vs.glsl");
        String fs = "#define OUTPUT_LINEAR 1\n#define MAXPOOL 1\n"
                + (fmt == 2 ? "#define RAW16 1\n" : "")
                + loadAsset("shaders/preview/vfraw_fs.glsl");
        mFusedLinearMaxProgram = loadShader(vs, fs);
        mFusedLinearMaxFmt = fmt;
        return mFusedLinearMaxProgram != 0;
    }

    private boolean ensureLinearMaxFbo() {
        if (mLinearMaxFbo != 0 && mLinearMaxTex != 0) return true;
        if (mLinearMaxTex == 0) {
            int[] tex = new int[1];
            GLES20.glGenTextures(1, tex, 0);
            mLinearMaxTex = tex[0];
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, mLinearMaxTex);
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_NEAREST);
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_NEAREST);
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);
            GLES30.glTexImage2D(GLES20.GL_TEXTURE_2D, 0, GLES30.GL_RGBA16F, LINEAR_W, LINEAR_H, 0,
                    GLES20.GL_RGBA, GLES30.GL_HALF_FLOAT, null);
        }
        if (mLinearMaxFbo == 0) {
            int[] fbo = new int[1];
            GLES30.glGenFramebuffers(1, fbo, 0);
            mLinearMaxFbo = fbo[0];
        }
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, mLinearMaxFbo);
        GLES30.glFramebufferTexture2D(GLES30.GL_FRAMEBUFFER, GLES30.GL_COLOR_ATTACHMENT0,
                GLES20.GL_TEXTURE_2D, mLinearMaxTex, 0);
        boolean complete = GLES30.glCheckFramebufferStatus(GLES30.GL_FRAMEBUFFER)
                == GLES30.GL_FRAMEBUFFER_COMPLETE;
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0);
        return complete;
    }

    private boolean ensureLinearFbo() {
        if (mLinearFbo != 0 && mLinearTex != 0) return true;
        if (mLinearTex == 0) {
            int[] tex = new int[1];
            GLES20.glGenTextures(1, tex, 0);
            mLinearTex = tex[0];
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, mLinearTex);
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_NEAREST);
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_NEAREST);
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);
            GLES30.glTexImage2D(GLES20.GL_TEXTURE_2D, 0, GLES30.GL_RGBA16F, LINEAR_W, LINEAR_H, 0,
                    GLES20.GL_RGBA, GLES30.GL_HALF_FLOAT, null);
        }
        if (mLinearFbo == 0) {
            int[] fbo = new int[1];
            GLES30.glGenFramebuffers(1, fbo, 0);
            mLinearFbo = fbo[0];
        }
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, mLinearFbo);
        GLES30.glFramebufferTexture2D(GLES30.GL_FRAMEBUFFER, GLES30.GL_COLOR_ATTACHMENT0,
                GLES20.GL_TEXTURE_2D, mLinearTex, 0);
        boolean complete = GLES30.glCheckFramebufferStatus(GLES30.GL_FRAMEBUFFER)
                == GLES30.GL_FRAMEBUFFER_COMPLETE;
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0);
        return complete;
    }

    private static void uni1i(int prog, String name, int v) {
        int l = GLES20.glGetUniformLocation(prog, name);
        if (l >= 0) GLES20.glUniform1i(l, v);
    }

    private static void uni1f(int prog, String name, float v) {
        int l = GLES20.glGetUniformLocation(prog, name);
        if (l >= 0) GLES20.glUniform1f(l, v);
    }

    private static void uni2f(int prog, String name, float x, float y) {
        int l = GLES20.glGetUniformLocation(prog, name);
        if (l >= 0) GLES20.glUniform2f(l, x, y);
    }

    private static void uni3f(int prog, String name, float x, float y, float z) {
        int l = GLES20.glGetUniformLocation(prog, name);
        if (l >= 0) GLES20.glUniform3f(l, x, y, z);
    }

    private static void uni4f(int prog, String name, float x, float y, float z, float w) {
        int l = GLES20.glGetUniformLocation(prog, name);
        if (l >= 0) GLES20.glUniform4f(l, x, y, z, w);
    }

    private void ensureLinearPbos() {
        if (mLinearPbos != null) return;
        mLinearPbos = new int[2];
        mLinearFences = new long[2];
        mLinearPending = new boolean[2];
        GLES30.glGenBuffers(2, mLinearPbos, 0);
        int size = LINEAR_W * LINEAR_H * 8; // RGBA16F
        for (int pbo : mLinearPbos) {
            GLES30.glBindBuffer(GLES30.GL_PIXEL_PACK_BUFFER, pbo);
            GLES30.glBufferData(GLES30.GL_PIXEL_PACK_BUFFER, size, null, GLES30.GL_STREAM_READ);
        }
        GLES30.glBindBuffer(GLES30.GL_PIXEL_PACK_BUFFER, 0);
    }

    /** Harvests ready async readbacks (fence-signaled) and fires the callback. */
    private void harvestLinearReadbacks() {
        if (mLinearPbos == null) return;
        int size = LINEAR_W * LINEAR_H * 8;
        for (int slot = 0; slot < mLinearPbos.length; slot++) {
            if (!mLinearPending[slot]) continue;
            if (mLinearFences[slot] != -1L) {
                int status = GLES30.glClientWaitSync(mLinearFences[slot],
                        GLES30.GL_SYNC_FLUSH_COMMANDS_BIT, 0);
                if (status != GLES30.GL_ALREADY_SIGNALED && status != GLES30.GL_CONDITION_SATISFIED) continue;
            }
            if (mLinearBuffer == null) mLinearBuffer = new short[LINEAR_W * LINEAR_H * 4];
            boolean ok = false;
            GLES30.glBindBuffer(GLES30.GL_PIXEL_PACK_BUFFER, mLinearPbos[slot]);
            java.nio.ByteBuffer data = (java.nio.ByteBuffer) GLES30.glMapBufferRange(
                    GLES30.GL_PIXEL_PACK_BUFFER, 0, size, GLES30.GL_MAP_READ_BIT);
            if (data != null) {
                // glMapBufferRange's ByteBuffer defaults to BIG_ENDIAN order;
                // without this the half-floats byte-swap into garbage (the
                // curve/ABLC estimates were silently garbage-driven: dim
                // scenes matched only because gain was cap-bound either way).
                data.order(java.nio.ByteOrder.nativeOrder());
                data.asShortBuffer().get(mLinearBuffer);
                ok = true;
                GLES30.glUnmapBuffer(GLES30.GL_PIXEL_PACK_BUFFER);
            }
            GLES30.glBindBuffer(GLES30.GL_PIXEL_PACK_BUFFER, 0);
            if (mLinearFences[slot] > 0) GLES30.glDeleteSync(mLinearFences[slot]);
            mLinearFences[slot] = 0;
            mLinearPending[slot] = false;
            if (ok) {
                LinearFrameCallback cb = mLinearCallback;
                if (cb != null) cb.onLinearFrame(mLinearBuffer, mLinearMaxLatest, LINEAR_W, LINEAR_H);
            }
        }
    }

    /** Shared uniform setup for both linear-analysis program variants. GL thread. */
    private void setLinearUniforms(int prog, int fmt) {
        GLES20.glUseProgram(prog);
        uploadPendingShading();
        uni1i(prog, "uRaw", 0);
        uni2f(prog, "uRawSize", mPendingHwW, mPendingHwH);
        uni2f(prog, "uTexSize", fmt == 2 ? mPendingHwW : mPendingHwW * 1.25f, mPendingHwH);
        uni1i(prog, "uPhase", mRawHwPhase);
        uni1i(prog, "uBin", Math.max(1, mRawHwBin));
        float[] blk4 = mRawHwBlack4;
        uni4f(prog, "uBlack", blk4[0], blk4[1], blk4[2], blk4[3]);
        uni1f(prog, "uWhite", mRawHwWhite);
        uni1i(prog, "uRot", (mRawHwRotationDeg / 90) & 3);
        uni1f(prog, "uMirror", mMirrorPreview ? 1f : 0f);
        // Estimation domain = full sensor frame (zoom crop only), NOT the
        // display aspect crop: stills estimate curve/ABLC from the full
        // merged frame. Using the display crop here biased the curve gain
        // whenever the crop excluded bright/dark frame edges (e.g. windows
        // at the frame edge -> avg too low -> gain too high -> VF hot).
        float zf = Math.max(0.05f, Math.min(1f, mRawHwZoomFrac));
        uni2f(prog, "uCropCenter", mPendingHwW * 0.5f, mPendingHwH * 0.5f);
        uni2f(prog, "uCropSize", mPendingHwW * zf, mPendingHwH * zf);
        uni2f(prog, "uOutSize", LINEAR_W, LINEAR_H);
        float[] neutral = mRawHwNeutral;
        uni3f(prog, "uNeutral", neutral[0], neutral[1], neutral[2]);
        uni1f(prog, "uPeak", 0f);
        if (mShadingTex != 0) {
            uni1f(prog, "uShadingOn", 1f);
            uni2f(prog, "uShadingGrid", mPendingShadingCols, mPendingShadingRows);
            uni1i(prog, "uShading", 1);
        } else {
            uni1f(prog, "uShadingOn", 0f);
        }
        bindQuadAttributes(prog);
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, mRawHwTex);
        GLES20.glActiveTexture(GLES30.GL_TEXTURE1);
        if (mShadingTex != 0) GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, mShadingTex);
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
    }

    /** Renders the LINEAR variant at 512x384; readback is async via ping-pong PBOs. GL thread. */
    private void runLinearAnalysis() {
        harvestLinearReadbacks();
        if (mRawHwTex == 0 || mPendingHwFmt < 0) return;
        int fmt = mPendingHwFmt;
        if (!ensureFusedLinearProgram(fmt) || !ensureLinearFbo()) return;
        ensureLinearPbos();
        int slot = mLinearNextSlot;
        mLinearNextSlot = (slot + 1) % mLinearPbos.length;
        if (mLinearPending[slot]) return; // both slots in flight; harvested next cadence
        int prog = mFusedLinearProgram;
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, mLinearFbo);
        GLES20.glViewport(0, 0, LINEAR_W, LINEAR_H);
        GLES20.glDisable(GLES20.GL_BLEND);
        setLinearUniforms(prog, fmt);
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4);
        GLES30.glBindBuffer(GLES30.GL_PIXEL_PACK_BUFFER, mLinearPbos[slot]);
        GLES30.glReadPixels(0, 0, LINEAR_W, LINEAR_H, GLES20.GL_RGBA, GLES30.GL_HALF_FLOAT, 0);
        GLES30.glBindBuffer(GLES30.GL_PIXEL_PACK_BUFFER, 0);
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0);
        mLinearFences[slot] = GLES30.glFenceSync(GLES30.GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
        mLinearPending[slot] = mLinearFences[slot] != 0;
        if (!mLinearPending[slot]) {
            // Sync unsupported: harvest synchronously this slot next cadence via
            // fence-less immediate map (accepts the stall once).
            GLES30.glBindBuffer(GLES30.GL_PIXEL_PACK_BUFFER, mLinearPbos[slot]);
            mLinearPending[slot] = true; // reuse harvest path with a never-signaling fence below
            mLinearFences[slot] = -1L; // sentinel: harvest maps unconditionally
        }
        // (Max-pooled white search removed: with the readback WP-clip fixed
        // the averaged histogram's white matches stills; the maxpool mass
        // fraction semantics made it worse. mLinearMaxLatest stays null.)
    }

    private boolean renderRawHw(int targetFbo, int vw, int vh) {
        long t0 = System.nanoTime();
        mLastHwPassNs = 0;
        // RAW frames never latch the preview SurfaceTexture, so the
        // mUpdateST-gated applyPendingTransform in onDrawFrame never runs
        // in RAW mode: pending mirror/orientation must be applied here
        // (GL thread, fresh RAW frame about to be consumed) or the
        // selfie-mirror toggle and cold-open orientation silently no-op.
        applyPendingTransform();
        boolean consumedNew = false;
        android.hardware.HardwareBuffer hb = mPendingHwBuffer;
        if (hb != null) {
            mPendingHwBuffer = null;
            int fmt = mPendingHwFmt;
            int tex = 0;
            try {
                int existing = (fmt == mRawHwTexFmt) ? mRawHwTex : 0;
                tex = nativeTextureFromHardwareBuffer(hb, existing);
            } catch (Throwable t) {
                android.util.Log.i("RawQuadVf", "native tex failed: " + t);
            }
            try { hb.close(); } catch (Throwable ignored) {}
            if (tex != 0) {
                // Texture names are owned by the native EGLImage cache
                // (per-AHardwareBuffer); never delete them here.
                mRawHwTex = tex;
                mRawHwTexFmt = fmt;
                consumedNew = true;
                mRawHwFailCount = 0;
                mRawHwFailNotified = false;
            } else if (++mRawHwFailCount >= 3 && !mRawHwFailNotified) {
                // Persistent EGL import failure: ask CaptureController to fall
                // back to the HAL surface (still configured in the session).
                mRawHwFailNotified = true;
                mView.post(() -> {
                    try { PhotonCamera.getCaptureController().onRawViewfinderFailed(); }
                    catch (Throwable ignored) {}
                });
            }
        }
        if (mRawHwTex == 0 || mPendingHwFmt < 0) return false;
        if (!consumedNew && mHwFboValid && mRenderedConfigVersion == mHwConfigVersion && mHwFboW == vw && mHwFboH == vh) {
            return true;
        }
        int fmt = mPendingHwFmt;
        int bin = Math.max(1, mRawHwBin);
        int macroW = Math.max(2, mPendingHwW / bin);
        int macroH = Math.max(2, mPendingHwH / bin);
        // Fused single-pass at display resolution when the program builds;
        // the legacy two-pass path below remains the fallback.
        if (ensureFusedProgram(fmt)) {
            try {
                long passT0 = System.nanoTime();
                boolean ok = renderFusedPass(targetFbo, vw, vh, fmt);
                if (ok) {
                    // Governor/heartbeat accumulation happens in onDrawFrame
                    // (fused + pyramid + blur); just record this pass here.
                    mLastHwPassNs = System.nanoTime() - passT0;
                    mHwFboValid = true;
                    mHwContentVersion++;
                    mRenderedConfigVersion = mHwConfigVersion;
                    return true;
                }
            } catch (Throwable t) {
                android.util.Log.w("RawVf", "fused pass failed, falling back to two-pass", t);
                disableFusedFor(fmt);
            }
        }
        long legacyT0 = System.nanoTime();
        if (!ensureBayerFbo(macroW, macroH)) return false;
        if (!ensureReduceProgram(fmt) || !ensureDemosaicProgram()) return false;
        // Pass 1: RAW -> Bayer (macro res) into mBayerFbo.
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, mBayerFbo);
        GLES20.glViewport(0, 0, macroW, macroH);
        GLES20.glDisable(GLES20.GL_BLEND);
        GLES20.glUseProgram(mReduceProgram);
        GLES20.glUniform1i(uRedRaw, 0);
        GLES20.glUniform2f(uRedRawSize, mPendingHwW, mPendingHwH);
        float texW = fmt == 2 ? mPendingHwW : mPendingHwW * 1.25f;
        GLES20.glUniform2f(uRedTexSize, texW, mPendingHwH);
        GLES20.glUniform1i(uRedPhase, mRawHwPhase);
        float[] blk3 = mRawHwBlack3;
        GLES20.glUniform3f(uRedBlack, blk3[0], blk3[1], blk3[2]);
        GLES20.glUniform1f(uRedWhite, mRawHwWhite);
        float[] wb = mRawHwWB;
        GLES20.glUniform3f(uRedWB, wb[0], wb[1], wb[2]);
        GLES20.glUniform1i(uRedBin, bin);
        float[] neutral = mRawHwNeutral;
        GLES20.glUniform3f(uRedNeutral, neutral[0], neutral[1], neutral[2]);
        bindQuadAttributes(mReduceProgram);
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, mRawHwTex);
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4);
        // Pass 2: Bayer demosaic -> target FBO (macro res, = vw/vh here).
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, targetFbo);
        GLES20.glViewport(0, 0, vw, vh);
        GLES20.glUseProgram(mRawHwProgram);
        GLES20.glUniform1i(uVfBayer, 0);
        GLES20.glUniform2f(uVfBayerSize, macroW, macroH);
        GLES20.glUniform2f(uVfCropFrac, mHwCropFracX, mHwCropFracY);
        GLES20.glUniform2f(uVfCropCenterUv, mRawHwFocusX, mRawHwFocusY);
        GLES20.glUniform1i(uVfPhase, mRawHwPhase);
        if (uVfCCM >= 0) GLES20.glUniformMatrix3fv(uVfCCM, 1, false, mRawHwCCM, 0);
        GLES20.glUniform1i(uVfRot, (mRawHwRotationDeg / 90) & 3);
        GLES20.glUniform1f(uVfMirror, mMirrorPreview ? 1f : 0f);
        uploadPendingShading();
        if (mShadingTex != 0) {
            GLES20.glUniform1f(uVfShadingOn, 1f);
            GLES20.glUniform2f(uVfShadingGrid, mPendingShadingCols, mPendingShadingRows);
        } else {
            GLES20.glUniform1f(uVfShadingOn, 0f);
        }
        if (uVfShading >= 0) GLES20.glUniform1i(uVfShading, 1);
        bindQuadAttributes(mRawHwProgram);
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, mBayerTex);
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4);
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0);
        mLastHwPassNs = System.nanoTime() - legacyT0;
        mHwFboValid = true;
        mHwContentVersion++;
        mRenderedConfigVersion = mHwConfigVersion;
        return true;
    }

    public void setMirror(boolean mirrorPreview) {
        mPendingMirror = mirrorPreview;
        mMirrorPending = true;
    }

    private int getPeakEnabled() {
        int focusPeakSetting = PhotonCamera.getSettings().focusPeak;
        if (focusPeakSetting == 1) {
            return 1; // On
        } else if (focusPeakSetting == 2) {
            // Auto: show peaking when manual focus mode is active OR when focus parameter
            // is selected via UI
            if (mManualModeConsole != null) {
                return (mManualModeConsole.isManualFocusModeActive() || mManualModeConsole.isFocusParameterSelected())
                        ? 1
                        : 0;
            }
            return 0;
        }
        return 0; // Off
    }

    public void setOrientation(int or) {
        mPendingOrientation = or;
        mOrientationPending = true;
    }

    /**
     * Applies a transform queued by {@link #setOrientation(int)} or
     * {@link #setMirror(boolean)}. Must run on the GL thread and only once the
     * texture has just been updated with a frame from the camera that transform
     * belongs to.
     */
    private void applyPendingTransform() {
        if (mOrientationPending) {
            android.opengl.Matrix.setRotateM(mTexRotateMatrix, 0,
                    mPendingOrientation, 0f, 0f, 1f);
            mOrientationPending = false;
        }
        if (mMirrorPending) {
            mMirrorPreview = mPendingMirror;
            mMirrorPending = false;
        }
    }

    public void setTransform(@NonNull android.graphics.Matrix matrix) {
        Log.d("MainRenderer", "setTransform: " + matrix + " " + Arrays.toString(mTexRotateMatrix));
        matrix.getValues(mTexRotateMatrix);
    }

    RectF mLastImageRect = new RectF();
    RectF inputRect = new RectF();

    public void scale(int in_width, int in_height, int out_width, int out_height, int rotation) {
        int difw = out_width - in_width;
        int difh = out_height - in_height;

        inputRect.left = (int) (difw / 2);
        inputRect.top = (int) (difh / 2);
        inputRect.right = in_width;
        inputRect.bottom = in_height;
        if (mLastImageRect != inputRect) {
            GLES20.glViewport((int) inputRect.left, (int) inputRect.top, (int) inputRect.width(),
                    (int) inputRect.height());

            mLastImageRect.set(inputRect);
        }

    }
}