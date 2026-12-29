//
// Created by eszdman on 19.11.2026.
//

package com.particlesdevs.photoncamera.processing.processor;

import android.content.res.AssetManager;
import android.graphics.Point;
import android.util.Pair;
import androidx.annotation.Keep;
import com.particlesdevs.photoncamera.app.PhotonCamera;
import com.particlesdevs.photoncamera.processing.GyroAlignment;
import com.particlesdevs.photoncamera.processing.ImageFrame;
import com.particlesdevs.photoncamera.processing.postpipeline.PostPipeline;
import com.particlesdevs.photoncamera.processing.render.Parameters;
import com.particlesdevs.photoncamera.settings.DynamicNoiseStore;
import com.particlesdevs.photoncamera.settings.HotPixelStore;
import com.particlesdevs.photoncamera.settings.TunableSettingsAdapter;
import com.particlesdevs.photoncamera.util.Allocator;
import com.particlesdevs.photoncamera.util.Log;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;

// One synchronous capture. JNI borrows the direct buffers only for the duration of each call.
@Keep
public final class KomputeBurst {
    private final ArrayList<ImageFrame> frames;
    private final Parameters params;
    ByteBuffer bayer;
    long fusedHandle;
    private boolean fusedRequested;
    private boolean fusedSkipHost;
    private ByteBuffer kernels;
    private final java.util.ArrayList<ByteBuffer> remosaicBuffers = new java.util.ArrayList<>();
    // Bounded pool for parallel per-frame remosaic in collect(): the native
    // kernel's scratch is thread-local, so frames remosaic concurrently
    // with identical output. Daemon threads, app-lifetime.
    private static final java.util.concurrent.ExecutorService REMOSAIC_POOL =
            java.util.concurrent.Executors.newFixedThreadPool(2, r -> {
                Thread t = new Thread(r, "Remosaic");
                t.setDaemon(true);
                return t;
            });
    private Point kernelSize;
    private float kernelSigma;

    private KomputeBurst(ArrayList<ImageFrame> frames, Parameters params) {
        this.frames = frames;
        this.params = params;
    }

    static KomputeBurst merge(ArrayList<ImageFrame> frames, Parameters params) {
        return merge(frames, params, null);
    }

    static KomputeBurst merge(ArrayList<ImageFrame> frames, Parameters params, Object replayDiagnostics) {
        KomputeBurst shot = new KomputeBurst(frames, params);
        try {
            shot.run(replayDiagnostics);
            return shot;
        } catch (LinkageError e) {
            throw new IllegalStateException("Native ESD4D is unavailable", e);
        } finally {
            for (ImageFrame frame : frames) if (frame.buffer != null) frame.close();
        }
    }

    // Fused merge->post handoff: when the native fused merge succeeds, the
    // merged planes stay GPU-resident under fusedHandle for post to consume
    // directly. Frames deliberately stay open here so a post failure can
    // retry the host merge; the caller must closeFrames() when done.
    // skipHost asks native to skip materializing the host Bayer buffer
    // (only valid when no RAW save needs it).
    static KomputeBurst mergeFused(ArrayList<ImageFrame> frames, Parameters params, boolean skipHost) {
        KomputeBurst shot = new KomputeBurst(frames, params);
        shot.fusedRequested = true;
        shot.fusedSkipHost = skipHost;
        try {
            shot.run(null);
            return shot;
        } catch (LinkageError e) {
            throw new IllegalStateException("Native ESD4D is unavailable", e);
        } finally {
            if (shot.fusedHandle == 0) {
                for (ImageFrame frame : frames) if (frame.buffer != null) frame.close();
            }
        }
    }

    void closeFrames() {
        for (ImageFrame frame : frames) if (frame.buffer != null) frame.close();
    }

    void releaseFusedHandle() {
        if (fusedHandle != 0) {
            releaseFused(fusedHandle);
            fusedHandle = 0;
        }
    }

    /** Re-run the merge on the host path (fused post failed); frames must still be open. */
    void mergeHostRetry() {
        fusedRequested = false;
        fusedHandle = 0;
        run(null);
    }

    private void run(Object replayDiagnostics) {
        long prepareStart = android.os.SystemClock.elapsedRealtimeNanos();
        int pixels = Math.multiplyExact(params.rawSize.x, params.rawSize.y);
        for (ImageFrame f : frames) {
            if (f.width != params.rawSize.x || f.height != params.rawSize.y || f.buffer == null ||
                    !f.buffer.isDirect() || f.packedBits < 0 || f.packedBits > 16 ||
                    (f.packedBits == 0 && f.buffer.capacity() != 2L * pixels) ||
                    (f.packedBits != 0 && (f.fp16 || f.buffer.capacity() < (pixels * (long)f.packedBits + 7) / 8)))
                throw new IllegalArgumentException("Invalid RAW buffer for frame " + f.number);
        }
        System.loadLibrary("ncnnMl");
        double[] tuning = TunableSettingsAdapter.mergePacket(PhotonCamera.getSettingsManagerStatic().getDefaultPreferences().getAll());
        double s = 0, o = 0;
        for (Pair<Double,Double> n : params.noiseModeler.baseModel) { s += n.first; o += n.second; }
        boolean success = false;
        boolean quad = Parameters.isQuadSensorMode(params.effectiveSensorMode)
                && (params.rawSize.x & 1) == 0 && (params.rawSize.y & 1) == 0;
        try {
            long prepareNs = android.os.SystemClock.elapsedRealtimeNanos() - prepareStart;
            long mergeStartNs = System.nanoTime();
            int mergeW = params.rawSize.x;
            int mergeH = params.rawSize.y;
            String nativeStages;
            if (fusedRequested && replayDiagnostics == null) {
                long handle = mergeFused(mergeW, mergeH, params.cfaPattern, params.whiteLevel, params.blackLevel,
                        s/3, o/3, params.binned,
                        tuning,
                        PhotonCamera.getAppContext().getCacheDir().getAbsolutePath(), PhotonCamera.getAppContext().getAssets(), replayDiagnostics, fusedSkipHost);
                if (handle != 0) {
                    fusedHandle = handle;
                    nativeStages = fusedStages(handle);
                } else {
                    nativeStages = mergeWithTunables(mergeW, mergeH, params.cfaPattern, params.whiteLevel, params.blackLevel,
                            s/3, o/3, params.binned,
                            tuning,
                            PhotonCamera.getAppContext().getCacheDir().getAbsolutePath(), PhotonCamera.getAppContext().getAssets(), replayDiagnostics);
                }
            } else {
                nativeStages = mergeWithTunables(mergeW, mergeH, params.cfaPattern, params.whiteLevel, params.blackLevel,
                        s/3, o/3, params.binned,
                        tuning,
                        PhotonCamera.getAppContext().getCacheDir().getAbsolutePath(), PhotonCamera.getAppContext().getAssets(), replayDiagnostics);
            }
            for (java.nio.ByteBuffer rem : remosaicBuffers) Allocator.free(rem);
            remosaicBuffers.clear();

            params.mergeStages = String.format(java.util.Locale.US, " javaSetup=%.1f", prepareNs / 1e6) + nativeStages;
            Log.d("CaptureTiming", "Vulkan merge wall ms (" + frames.size() + " frames)" + params.mergeStages);
            success = true;
        } finally {
            if (!success) {
                if (bayer != null) Allocator.free(bayer);
                releaseKernels();
                for (java.nio.ByteBuffer rem : remosaicBuffers) Allocator.free(rem);
                remosaicBuffers.clear();
            }
        }
    }

    private native String mergeWithTunables(int w, int h, int cfa, int white, float[] black, double s, double o,
            boolean binned, double[] tunables, String cache, AssetManager assets, Object replayDiagnostics);
    private native long mergeFused(int w, int h, int cfa, int white, float[] black, double s, double o,
            boolean binned, double[] tunables, String cache, AssetManager assets, Object replayDiagnostics, boolean skipHost);
    private static native String fusedStages(long handle);
    private static native void releaseFused(long handle);
    private static native void nativeRemosaicQuad(java.nio.ByteBuffer in, int bits, boolean fp16,
            java.nio.ByteBuffer out, int w, int h, int phase, float gainR, float gainG, float gainB);

    /** GPU compute remosaic (zero-copy on unified memory); false = CPU fallback. */
    /** Free the GPU remosaic tensor cache at burst end (no cross-shot retention). */
    private static native void nativeReleaseRemosaicQuadTensors();

    private static native boolean nativeRemosaicQuadGpu(java.nio.ByteBuffer in, int bits, boolean fp16,
            java.nio.ByteBuffer out, int w, int h, int phase, float gainR, float gainG, float gainB,
            String cacheDir);

    // Pipelined remosaic stages over two native tensor sessions (slots):
    // submitAB records+submits A+B without waiting, finishC awaits and runs
    // C, copyOut copies the mosaic into the output buffer.
    private static native boolean nativeRemosaicQuadSubmitAB(int slot, java.nio.ByteBuffer in, int bits,
            boolean fp16, int w, int h, int phase, String cacheDir);
    private static native boolean nativeRemosaicQuadFinishC(int slot, int phase,
            float gainR, float gainG, float gainB, String cacheDir);
    private static native boolean nativeRemosaicQuadCopyOut(java.nio.ByteBuffer out, int slot, int w, int h);

    // 0 = untried, 1 = GPU ok, -1 = GPU failed (CPU kernel permanently).
    private static int sGpuRemosaicState = 0;

    private static native boolean nativeProbeRawGpuAlloc(int w, int h, int ahbFormat, int usage);

    /**
     * Test-allocates one RAW buffer with the given gralloc format/usage
     * (RAW viewfinder GPU-reader pre-flight). Library-load failure is
     * reported as "unknown" (true) so the caller keeps today's behavior
     * and the frame-starvation watchdog remains the safety net.
     */
    public static boolean probeRawGpuAlloc(int w, int h, int ahbFormat, int usage) {
        try {
            System.loadLibrary("ncnnMl");
            return nativeProbeRawGpuAlloc(w, h, ahbFormat, usage);
        } catch (UnsatisfiedLinkError e) {
            return true;
        }
    }

    /** ESD4D writes normalized fp16. */
    boolean outputIsF16 = true;    private static native void add(long burst, ByteBuffer raw, int bits, boolean fp16, float exposure,
            int iso, long exposureNs, int x, int y, boolean binned, float[] homography);

    /** Remosaic one quad frame to a Bayer mosaic (single-frame path). */
    static ByteBuffer remosaicSingle(ImageFrame frame, Parameters params) {
        System.loadLibrary("ncnnMl");
        ByteBuffer rem = Allocator.allocate(Math.multiplyExact(frame.width, frame.height) * 2);
        nativeRemosaicQuad(frame.buffer, frame.packedBits, frame.fp16, rem, frame.width, frame.height,
                Parameters.quadPhaseForCrop(params.effectiveSensorMode, frame.cropOriginX, frame.cropOriginY),
                params.quadDetailGainR, params.quadDetailGainG, params.quadDetailGainB);
        return rem;
    }

    private String hotPixelDirectory() {
        ImageFrame ref = frames.get(0);
        return HotPixelStore.profileDirectory(params.physicalID, ref.sourceWidth, ref.sourceHeight);
    }

    // Pipelined remosaic work item handed from producer to collect thread.
    // slot >= 0: native session whose C stage is done; copy-out pending.
    // slot < 0: rem buffer already filled (CPU remosaic).
    private static final class RemWork {
        java.nio.ByteBuffer rem;
        int slot;
        final ImageFrame src;
        final int phase;
        RemWork(java.nio.ByteBuffer rem, int slot, ImageFrame src, int phase) {
            this.rem = rem;
            this.slot = slot;
            this.src = src;
            this.phase = phase;
        }
    }

    // Producer-side: run stage C for a submitted pipelined frame. On any
    // failure the frame is redone with the CPU kernel (slot cleared).
    private RemWork finishRemWork(RemWork pending,
                                  java.util.concurrent.ArrayBlockingQueue<Integer> freeSlots) {
        boolean ok = false;
        try {
            ok = nativeRemosaicQuadFinishC(pending.slot, pending.phase,
                    params.quadDetailGainR, params.quadDetailGainG, params.quadDetailGainB,
                    PhotonCamera.getAppContext().getCacheDir().getAbsolutePath());
        } catch (Throwable ignored) {
        }
        if (!ok) {
            nativeRemosaicQuad(pending.src.buffer, pending.src.packedBits, pending.src.fp16,
                    pending.rem, pending.src.width, pending.src.height, pending.phase,
                    params.quadDetailGainR, params.quadDetailGainG,
                    params.quadDetailGainB);
            freeSlots.offer(pending.slot);
            pending.slot = -1;
            sGpuRemosaicState = -1;
        }
        return pending;
    }

    private void collect(long burst, boolean useGyro) {
        ImageFrame ref = frames.get(0);
        // Packed10 frames are borrowed by native code as spans (zero-copy);
        // their buffers must stay alive until the burst finishes, so collect
        // never closes frames -- merge()'s finally block does.
        boolean quad = Parameters.isQuadSensorMode(params.effectiveSensorMode);
        // Parallel remosaic pre-pass for multi-frame quad bursts (see
        // remosaicFramesParallel): null when not applicable.
        java.nio.ByteBuffer[] preRem = (quad && sGpuRemosaicState < 0) ? remosaicFramesParallel(ref) : null;
        // Pipelined GPU remosaic: a producer thread remosaics frame i+1
        // while this thread add()s frame i (the JNI remosaic is
        // synchronous, so without this the two costs serialize). GPU
        // submission stays serialized by the native remosaic mutex.
        final java.util.concurrent.ArrayBlockingQueue<RemWork> remQueue =
                (quad && preRem == null && frames.size() > 1)
                        ? new java.util.concurrent.ArrayBlockingQueue<>(2) : null;
        final RemWork remPoison = new RemWork(null, -1, null, 0);
        // Free native remosaic sessions (submitAB slots) for the pipelined
        // producer/consumer below.
        final java.util.concurrent.ArrayBlockingQueue<Integer> freeSlots =
                new java.util.concurrent.ArrayBlockingQueue<>(2);
        freeSlots.add(0);
        freeSlots.add(1);
        final java.util.concurrent.atomic.AtomicReference<Throwable> remError =
                new java.util.concurrent.atomic.AtomicReference<>();
        Thread remProducer = null;
        if (remQueue != null) {
            remProducer = new Thread(() -> {
                RemWork pending = null;
                try {
                    for (ImageFrame f : frames) {
                        java.nio.ByteBuffer rem = Allocator.allocate(
                                Math.multiplyExact(f.width, f.height) * 2);
                        int phase = Parameters.quadPhaseForCrop(params.effectiveSensorMode,
                                f.cropOriginX, f.cropOriginY);
                        boolean submitted = false;
                        if (sGpuRemosaicState >= 0) {
                            Integer slotBox = freeSlots.take();
                            boolean gpuOk = false;
                            try {
                                gpuOk = nativeRemosaicQuadSubmitAB(slotBox, f.buffer, f.packedBits, f.fp16,
                                        f.width, f.height, phase,
                                        PhotonCamera.getAppContext().getCacheDir().getAbsolutePath());
                            } catch (Throwable t) {
                                gpuOk = false;
                            }
                            if (gpuOk) {
                                sGpuRemosaicState = 1;
                                submitted = true;
                                // Frame i's A+B is queued on the GPU behind
                                // frame i-1's; finish i-1 now so its C runs
                                // right after its own A+B completes.
                                if (pending != null) remQueue.put(finishRemWork(pending, freeSlots));
                                pending = new RemWork(rem, slotBox, f, phase);
                            } else {
                                freeSlots.put(slotBox);
                                sGpuRemosaicState = -1;
                            }
                        }
                        if (!submitted) {
                            nativeRemosaicQuad(f.buffer, f.packedBits, f.fp16, rem,
                                    f.width, f.height, phase,
                                    params.quadDetailGainR, params.quadDetailGainG,
                                    params.quadDetailGainB);
                            if (pending != null) {
                                remQueue.put(finishRemWork(pending, freeSlots));
                                pending = null;
                            }
                            remQueue.put(new RemWork(rem, -1, f, phase));
                        }
                    }
                    if (pending != null) remQueue.put(finishRemWork(pending, freeSlots));
                } catch (Throwable t) {
                    remError.set(t);
                } finally {
                    try {
                        remQueue.put(remPoison);
                    } catch (InterruptedException e) {
                        Thread.currentThread().interrupt();
                    }
                }
            }, "remosaic-producer");
            remProducer.setDaemon(true);
            remProducer.start();
        }
        int frameIndex = 0;
        for (ImageFrame frame : frames) {
            float[] h = useGyro && frame != ref ? GyroAlignment.between(ref, frame, params) : null;
            java.nio.ByteBuffer srcBuf = frame.buffer;
            int srcBits = frame.packedBits;
            boolean srcFp16 = frame.fp16;
            boolean srcBinned = frame.binned;
            int frameCropX = frame.cropOriginX;
            int frameCropY = frame.cropOriginY;
            float[] frameHomography = h == null ? null : GyroAlignment.columnMajor(h);
            if (quad) {
                // Per-frame remosaic (quad -> Bayer mosaic), then the
                // pre-existing ESD4D merge + Bayer processing apply unchanged.
                // GPU compute first (serialized on the GPU queue); CPU kernel
                // (parallel pre-pass or inline) is the fallback.
                java.nio.ByteBuffer rem;
                boolean gpuOk = false;
                if (remQueue != null) {
                    RemWork item;
                    try {
                        item = remQueue.take();
                    } catch (InterruptedException e) {
                        Thread.currentThread().interrupt();
                        throw new IllegalStateException("remosaic producer interrupted", e);
                    }
                    if (item == remPoison) {
                        throw new IllegalStateException("remosaic producer failed", remError.get());
                    }
                    rem = item.rem;
                    if (item.slot >= 0) {
                        boolean copied = false;
                        try {
                            copied = nativeRemosaicQuadCopyOut(rem, item.slot,
                                    item.src.width, item.src.height);
                        } catch (Throwable ignored) {
                        }
                        freeSlots.offer(item.slot);
                        if (!copied) {
                            nativeRemosaicQuad(item.src.buffer, item.src.packedBits, item.src.fp16, rem,
                                    item.src.width, item.src.height, item.phase,
                                    params.quadDetailGainR, params.quadDetailGainG,
                                    params.quadDetailGainB);
                        }
                    }
                } else if (sGpuRemosaicState >= 0) {
                    rem = Allocator.allocate(Math.multiplyExact(frame.width, frame.height) * 2);
                    try {
                        gpuOk = nativeRemosaicQuadGpu(srcBuf, srcBits, srcFp16, rem, frame.width, frame.height,
                                Parameters.quadPhaseForCrop(params.effectiveSensorMode, frameCropX, frameCropY),
                                params.quadDetailGainR, params.quadDetailGainG, params.quadDetailGainB,
                                PhotonCamera.getAppContext().getCacheDir().getAbsolutePath());
                    } catch (Throwable t) {
                        gpuOk = false;
                    }
                    if (gpuOk) {
                        sGpuRemosaicState = 1;
                    } else {
                        sGpuRemosaicState = -1;
                        nativeRemosaicQuad(srcBuf, srcBits, srcFp16, rem, frame.width, frame.height,
                                Parameters.quadPhaseForCrop(params.effectiveSensorMode, frameCropX, frameCropY),
                                params.quadDetailGainR, params.quadDetailGainG, params.quadDetailGainB);
                    }
                } else if (preRem != null) {
                    rem = preRem[frameIndex];
                } else {
                    rem = Allocator.allocate(Math.multiplyExact(frame.width, frame.height) * 2);
                    nativeRemosaicQuad(srcBuf, srcBits, srcFp16, rem, frame.width, frame.height,
                            Parameters.quadPhaseForCrop(params.effectiveSensorMode, frameCropX, frameCropY),
                            params.quadDetailGainR, params.quadDetailGainG, params.quadDetailGainB);
                }
                remosaicBuffers.add(rem);
                srcBuf = rem;
                srcBits = 0;
                srcFp16 = false;
                srcBinned = false;
            }
            add(burst, srcBuf, srcBits, srcFp16, frame.pair.layerMpy,
                    frame.pair.iso, frame.pair.exposure, frameCropX, frameCropY, srcBinned,
                    frameHomography);
            frameIndex++;
        }
        if (remProducer != null) {
            // Drain any undelivered buffers so the producer can finish,
            // then join it before the native tensor-cache release below.
            try {
                boolean done = false;
                while (!done) {
                    RemWork r = remQueue.poll(100, java.util.concurrent.TimeUnit.MILLISECONDS);
                    if (r == remPoison || (r == null && !remProducer.isAlive())) done = true;
                }
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
            try {
                remProducer.join();
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
        }
        // GPU remosaic tensors are burst-scoped: free them now (~700MB at
        // 50MP) so nothing is retained between shots; the next burst
        // reallocates once and reuses across its frames. Best-effort: the
        // library may not be loaded on paths that never touched the GPU.
        if (quad) {
            try {
                nativeReleaseRemosaicQuadTensors();
            } catch (Throwable ignored) {
            }
        }
    }

    /**
     * Parallel per-frame quad remosaic for multi-frame bursts: per-frame
     * remosaic dominates collect time and frames are independent; the
     * native kernel's scratch is thread-local so 2 frames remosaic at
     * once with identical output. Gated by frame count and a scratch-RAM
     * budget (~23 B/px/thread across the kernel's planes). Returns null
     * when not applicable (caller falls back to sequential remosaic).
     * Results land in indexed slots so sequential add() order is unchanged.
     */
    private java.nio.ByteBuffer[] remosaicFramesParallel(ImageFrame ref) {
        if (frames.size() < 4) return null;
        long pxCount = (long) ref.width * ref.height;
        if (pxCount <= 0 || pxCount >= 60_000_000L) return null;
        final java.nio.ByteBuffer[] preRem = new java.nio.ByteBuffer[frames.size()];
        java.util.List<java.util.concurrent.Future<?>> futs = new java.util.ArrayList<>(frames.size());
        for (int pi = 0; pi < frames.size(); pi++) {
            final int fi = pi;
            final ImageFrame pf = frames.get(fi);
            futs.add(REMOSAIC_POOL.submit(() -> {
                java.nio.ByteBuffer rem = Allocator.allocate(Math.multiplyExact(pf.width, pf.height) * 2);
                nativeRemosaicQuad(pf.buffer, pf.packedBits, pf.fp16, rem, pf.width, pf.height,
                        Parameters.quadPhaseForCrop(params.effectiveSensorMode, pf.cropOriginX, pf.cropOriginY),
                        params.quadDetailGainR, params.quadDetailGainG, params.quadDetailGainB);
                preRem[fi] = rem;
                return null;
            }));
        }
        for (java.util.concurrent.Future<?> f : futs) {
            try { f.get(); } catch (Exception e) { throw new IllegalStateException("remosaic failed", e); }
        }
        return preRem;
    }

    private double[] calibration(boolean commit, double s, double o, float confidence) {
        if (Parameters.isQuadSensorMode(params.effectiveSensorMode)) {
            // ESD4D fits noise from remosaiced frames whose correlated noise
            // biases sigma low; never read/write the adaptive store for quad
            // (a polluted store silently weakens merge weights + denoise).
            double ss = 0, oo = 0;
            int cnt = 0;
            if (params.noiseModeler != null && params.noiseModeler.baseModel != null) {
                for (Pair<Double, Double> bp : params.noiseModeler.baseModel) {
                    if (bp != null && bp.first != null && bp.second != null) {
                        ss += bp.first;
                        oo += bp.second;
                        cnt++;
                    }
                }
            }
            if (cnt > 0) {
                // Remosaiced mosaic noise variance is ~0.65x native (measured
                // across ISOs from merged DNG flats); scale static model.
                final double alpha = 0.65;
                return new double[]{ss / cnt * alpha, oo / cnt * alpha};
            }
            commit = false;
        }
        DynamicNoiseStore store = DynamicNoiseStore.dynamicNoiseStore;
        ImageFrame reference = frames.get(0);
        // A dropped result may have borrowed the last AE pair. Never train on it.
        if (reference.frameGyro == null || !reference.frameGyro.hasSensorExposure()) return null;
        DynamicNoiseStore.NoiseEstimate n = commit
                ? store.commitAndGet(params.noiseProfile(), reference.pair.iso,
                        s, o, reference.pair.exposure / 1e9, confidence)
                : store.getEstimate(params.noiseProfile(), reference.pair.iso);
        return n == null ? null : new double[]{n.s, n.o};
    }

    private ByteBuffer allocateBayer(int bytes) {
        bayer = Allocator.allocate(bytes);
        return bayer;
    }

    private ByteBuffer allocateKernels(int w, int h, float sigma) {
        kernelSigma = sigma;
        kernelSize = new Point(w,h);
        kernels = Allocator.allocate(Math.multiplyExact(Math.multiplyExact(w,h), 8));
        return kernels;
    }

    private void appliedNoise(double s, double o) {
        java.util.Arrays.fill(params.noiseModeler.baseModel, new Pair<>(s,o));
        params.noiseModeler.setAdaptiveMpy(1);
    }

    void handOffKernels(PostPipeline pipeline) {
        if (kernels == null) return;
        pipeline.kernelParams = kernels.order(ByteOrder.nativeOrder()).asShortBuffer();
        pipeline.kernelParamsSize = kernelSize;
        pipeline.kernelSigma = kernelSigma;
        pipeline.kernelParamsBase = kernels;
        kernels = null;
    }

    void releaseKernels() {
        if (kernels != null) Allocator.free(kernels);
        kernels = null;
    }
}
