package com.particlesdevs.photoncamera.processing;

import android.hardware.camera2.CameraCharacteristics;
import android.media.Image;
import android.os.AsyncTask;
import com.particlesdevs.photoncamera.util.Log;

import com.particlesdevs.photoncamera.R;
import com.particlesdevs.photoncamera.api.CameraMode;
import com.particlesdevs.photoncamera.app.PhotonCamera;
import com.particlesdevs.photoncamera.capture.CaptureController;

public class RAW16Saver extends DefaultSaver{
    private static final String TAG = "RAW16Saver";
    public RAW16Saver(ProcessingEventsListener processingEventsListener) {
        super(processingEventsListener);
    }

    /**
     * Packs a burst frame at arrival so the pack phase moves off the
     * processing critical path into sensor-readout gaps. Fail-safe:
     * HdrxProcessor's own pack loop still handles any unpacked leftovers,
     * and a failed pack keeps the 16-bit buffer untouched.
     */
    private static void packBurstAtArrival(ImageFrame frame) {
        if (frame == null || PhotonCamera.getSettings().getActiveFrameCount() <= 1) return;
        int whiteLevel = 0;
        try {
            CameraCharacteristics chars = CaptureController.mCameraCharacteristics;
            if (chars != null) {
                Integer wl = chars.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL);
                if (wl != null) whiteLevel = wl;
            }
        } catch (Exception ignored) {
        }
        ImageFrame.packBurstAtArrival(frame, whiteLevel, PhotonCamera.DEBUG);
        if (PhotonCamera.DEBUG) Log.d(TAG, "arrival pack: bits=" + frame.packedBits);
    }

    public void addImage(Image image) {
        switch (PhotonCamera.getSettings().selectedMode) {
            case RAWVIDEO:
                Log.d(TAG, "rawvideoaddImage: " + this + " " + mRawVideoProcessor);
                mRawVideoProcessor.videoCycle(image);
                //image.close();
                bufferLock = false;
                break;
            case UNLIMITED:
                Log.d(TAG, "unlimitedaddImage: " + this + " " + mUnlimitedProcessor);
                try {
                    mUnlimitedProcessor.unlimitedCycle(image);
                } finally {
                    image.close();
                    bufferLock = false;
                }
                break;
            default:
                // Parallel arrival copy: the ImageReader listener thread
                // must not serialize copy+pack against HAL delivery and
                // capture callbacks (one slow thread stalls the whole
                // pipeline at large frame counts / full-res quad). Copy
                // and pack on the bounded ZSL copy pool; the saver owns
                // the Image until the task closes it. Frames may land in
                // IMAGE_BUFFER out of order — downstream sorts by
                // timestamp and pairs gyro/exposures by timestamp.
                if (PhotonCamera.getSettings().getActiveFrameCount() > 1) {
                    CaptureController.ZSL_COPY_POOL.execute(() -> {
                        try {
                            ImageFrame arrived = getFrame(image);
                            packBurstAtArrival(arrived);
                            if (arrived != null) {
                                synchronized (IMAGE_BUFFER) {
                                    IMAGE_BUFFER.add(arrived);
                                }
                            }
                        } finally {
                            image.close();
                            bufferLock = false;
                        }
                    });
                    break;
                }
                Log.d(TAG, "start buffer size:" + IMAGE_BUFFER.size());
                image.getFormat();
                /*while (bufferLock){
                    try {
                        Thread.sleep(1);
                    } catch (InterruptedException ignored) {}
                }*/
                ImageFrame arrived = getFrame(image);
                packBurstAtArrival(arrived);
                IMAGE_BUFFER.add(arrived);
                image.close();
                bufferLock = false;
        }
    }
}
