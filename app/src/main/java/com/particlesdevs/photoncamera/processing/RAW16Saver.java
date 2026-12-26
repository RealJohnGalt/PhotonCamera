package com.particlesdevs.photoncamera.processing;

import android.media.Image;
import com.particlesdevs.photoncamera.util.Log;

import com.particlesdevs.photoncamera.app.PhotonCamera;

public class RAW16Saver extends DefaultSaver{
    private static final String TAG = "RAW16Saver";
    public RAW16Saver(ProcessingEventsListener processingEventsListener) {
        super(processingEventsListener);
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
                try {
                    int white = PhotonCamera.getSettings().getActiveFrameCount() > 1
                            ? ImageFrame.burstWhiteLevel(image.getFormat()) : 0;
                    ImageFrame arrived = getFrame(image, white);
                    if (arrived != null) IMAGE_BUFFER.add(arrived);
                } finally {
                    image.close();
                    bufferLock = false;
                }
        }
    }
}
