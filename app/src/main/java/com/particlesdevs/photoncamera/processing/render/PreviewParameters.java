package com.particlesdevs.photoncamera.processing.render;

import android.graphics.Point;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CaptureRequest;
import android.hardware.camera2.CaptureResult;

import com.particlesdevs.photoncamera.app.PhotonCamera;
import com.particlesdevs.photoncamera.settings.SensorConfigInjector;
import com.particlesdevs.photoncamera.settings.annotations.SensorConfig;

public class PreviewParameters {
    public NoiseModeler noiseModeler;
    private int analogIso;
    public byte cfaPattern;
    /** Effective CFA sensor mode: -1 auto, 0..4 Bayer/MONO, -2..-5 QUAD variants. */
    public int effectiveSensorMode = -1;

    @SensorConfig(title = "Quad Bayer Pattern Override",
            description = "Quad CFA phase for this sensor's full-res Quad Bayer stream. Only applies when the Quad Bayer toggle is ON; AUTO uses metadata/global preference (-1 = auto)",
            entries = {"AUTO", "QUAD RGGB", "QUAD BGGR", "QUAD GRBG", "QUAD GBRG"},
            entryValues = {"-1", "-2", "-3", "-4", "-5"},
            defaultValue = -1
    )
    public int bayerPatternOverride = -1;

    public void FillParameters(CaptureResult result, CameraCharacteristics characteristics) {
        Integer analogue = characteristics.get(CameraCharacteristics.SENSOR_MAX_ANALOG_SENSITIVITY);
        if(analogue != null){
            analogIso = analogue;
        } else analogIso = 100;
        Object ptr = characteristics.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT);
        if (ptr != null) cfaPattern = (byte) (int) ptr;
        String cameraID = PhotonCamera.getSettings().mCameraID;
        String physicalID = cameraID;
        if (cameraID != null && cameraID.contains("-")) {
            physicalID = cameraID.split("-")[1];
        }
        if (physicalID != null) {
            SensorConfigInjector.applyToSensor(physicalID, this);
        }
        int effectiveMode = Parameters.isQuadSensorMode(bayerPatternOverride) && PhotonCamera.getSettings().QuadBayer
                ? bayerPatternOverride
                : PhotonCamera.getSettings().cfaPattern;
        if (Parameters.isQuadSensorMode(effectiveMode) && !PhotonCamera.getSettings().QuadBayer) {
            effectiveMode = -1;
        }
        effectiveSensorMode = effectiveMode;
        if (effectiveMode >= 0) {
            cfaPattern = (byte) effectiveMode;
        } else if (Parameters.isQuadSensorMode(effectiveMode)) {
            cfaPattern = (byte) Parameters.quadBayerPhase(effectiveMode);
        }
    }
    public void FillDynamicParameters(CaptureResult result) {
        noiseModeler = new NoiseModeler( result.get(CaptureResult.SENSOR_NOISE_PROFILE),analogIso,result.get(CaptureResult.SENSOR_SENSITIVITY),cfaPattern,null);

    }
}
