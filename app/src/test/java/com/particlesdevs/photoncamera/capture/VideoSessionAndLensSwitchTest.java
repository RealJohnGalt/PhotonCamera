package com.particlesdevs.photoncamera.capture;

import com.particlesdevs.photoncamera.api.VendorTagUtils;
import com.particlesdevs.photoncamera.settings.TunableKeyManager;

import org.junit.Test;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertSame;
import static org.junit.Assert.assertTrue;

/**
 * Unit tests for lens-switch settle delay, video session-type runtime fallback,
 * and idle-preview filtering of record-only vendor keys.
 */
public class VideoSessionAndLensSwitchTest {

    @Test
    public void isolatedManualLensSwitchAppliesMinSettleFloor() {
        // First switch after cold start (prevCloseMs == 0)
        assertEquals(CaptureController.MANUAL_MIN_SETTLE_MS,
                CaptureController.computeLensSwitchSettleDelayMs(false, 10_000L, 0L, 10_000L));
        // Switch after idle (> MANUAL_BACK_TO_BACK_WINDOW_MS since previous close)
        assertEquals(CaptureController.MANUAL_MIN_SETTLE_MS - 2L,
                CaptureController.computeLensSwitchSettleDelayMs(false, 12_000L, 10_000L, 11_998L));
        // Once the floor has elapsed, delay clamps to 0.
        assertEquals(0L,
                CaptureController.computeLensSwitchSettleDelayMs(false, 12_200L, 10_000L, 12_000L));
    }

    @Test
    public void rapidBackToBackManualLensSwitchAppliesShortSettle() {
        long delay = CaptureController.computeLensSwitchSettleDelayMs(false, 10_300L, 10_000L, 10_290L);
        assertEquals(CaptureController.MANUAL_BACK_TO_BACK_SETTLE_MS - 10L, delay);
    }

    @Test
    public void zoomDrivenLensSwitchKeepsFullDebounceWindow() {
        // Even after idle, pinch-to-zoom sweeps keep the 250ms coalesce window.
        long delay = CaptureController.computeLensSwitchSettleDelayMs(true, 10_005L, 0L, 10_000L);
        assertEquals(245L, delay);
        // Once 250ms have already elapsed since close, delay clamps to 0.
        assertEquals(0L, CaptureController.computeLensSwitchSettleDelayMs(true, 10_300L, 0L, 10_000L));
    }

    @Test
    public void afterVideoRecordingAlwaysEnforcesPostRecordingSettleDelay() {
        assertEquals(CaptureController.POST_RECORDING_SETTLE_MS - 10L,
                CaptureController.computeLensSwitchSettleDelayMs(false, true, 10_010L, 0L, 10_000L));
        assertEquals(CaptureController.POST_RECORDING_SETTLE_MS,
                CaptureController.computeLensSwitchSettleDelayMs(true, true, 10_000L, 0L, 10_000L));
        assertEquals(0L,
                CaptureController.computeLensSwitchSettleDelayMs(false, true, 10_500L, 0L, 10_000L));
    }

    @Test
    public void videoSessionTypeOverrideFallsBackToSensorThenRegular() {
        Set<String> bypassed = new HashSet<>();
        String scope = "back/2560x1440/60";

        int[] first = CaptureController.selectVideoSessionType("32801", 32772, "2", true, scope, bypassed);
        assertEquals(32801, first[0]);
        assertEquals(1, first[1]);

        // Bypassing 32801 degrades cleanly to the per-sensor sessionType (32772)
        bypassed.add(CaptureController.buildVideoSessionFallbackKey("2", true, scope, 32801));
        int[] second = CaptureController.selectVideoSessionType("32801", 32772, "2", true, scope, bypassed);
        assertEquals(32772, second[0]);
        assertEquals(0, second[1]);

        // Bypassing 32772 as well degrades cleanly to SESSION_REGULAR (0)
        bypassed.add(CaptureController.buildVideoSessionFallbackKey("2", true, scope, 32772));
        int[] third = CaptureController.selectVideoSessionType("32801", 32772, "2", true, scope, bypassed);
        assertEquals(0, third[0]);
        assertEquals(0, third[1]);

        // Other scopes remain unaffected
        int[] otherScope = CaptureController.selectVideoSessionType("32801", 32772, "2", true, "back/3840x2160/30", bypassed);
        assertEquals(32801, otherScope[0]);
        assertEquals(1, otherScope[1]);
    }

    @Test
    public void emptyOrInvalidVideoSessionOverrideUsesSensorFallback() {
        int[] empty = CaptureController.selectVideoSessionType("", 32772, "2", false, "back/2560x1440/60", new HashSet<>());
        assertEquals(32772, empty[0]);
        assertEquals(0, empty[1]);

        int[] bad = CaptureController.selectVideoSessionType("not_a_number", 32772, "2", false, "back/2560x1440/60", new HashSet<>());
        assertEquals(32772, bad[0]);
        assertEquals(0, bad[1]);
    }

    @Test
    public void recordOnlyVideoKeysSkippedOnIdlePreviewWithoutMutatingList() {
        VendorTagUtils.TunableKey feature = makeKey("org.quic.camera2.tuning.feature.Feature1Mode", "2");
        VendorTagUtils.TunableKey recordState = makeKey("com.oplus.eis.record.state", "1");
        VendorTagUtils.TunableKey eos = makeKey("com.oplus.custom.video.endofstream", "1");
        List<VendorTagUtils.TunableKey> full = new ArrayList<>();
        full.add(feature);
        full.add(recordState);
        full.add(eos);

        assertFalse(TunableKeyManager.isRecordOnlyVideoKey(feature));
        assertTrue(TunableKeyManager.isRecordOnlyVideoKey(recordState));
        assertTrue(TunableKeyManager.isRecordOnlyVideoKey(eos));

        List<VendorTagUtils.TunableKey> idle = TunableKeyManager.filterForVideoState(full, false);
        assertEquals(1, idle.size());
        assertSame(feature, idle.get(0));
        // Backing JSON list stays untouched for persistence.
        assertEquals(3, full.size());

        List<VendorTagUtils.TunableKey> recording = TunableKeyManager.filterForVideoState(full, true);
        assertEquals(3, recording.size());
        assertSame(recordState, recording.get(1));
    }

    @Test
    public void oplusSdkPackageTagSkippedOnlyForNonZeroOnHdrTenBitVideo() {
        VendorTagUtils.TunableKey sdkOn = makeKey("com.oplus.is.sdk.camera.package", "1");
        VendorTagUtils.TunableKey sdkOff = makeKey("com.oplus.is.sdk.camera.package", "0");
        VendorTagUtils.TunableKey mainMenu = makeKey("com.oplus.camera.is.from.main.menu", "1");
        List<VendorTagUtils.TunableKey> listOn = new ArrayList<>();
        listOn.add(sdkOn);
        listOn.add(mainMenu);

        assertTrue(TunableKeyManager.isIncompatibleWithHdrTenBitVideo(sdkOn));
        assertFalse(TunableKeyManager.isIncompatibleWithHdrTenBitVideo(sdkOff));
        assertFalse(TunableKeyManager.isIncompatibleWithHdrTenBitVideo(mainMenu));

        List<VendorTagUtils.TunableKey> hdrFiltered = TunableKeyManager.filterForVideoState(listOn, true, true);
        assertEquals(1, hdrFiltered.size());
        assertSame(mainMenu, hdrFiltered.get(0));
        // Original list stays intact for JSON persistence.
        assertEquals(2, listOn.size());

        List<VendorTagUtils.TunableKey> sdrFiltered = TunableKeyManager.filterForVideoState(listOn, true, false);
        assertEquals(2, sdrFiltered.size());
        assertSame(sdkOn, sdrFiltered.get(0));

        List<VendorTagUtils.TunableKey> listOff = new ArrayList<>();
        listOff.add(sdkOff);
        listOff.add(mainMenu);
        List<VendorTagUtils.TunableKey> hdrZero = TunableKeyManager.filterForVideoState(listOff, true, true);
        assertEquals(2, hdrZero.size());
        assertSame(sdkOff, hdrZero.get(0));
    }

    @Test
    public void superSteadyTagSkippedWhenEisOffWithoutMutatingList() {
        VendorTagUtils.TunableKey superSteadyOn = makeKey("com.oplus.eis.supersteady.enable", "1");
        VendorTagUtils.TunableKey superSteadyOff = makeKey("com.oplus.eis.supersteady.enable", "0");
        VendorTagUtils.TunableKey mainMenu = makeKey("com.oplus.camera.is.from.main.menu", "1");

        assertTrue(TunableKeyManager.isEisSuperSteadyVideoKey(superSteadyOn));
        assertFalse(TunableKeyManager.isEisSuperSteadyVideoKey(superSteadyOff));
        assertFalse(TunableKeyManager.isEisSuperSteadyVideoKey(mainMenu));

        List<VendorTagUtils.TunableKey> keys = new ArrayList<>();
        keys.add(superSteadyOn);
        keys.add(mainMenu);

        List<VendorTagUtils.TunableKey> eisOff = TunableKeyManager.filterForVideoState(keys, true, true, false);
        assertEquals(1, eisOff.size());
        assertSame(mainMenu, eisOff.get(0));
        // Backing JSON list stays untouched.
        assertEquals(2, keys.size());

        List<VendorTagUtils.TunableKey> eisOn = TunableKeyManager.filterForVideoState(keys, true, true, true);
        assertEquals(2, eisOn.size());
        assertSame(superSteadyOn, eisOn.get(0));
    }

    @Test
    public void sessionAndMatchingKeysIncludesAdvertisedCaptureKeysAndDeduplicates() {
        VendorTagUtils.TunableKey explicitSession = makeKey("com.oplus.camera.is.from.main.menu", "1");
        explicitSession.init = "Session";
        VendorTagUtils.TunableKey dupCapture = makeKey("com.oplus.camera.is.from.main.menu", "1");
        dupCapture.init = "Capture";
        VendorTagUtils.TunableKey matchedCapture = makeKey("com.oplus.eis.record.state", "1");
        matchedCapture.init = "Capture";
        VendorTagUtils.TunableKey disabledCapture = makeKey("com.oplus.eis.supersteady.enable", "1");
        disabledCapture.init = "Capture";
        disabledCapture.enabled = false;
        VendorTagUtils.TunableKey regularCapture = makeKey("org.codeaurora.qcamera3.saturation.use_saturation", "4");
        regularCapture.init = "Capture";

        List<VendorTagUtils.TunableKey> all = new ArrayList<>();
        all.add(dupCapture);
        all.add(explicitSession);
        all.add(matchedCapture);
        all.add(disabledCapture);
        all.add(regularCapture);

        Set<String> available = new HashSet<>();
        available.add("com.oplus.camera.is.from.main.menu");
        available.add("com.oplus.eis.record.state");
        available.add("com.oplus.eis.supersteady.enable");

        List<VendorTagUtils.TunableKey> selected = TunableKeyManager.sessionAndMatchingKeys(all, available);
        assertEquals(2, selected.size());
        assertSame(explicitSession, selected.get(0));
        assertSame(matchedCapture, selected.get(1));
    }

    private static VendorTagUtils.TunableKey makeKey(String name, String value) {
        VendorTagUtils.TunableKey k = new VendorTagUtils.TunableKey();
        k.type = "CaptureRequest";
        k.name = name;
        k.valueType = "int[]";
        k.value = value;
        k.init = "Capture";
        return k;
    }
}
