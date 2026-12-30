package com.particlesdevs.photoncamera.settings;

import android.content.Context;
import android.content.SharedPreferences;
import android.hardware.camera2.CaptureRequest;

import androidx.preference.PreferenceManager;

import com.google.gson.Gson;
import com.google.gson.reflect.TypeToken;
import com.particlesdevs.photoncamera.api.VendorTagUtils;
import com.particlesdevs.photoncamera.app.PhotonCamera;
import com.particlesdevs.photoncamera.util.Log;

import java.lang.reflect.Type;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

/**
 * Stores and applies user-defined {@link VendorTagUtils.TunableKey}s per physical sensor.
 * Keys are serialized as JSON under {@code pref_sensorconfig_<sensorId>_tunablekeys}.
 */
public class TunableKeyManager {
    private static final String TAG = "TunableKeyManager";

    /**
     * Pseudo sensor id for the single global video-only tunable list.
     * Stored under {@code pref_sensorconfig_video_tunablekeys} so it shares
     * the same JSON format as per-sensor lists but is isolated from them.
     * This is the SDR list; see {@link #VIDEO_HDR_TUNABLE_ID} for HDR.
     */
    public static final String VIDEO_TUNABLE_ID = "video";

    /**
     * Pseudo sensor id for the global HDR-only tunable list, applied instead
     * of {@link #VIDEO_TUNABLE_ID} whenever HDR video is actually active.
     */
    public static final String VIDEO_HDR_TUNABLE_ID = "video_hdr";

    private TunableKeyManager() {}

    private static String prefKey(String sensorId) {
        return "pref_sensorconfig_" + sensorId + "_tunablekeys";
    }

    public static List<VendorTagUtils.TunableKey> loadKeys(Context context, String sensorId) {
        if (context == null || sensorId == null) return new ArrayList<>();
        SharedPreferences prefs = PreferenceManager.getDefaultSharedPreferences(context);
        String json = prefs.getString(prefKey(sensorId), null);
        if (json == null || json.isEmpty()) return new ArrayList<>();
        try {
            Type listType = new TypeToken<List<VendorTagUtils.TunableKey>>() {}.getType();
            List<VendorTagUtils.TunableKey> keys = new Gson().fromJson(json, listType);
            return keys != null ? keys : new ArrayList<>();
        } catch (Exception e) {
            Log.w(TAG, "Failed to parse tunable keys for sensor " + sensorId, e);
            return new ArrayList<>();
        }
    }

    public static void saveKeys(Context context, String sensorId, List<VendorTagUtils.TunableKey> keys) {
        if (context == null || sensorId == null || keys == null) return;
        SharedPreferences prefs = PreferenceManager.getDefaultSharedPreferences(context);
        prefs.edit().putString(prefKey(sensorId), new Gson().toJson(keys)).apply();
    }

    /**
     * Load the tunable keys for the given physical sensor, apply them to the builder
     * (which tests support and updates flags) and persist the updated status back so
     * the settings UI can show green/red feedback.
     */
    public static void applyTunableKeys(CaptureRequest.Builder builder, String physicalId) {
        Context context = PhotonCamera.getSettingsManagerStatic() != null
                ? PhotonCamera.getSettingsManagerStatic().getContext() : null;
        if (context == null || builder == null || physicalId == null || physicalId.isEmpty()) return;
        List<VendorTagUtils.TunableKey> keys = loadKeys(context, physicalId);
        if (keys.isEmpty()) return;
        VendorTagUtils.applyTunableKeys(builder, keys, physicalId);
        saveKeys(context, physicalId, keys);
    }

    /** Load the video tunable list for a scope (older scopes as fallback). */
    public static List<VendorTagUtils.TunableKey> loadVideoKeys(Context context, boolean selfie,
            String resolution, int fpsMode) {
        return loadScopedVideoKeys(context, false, selfie, resolution, fpsMode);
    }

    /** Save the video tunable list for a scope. */
    public static void saveVideoKeys(Context context, boolean selfie, String resolution, int fpsMode,
            List<VendorTagUtils.TunableKey> keys) {
        saveKeys(context, VideoScope.tunableId(false, selfie, resolution, fpsMode), keys);
    }

    /** Load the HDR video tunable list for a scope (older scopes as fallback). */
    public static List<VendorTagUtils.TunableKey> loadVideoHdrKeys(Context context, boolean selfie,
            String resolution, int fpsMode) {
        return loadScopedVideoKeys(context, true, selfie, resolution, fpsMode);
    }

    /** Save the HDR video tunable list for a scope. */
    public static void saveVideoHdrKeys(Context context, boolean selfie, String resolution, int fpsMode,
            List<VendorTagUtils.TunableKey> keys) {
        saveKeys(context, VideoScope.tunableId(true, selfie, resolution, fpsMode), keys);
    }

    /**
     * Loads the scoped list, falling back to the previous resolution-only scope
     * and then the legacy global list until the scope has been saved once (even
     * if saved empty), so existing values keep applying after the split.
     */
    private static List<VendorTagUtils.TunableKey> loadScopedVideoKeys(Context context,
            boolean hdr, boolean selfie, String resolution, int fpsMode) {
        String scopedId = VideoScope.tunableId(hdr, selfie, resolution, fpsMode);
        if (isStored(context, scopedId)) {
            return loadKeys(context, scopedId);
        }
        String resolutionId = VideoScope.resolutionTunableId(hdr, selfie, resolution);
        if (isStored(context, resolutionId)) {
            return loadKeys(context, resolutionId);
        }
        return loadKeys(context, hdr ? VIDEO_HDR_TUNABLE_ID : VIDEO_TUNABLE_ID);
    }

    /** True when a tunable list was saved at least once for this id. */
    private static boolean isStored(Context context, String sensorId) {
        if (context == null || sensorId == null) return false;
        SharedPreferences prefs = PreferenceManager.getDefaultSharedPreferences(context);
        return prefs.contains(prefKey(sensorId));
    }

    /**
     * Seeds a scope's list from its fallbacks (previous resolution-only scope,
     * then the legacy global list) the first time it is shown or used, so the
     * settings UI and the capture path agree on the keys that apply until the
     * scope is edited.
     */
    public static void seedVideoScope(Context context, boolean hdr, boolean selfie, String resolution,
            int fpsMode) {
        if (context == null) return;
        String scopedId = VideoScope.tunableId(hdr, selfie, resolution, fpsMode);
        if (isStored(context, scopedId)) return;
        saveKeys(context, scopedId, loadScopedVideoKeys(context, hdr, selfie, resolution, fpsMode));
    }

    /**
     * Vendor tags that declare an active recording state to the HAL (for
     * example OPlus EISv3's record-state gate). Sending them during idle video
     * preview when no recorder surface is attached wedges or crashes CamX on
     * OnePlus devices; skipping them while not recording keeps existing JSON
     * configs untouched and applies them as soon as recording starts.
     */
    public static boolean isRecordOnlyVideoKey(VendorTagUtils.TunableKey key) {
        if (key == null || key.name == null) return false;
        return "com.oplus.eis.record.state".equals(key.name)
                || "com.oplus.custom.video.endofstream".equals(key.name);
    }

    /**
     * Vendor tag that makes OPlus ChiX switch from the 10-bit Dolby/HLG video
     * pipeline to an 8-bit-only EISv2 pipeline, failing stream format
     * negotiation (-38) and crashing CamX during RepeatingRequestEnd when a
     * 10-bit HDR surface is configured.
     */
    public static boolean isIncompatibleWithHdrTenBitVideo(VendorTagUtils.TunableKey key) {
        if (key == null || key.name == null) return false;
        if (!"com.oplus.is.sdk.camera.package".equals(key.name)) return false;
        return key.value != null && !"0".equals(key.value.trim());
    }

    /**
     * True for vendor SuperSteady EIS tags that force aggressive preview/video
     * crop even when the user's EIS toggle is OFF.
     */
    public static boolean isEisSuperSteadyVideoKey(VendorTagUtils.TunableKey key) {
        if (key == null || key.name == null) return false;
        if (!"com.oplus.eis.supersteady.enable".equals(key.name)) return false;
        String v = key.value == null ? "" : key.value.trim();
        return !v.isEmpty() && !"0".equals(v);
    }

    /**
     * Filters a video tunable key list for the current recording state without
     * mutating the backing list (returned entries are live references into
     * {@code keys} so support flags still persist when saved).
     */
    public static List<VendorTagUtils.TunableKey> filterForVideoState(
            List<VendorTagUtils.TunableKey> keys, boolean recording) {
        return filterForVideoState(keys, recording, false);
    }

    /**
     * Filters a video tunable key list for the current recording and HDR
     * 10-bit state without mutating the backing list.
     */
    public static List<VendorTagUtils.TunableKey> filterForVideoState(
            List<VendorTagUtils.TunableKey> keys, boolean recording, boolean hdrTenBit) {
        return filterForVideoState(keys, recording, hdrTenBit, true);
    }

    /**
     * Filters a video tunable key list for the current recording, HDR 10-bit,
     * and EIS state without mutating the backing list.
     */
    public static List<VendorTagUtils.TunableKey> filterForVideoState(
            List<VendorTagUtils.TunableKey> keys, boolean recording, boolean hdrTenBit,
            boolean eisEnabled) {
        List<VendorTagUtils.TunableKey> out = new ArrayList<>();
        if (keys == null) return out;
        for (VendorTagUtils.TunableKey key : keys) {
            if (!recording && isRecordOnlyVideoKey(key)) continue;
            if (hdrTenBit && isIncompatibleWithHdrTenBitVideo(key)) continue;
            if (!eisEnabled && isEisSuperSteadyVideoKey(key)) continue;
            out.add(key);
        }
        return out;
    }

    /**
     * Apply the video tunable list of a scope to a video-mode request builder.
     * Callers must gate on video mode; the list itself is resolved from the
     * scope so photo paths are never affected. The current {@code physicalId}
     * is still passed through for per-camera {@code setPhysicalCameraKey}
     * application.
     *
     * @param hdrActive true to apply the HDR list, false for the SDR list.
     */
    public static void applyVideoTunableKeys(CaptureRequest.Builder builder, String physicalId,
            boolean hdrActive, boolean selfie, String resolution, int fpsMode) {
        applyVideoTunableKeys(builder, physicalId, hdrActive, selfie, resolution, fpsMode, true);
    }

    /**
     * Apply the video tunable list of a scope to a video-mode request builder,
     * omitting record-only vendor tags while {@code recording} is false.
     */
    public static void applyVideoTunableKeys(CaptureRequest.Builder builder, String physicalId,
            boolean hdrActive, boolean selfie, String resolution, int fpsMode, boolean recording) {
        applyVideoTunableKeys(builder, physicalId, hdrActive, selfie, resolution, fpsMode,
                recording, true);
    }

    /**
     * Apply the video tunable list of a scope to a video-mode request builder,
     * omitting record-only vendor tags while {@code recording} is false and
     * SuperSteady EIS tags while {@code eisEnabled} is false.
     */
    public static void applyVideoTunableKeys(CaptureRequest.Builder builder, String physicalId,
            boolean hdrActive, boolean selfie, String resolution, int fpsMode, boolean recording,
            boolean eisEnabled) {
        Context context = PhotonCamera.getSettingsManagerStatic() != null
                ? PhotonCamera.getSettingsManagerStatic().getContext() : null;
        if (context == null || builder == null) return;
        List<VendorTagUtils.TunableKey> keys = hdrActive
                ? loadVideoHdrKeys(context, selfie, resolution, fpsMode)
                : loadVideoKeys(context, selfie, resolution, fpsMode);
        if (keys.isEmpty()) return;
        List<VendorTagUtils.TunableKey> toApply =
                filterForVideoState(keys, recording, hdrActive && recording, eisEnabled);
        if (toApply.isEmpty()) return;
        VendorTagUtils.applyTunableKeys(builder, toApply, physicalId);
        if (hdrActive) {
            saveVideoHdrKeys(context, selfie, resolution, fpsMode, keys);
        } else {
            saveVideoKeys(context, selfie, resolution, fpsMode, keys);
        }
    }

    /**
     * Session-init subset of a key list. Returns live references into the
     * passed list (not copies), so support flags set on the subset persist
     * when the caller saves the full list back. Disabled keys are excluded.
     */
    public static List<VendorTagUtils.TunableKey> sessionSubset(
            List<VendorTagUtils.TunableKey> keys) {
        List<VendorTagUtils.TunableKey> out = new ArrayList<>();
        if (keys == null) return out;
        for (VendorTagUtils.TunableKey key : keys) {
            if (VendorTagUtils.TunableKey.isSessionInit(key)
                    && VendorTagUtils.TunableKey.isEnabled(key)) out.add(key);
        }
        return out;
    }

    /**
     * Enabled keys that belong in {@code SessionConfiguration.setSessionParameters()}:
     * all explicit {@code "Session"} keys, plus any enabled {@code CaptureRequest}
     * key whose name is advertised in {@code availableSessionKeyNames} (deduplicated
     * when an explicit {@code "Session"} entry for the same name is already present).
     * Putting advertised session keys into session params prevents Camera3Device from
     * forcing a redundant second {@code configureStreams()} after the first request.
     */
    public static List<VendorTagUtils.TunableKey> sessionAndMatchingKeys(
            List<VendorTagUtils.TunableKey> keys, Set<String> availableSessionKeyNames) {
        List<VendorTagUtils.TunableKey> out = new ArrayList<>();
        if (keys == null) return out;
        Set<String> seenSessionNames = new HashSet<>();
        for (VendorTagUtils.TunableKey key : keys) {
            if (VendorTagUtils.TunableKey.isSessionInit(key)
                    && VendorTagUtils.TunableKey.isEnabled(key)) {
                out.add(key);
                if (key.name != null) seenSessionNames.add(key.name);
            }
        }
        if (availableSessionKeyNames == null || availableSessionKeyNames.isEmpty()) {
            return out;
        }
        for (VendorTagUtils.TunableKey key : keys) {
            if (key == null || !VendorTagUtils.TunableKey.isEnabled(key)) continue;
            if (VendorTagUtils.TunableKey.isSessionInit(key)) continue;
            if (!"CaptureRequest".equals(key.type) || key.name == null) continue;
            if (availableSessionKeyNames.contains(key.name) && seenSessionNames.add(key.name)) {
                out.add(key);
            }
        }
        return out;
    }

}
