package com.particlesdevs.photoncamera.api;

import android.annotation.SuppressLint;
import android.hardware.camera2.CameraAccessException;
import android.hardware.camera2.CameraCaptureSession;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraDevice;
import android.hardware.camera2.CameraMetadata;
import android.hardware.camera2.CaptureRequest;
import android.hardware.camera2.CaptureResult;
import android.hardware.camera2.params.BlackLevelPattern;
import android.hardware.camera2.params.InputConfiguration;
import android.hardware.camera2.params.OutputConfiguration;
import android.media.Image;
import android.os.Handler;
import com.particlesdevs.photoncamera.util.Log;

import com.particlesdevs.photoncamera.capture.CaptureController;

import java.lang.reflect.Array;
import java.lang.reflect.Field;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.WeakHashMap;

public class CameraReflectionApi {
    private static volatile Method sGetKeysMethod;
    private static volatile Class<?> sCharacteristicsKeyClass;
    private static volatile Class<?> sCaptureRequestKeyClass;
    private static volatile Field sCharacteristicsPropertiesField;
    private static volatile Method sMetadataSetBaseMethod;
    private static volatile Field sCaptureResultResultsField;
    private static volatile Method sMetadataSetResultMethod;
    private static volatile Field sCaptureRequestSettingsField;
    private static volatile Method sMetadataSetRequestMethod;
    private static final Map<CameraCharacteristics, ArrayList<Object>> sCharacteristicsKeysCache =
            new WeakHashMap<>();

    private static Method resolveGetKeysMethod() {
        Method cached = sGetKeysMethod;
        if (cached != null) return cached;
        synchronized (CameraReflectionApi.class) {
            if (sGetKeysMethod != null) return sGetKeysMethod;
            Log.d("CameraAPI", "Attempting to get getKeys method from CameraMetadata class");
            Method method = NativeEngine.getCameraMethod(
                    CameraMetadata.class,
                    "getKeys",
                    Class.class,
                    Class.class,
                    CameraMetadata.class,
                    int[].class,
                    boolean.class
            );
            if (method != null) {
                method.setAccessible(true);
                Log.d("CameraAPI", "Found getKeys method: " + method);
                sGetKeysMethod = method;
            }
            return method;
        }
    }

    /**
     * Get camera characteristics keys using RestrictionBypass to access protected getKeys method.
     * Unfiltered results ({@code filterTags == null && includeSynthetic}) are cached per
     * {@link CameraCharacteristics} instance because static camera characteristics do not change.
     */
    public static ArrayList<Object> getCameraCharacteristicsKeys(
            CameraCharacteristics cameraCharacteristics,
            int[] filterTags,
            boolean includeSynthetic) {
        if (cameraCharacteristics == null) return null;
        boolean cacheable = (filterTags == null && includeSynthetic);
        if (cacheable) {
            synchronized (sCharacteristicsKeysCache) {
                ArrayList<Object> cached = sCharacteristicsKeysCache.get(cameraCharacteristics);
                if (cached != null) {
                    return cached;
                }
            }
        }
        try {
            Log.d("CameraAPI", "getCameraCharacteristicsKeys called");

            Class<?> keyClass = sCharacteristicsKeyClass;
            if (keyClass == null) {
                keyClass = Class.forName("android.hardware.camera2.CameraCharacteristics$Key");
                sCharacteristicsKeyClass = keyClass;
            }

            Method getKeysMethod = resolveGetKeysMethod();
            if (getKeysMethod == null) {
                Log.e("CameraAPI", "Failed to find getKeys method");
                return null;
            }

            @SuppressWarnings("unchecked")
            ArrayList<Object> result = (ArrayList<Object>) getKeysMethod.invoke(
                    cameraCharacteristics,
                    cameraCharacteristics.getClass(),
                    keyClass,
                    cameraCharacteristics,
                    filterTags,
                    includeSynthetic
            );

            if (cacheable && result != null) {
                synchronized (sCharacteristicsKeysCache) {
                    sCharacteristicsKeysCache.put(cameraCharacteristics, result);
                }
            }

            Log.i("CameraAPI", "Successfully called getKeys method");
            return result;
        } catch (Exception e) {
            Log.e("CameraAPI", "Error calling getCameraCharacteristicsKeys: " + e.getMessage(), e);
            return null;
        }
    }

    public static ArrayList<Object> getCaptureRequestKeys(
            CaptureRequest captureRequest,
            int[] filterTags,
            boolean includeSynthetic) {
        try {
            Class<?> keyClass = sCaptureRequestKeyClass;
            if (keyClass == null) {
                keyClass = Class.forName("android.hardware.camera2.CaptureRequest$Key");
                sCaptureRequestKeyClass = keyClass;
            }

            Method getKeysMethod = resolveGetKeysMethod();
            if (getKeysMethod == null) {
                Log.e("CameraAPI", "Failed to find getKeys method");
                return null;
            }

            @SuppressWarnings("unchecked")
            ArrayList<Object> result = (ArrayList<Object>) getKeysMethod.invoke(
                    captureRequest,
                    captureRequest.getClass(),
                    keyClass,
                    captureRequest,
                    filterTags,
                    includeSynthetic
            );

            Log.i("CameraAPI", "Successfully called getKeys method");
            return result;
        } catch (Exception e) {
            Log.e("CameraAPI", "Error calling getCaptureRequestKeys: " + e.getMessage(), e);
            return null;
        }
    }

    public static <T> void set(CameraCharacteristics characteristics, CameraCharacteristics.Key<T> key, T value) {
        if (characteristics == null) return;
        try {
            Field propertiesField = sCharacteristicsPropertiesField;
            if (propertiesField == null) {
                propertiesField = NativeEngine.getCameraField(CameraCharacteristics.class, "mProperties");
                propertiesField.setAccessible(true);
                sCharacteristicsPropertiesField = propertiesField;
            }
            Object cameraMetadataNative = propertiesField.get(characteristics);
            assert cameraMetadataNative != null;
            Method set = sMetadataSetBaseMethod;
            if (set == null) {
                set = NativeEngine.getCameraMethod(cameraMetadataNative.getClass(), "setBase", CameraCharacteristics.Key.class, Object.class);
                set.setAccessible(true);
                sMetadataSetBaseMethod = set;
            }
            set.invoke(cameraMetadataNative, key, value);
        } catch (Exception e) {
            Log.d("CameraAPI", "Failed to set CameraCharacteristics key:" + Log.getStackTraceString(e));
        }
    }

    public static <T> void set(CaptureResult.Key<T> key, T value) {
        set(key, value, CaptureController.mCaptureResult);
    }

    public static <T> void set(CaptureResult.Key<T> key, T value, CaptureResult res) {
        if (res == null) return;
        try {
            Field resultsField = sCaptureResultResultsField;
            if (resultsField == null) {
                resultsField = NativeEngine.getCameraField(CaptureResult.class, "mResults");
                resultsField.setAccessible(true);
                sCaptureResultResultsField = resultsField;
            }
            Object cameraMetadataNative = resultsField.get(res);
            assert cameraMetadataNative != null;
            Method set = sMetadataSetResultMethod;
            if (set == null) {
                set = NativeEngine.getCameraMethod(cameraMetadataNative.getClass(), "set", CaptureResult.Key.class, Object.class);
                set.setAccessible(true);
                sMetadataSetResultMethod = set;
            }
            set.invoke(cameraMetadataNative, key, value);
        } catch (Exception e) {
            Log.d("CameraAPI", "Failed to set CaptureResult key:" + Log.getStackTraceString(e));
        }
    }

    public static <T> void set(CaptureRequest request, CaptureRequest.Key<T> key, T value) {
        if (request == null) return;
        try {
            Field settingsField = sCaptureRequestSettingsField;
            if (settingsField == null) {
                settingsField = NativeEngine.getCameraField(CaptureRequest.class, "mLogicalCameraSettings");
                settingsField.setAccessible(true);
                sCaptureRequestSettingsField = settingsField;
            }
            Object cameraMetadataNative = settingsField.get(request);
            assert cameraMetadataNative != null;
            Method set = sMetadataSetRequestMethod;
            if (set == null) {
                set = NativeEngine.getCameraMethod(cameraMetadataNative.getClass(), "set", CaptureRequest.Key.class, Object.class);
                set.setAccessible(true);
                sMetadataSetRequestMethod = set;
            }
            set.invoke(cameraMetadataNative, key, value);
        } catch (Exception e) {
            Log.d("CameraAPI", "Failed to set CaptureRequest key:" + Log.getStackTraceString(e));
        }
    }

    public static ByteBuffer replaceImageBuffer(Image.Plane plane, ByteBuffer buffer) {
        ByteBuffer oldBuffer = null;
        try {
            Field mNativeBufferField = NativeEngine.getCameraField(plane.getClass(), "mBuffer");
            mNativeBufferField.setAccessible(true);
            oldBuffer = (ByteBuffer) mNativeBufferField.get(plane);
            mNativeBufferField.set(plane, buffer);
        } catch (Exception e) {
            e.printStackTrace();
        }
        return oldBuffer;
    }

    public static void createCustomCaptureSession(CameraDevice cameraDevice,
                                                  InputConfiguration inputConfig,
                                                  List<OutputConfiguration> outputs,
                                                  int operatingMode,
                                                  CameraCaptureSession.StateCallback callback,
                                                  Handler handler) throws CameraAccessException, InvocationTargetException, IllegalAccessException {
        try {
            Method createCustomCaptureSession = NativeEngine.getCameraMethod(cameraDevice.getClass(), "createCustomCaptureSession",
            //createCustomCaptureSession = cameraDevice.getClass().getDeclaredMethod("createCustomCaptureSession",
                    InputConfiguration.class,List.class,Integer.TYPE,CameraCaptureSession.StateCallback.class,Handler.class);
            createCustomCaptureSession.setAccessible(true);
            createCustomCaptureSession.invoke(cameraDevice,inputConfig,outputs,operatingMode,callback,handler);
        } catch (Exception e) {
            Log.d("CameraAPI", "Failed to find createCustomCaptureSession method:" + Log.getStackTraceString(e));
        }
    }

    public static void PatchBL(BlackLevelPattern pattern, int[] bl) {
        try {
            //noinspection JavaReflectionMemberAccess
            @SuppressLint("SoonBlockedPrivateApi") Field mCfaOffsetsField = pattern.getClass().getDeclaredField("mCfaOffsets");
            mCfaOffsetsField.setAccessible(true);
            Object mCfaOffsets = mCfaOffsetsField.get(pattern);
            for (int i = 0; i < 4; i++) {
                assert mCfaOffsets != null;
                Array.set(mCfaOffsets, i, bl[i]);
            }
        } catch (NoSuchFieldException | IllegalAccessException e) {
            Log.d("CameraAPI", "Failed to patch black level pattern:" + Log.getStackTraceString(e));
        }

    }

    public static Field[] getAllMetadataFields() {
        return CameraMetadata.class.getDeclaredFields();
    }
}
