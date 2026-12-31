package com.particlesdevs.photoncamera.pro;

import com.particlesdevs.photoncamera.app.PhotonCamera;
import com.particlesdevs.photoncamera.settings.PreferenceKeys.Key;
import com.particlesdevs.photoncamera.settings.SettingsManager;

import org.junit.After;
import org.junit.Before;
import org.junit.Test;
import org.mockito.MockedStatic;

import static org.mockito.Mockito.*;

public class SensorSpecificsUpdateTest {
    private final SettingsManager settings = mock(SettingsManager.class);
    private MockedStatic<PhotonCamera> app;
    private String scope, cameras;

    @Before public void setUp() {
        app = mockStatic(PhotonCamera.class);
        app.when(() -> PhotonCamera.getStringStatic(anyInt())).thenAnswer(call -> "key_" + call.getArgument(0));
        scope = Key.DEVICES_PREFERENCE_FILE_NAME.mValue;
        cameras = Key.CAMERAS_PREFERENCE_FILE_NAME.mValue;
    }

    @After public void tearDown() {
        app.close();
    }

    @Test public void updateDropsWhatTheOldBuildFetched() {
        // Releases before this check never stored a build number.
        when(settings.getString(cameras, SensorSpecifics.CONFIG_BUILD, "")).thenReturn("");
        SensorSpecifics.dropOldConfigurations(settings, 2);
        verify(settings).set(scope, "sensor_specific_val", "");
        verify(settings).set(scope, "specific_loaded", false);
        verify(settings).remove(scope, Key.ALL_DEVICES_NAMES_KEY);
        // The saved lens list was built from the old camera IDs.
        verify(settings).remove(cameras, Key.CAMERA_CACHE_VERSION_KEY);
        verify(settings).remove(cameras, Key.ALL_CAMERA_IDS_KEY);
        verify(settings).remove(cameras, Key.ALL_CAMERA_LENS_KEY);
        verify(settings).remove(cameras, Key.CAMERA_COUNT_KEY);
        // Only the new lens list may mark the update as done.
        verify(settings, never()).set(anyString(), eq(SensorSpecifics.CONFIG_BUILD), anyString());
    }

    @Test public void sameBuildKeepsFetchedConfigurations() {
        when(settings.getString(cameras, SensorSpecifics.CONFIG_BUILD, "")).thenReturn("2");
        SensorSpecifics.dropOldConfigurations(settings, 2);
        verify(settings, never()).set(anyString(), anyString(), anyString());
        verify(settings, never()).set(anyString(), anyString(), anyBoolean());
        verify(settings, never()).remove(anyString(), any(Key.class));
    }
}
