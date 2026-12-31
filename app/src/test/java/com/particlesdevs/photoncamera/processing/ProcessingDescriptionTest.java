package com.particlesdevs.photoncamera.processing;

import com.particlesdevs.photoncamera.api.Settings;
import com.particlesdevs.photoncamera.app.PhotonCamera;
import com.particlesdevs.photoncamera.settings.PreferenceKeys;
import com.particlesdevs.photoncamera.settings.SettingsManager;

import org.junit.Test;
import org.mockito.MockedStatic;

import static org.junit.Assert.assertEquals;
import static org.mockito.Mockito.*;

public class ProcessingDescriptionTest {
    @Test public void reprocessingIgnoresTheViewfinderSliders() {
        Settings settings = new Settings();
        settings.liveShadowsDelta = -0.5f;
        settings.liveHighlights = 1f;
        try (MockedStatic<PhotonCamera> app = mockStatic(PhotonCamera.class)) {
            // Mocking PreferenceKeys can initialize its keys for the entire test JVM.
            app.when(() -> PhotonCamera.getStringStatic(anyInt())).thenAnswer(call -> "key_" + call.getArgument(0));
            app.when(PhotonCamera::getSettings).thenReturn(settings);
            try (MockedStatic<PreferenceKeys> keys = mockStatic(PreferenceKeys.class)) {
                SettingsManager manager = mock(SettingsManager.class, RETURNS_DEEP_STUBS);
                app.when(PhotonCamera::getSettingsManagerStatic).thenReturn(manager);
                ProcessingDescription replay = ProcessingDescription.forReplay();
                assertEquals(0f, replay.shadows, 0f);
                assertEquals(0f, replay.highlights, 0f);
            }
        }
    }
}
