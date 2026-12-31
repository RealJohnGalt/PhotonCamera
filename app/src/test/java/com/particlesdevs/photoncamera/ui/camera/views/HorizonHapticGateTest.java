package com.particlesdevs.photoncamera.ui.camera.views;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNull;

import org.junit.Test;

public class HorizonHapticGateTest {

    @Test
    public void firesNearAndAxisOnEntryOnly() {
        HorizonHapticGate gate = new HorizonHapticGate();
        assertEquals(HorizonHapticGate.Zone.NEAR, gate.onAngles(2.5f, 2.5f, 0));
        assertNull(gate.onAngles(2.4f, 2.4f, 16));
        assertEquals(HorizonHapticGate.Zone.ROLL, gate.onAngles(0.5f, 2.5f, 200));
        assertNull(gate.onAngles(0.4f, 2.4f, 216));
        assertEquals(HorizonHapticGate.Zone.PITCH, gate.onAngles(2.5f, 0.5f, 400));
        assertNull(gate.onAngles(2.4f, 0.4f, 416));
    }

    @Test
    public void levelFiresAfterDwellOnce() {
        HorizonHapticGate gate = new HorizonHapticGate();
        assertNull(gate.onAngles(0f, 0f, 0));
        assertNull(gate.onAngles(0f, 0f, 100));
        assertEquals(HorizonHapticGate.Zone.LEVEL, gate.onAngles(0f, 0f, 150));
        assertNull(gate.onAngles(0f, 0f, 300));
        assertNull(gate.onAngles(0f, 0f, 1000));
    }

    @Test
    public void hysteresisHoldsZonesInsideExitBand() {
        HorizonHapticGate gate = new HorizonHapticGate();
        // Enter LEVEL (dwell), drift to 1.5deg: still LEVEL, no refire.
        assertNull(gate.onAngles(0f, 0f, 0));
        assertEquals(HorizonHapticGate.Zone.LEVEL, gate.onAngles(0f, 0f, 200));
        assertNull(gate.onAngles(1.5f, 1.5f, 300));
        // Roll leaves the loose level band: falls back to NEAR (entry fires).
        assertEquals(HorizonHapticGate.Zone.NEAR, gate.onAngles(2.5f, 1.5f, 500));
        // Drift within the NEAR exit band: no refire.
        assertNull(gate.onAngles(2.9f, 2.9f, 800));
        assertNull(gate.onAngles(3.5f, 3.5f, 900));
        assertNull(gate.onAngles(2.9f, 2.9f, 1100));
        // Outside the band: the next approach fires again.
        assertNull(gate.onAngles(5f, 5f, 1300));
        assertEquals(HorizonHapticGate.Zone.NEAR, gate.onAngles(2.9f, 2.9f, 1500));
    }

    @Test
    public void axisZonesHoldUntilTheLooseBound() {
        HorizonHapticGate gate = new HorizonHapticGate();
        assertEquals(HorizonHapticGate.Zone.ROLL, gate.onAngles(0.5f, 10f, 0));
        assertNull(gate.onAngles(1.5f, 10f, 200));
        assertNull(gate.onAngles(0.5f, 10f, 400));
        assertNull(gate.onAngles(2f, 10f, 600));
        assertEquals(HorizonHapticGate.Zone.PITCH, gate.onAngles(10f, 0.5f, 800));
        assertNull(gate.onAngles(10f, 1.5f, 1000));
        assertNull(gate.onAngles(10f, 0.5f, 1200));
        assertNull(gate.onAngles(10f, 2f, 1400));
        assertEquals(HorizonHapticGate.Zone.PITCH, gate.onAngles(10f, 0.5f, 1600));
    }

    @Test
    public void rateLimitSuppressesRapidZoneChanges() {
        HorizonHapticGate gate = new HorizonHapticGate();
        assertEquals(HorizonHapticGate.Zone.NEAR, gate.onAngles(2.5f, 2.5f, 0));
        // Zone changes 16ms later: suppressed by the minimum interval.
        assertNull(gate.onAngles(0.5f, 2.5f, 16));
        // Still suppressed on later samples in the same zone.
        assertNull(gate.onAngles(0.5f, 2.5f, 50));
    }

    @Test
    public void everyQuarterTurnIsLevel() {
        for (float roll : new float[]{90f, -90f, 180f, -180f, 270f}) {
            HorizonHapticGate gate = new HorizonHapticGate();
            assertNull(gate.onAngles(roll + 0.5f, 0f, 0));
            assertEquals(HorizonHapticGate.Zone.LEVEL, gate.onAngles(roll - 0.5f, 0f, 200));
            assertEquals(HorizonHapticGate.Zone.PITCH, gate.onAngles(roll + 45f, 0f, 400));
        }
    }

    @Test
    public void hoveringAtThePitchLimitFiresOnce() {
        HorizonHapticGate gate = new HorizonHapticGate();
        assertEquals(HorizonHapticGate.Zone.ROLL, gate.onAngles(0.4f, 59.9f, 0));
        for (int i = 1; i < 20; i++) {
            assertNull(gate.onAngles(0.4f, i % 2 == 0 ? 59.9f : 60.2f, i * 200L));
        }
    }

    @Test
    public void flatPhoneNeverFires() {
        HorizonHapticGate gate = new HorizonHapticGate();
        for (int i = 0; i < 20; i++) {
            assertNull(gate.onAngles(i % 2 == 0 ? 0f : 40f, i < 10 ? 89f : -89f, i * 200L));
        }
    }

    @Test
    public void resetRearms() {
        HorizonHapticGate gate = new HorizonHapticGate();
        assertEquals(HorizonHapticGate.Zone.NEAR, gate.onAngles(2.5f, 2.5f, 0));
        gate.reset();
        assertEquals(HorizonHapticGate.Zone.NEAR, gate.onAngles(2.5f, 2.5f, 500));
        assertNull(gate.onAngles(0f, 0f, 510));
        assertEquals(HorizonHapticGate.Zone.LEVEL, gate.onAngles(0f, 0f, 700));
    }
}
