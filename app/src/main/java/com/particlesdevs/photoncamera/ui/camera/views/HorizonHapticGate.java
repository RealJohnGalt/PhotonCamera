package com.particlesdevs.photoncamera.ui.camera.views;

/**
 * Zone gate for horizon-guide haptics. Fires once on zone entry (LEVEL after
 * a short dwell), with hysteresis on every boundary and a minimum interval
 * between any two firings, so holding or rocking around level can't buzz.
 * Pure logic over (roll, pitch) samples; the view maps returned zones to
 * vibration calls.
 */
public final class HorizonHapticGate {

    public enum Zone {NONE, NEAR, ROLL, PITCH, LEVEL}

    private static final float LEVEL_ENTER = 1.0f;
    private static final float LEVEL_EXIT = 1.8f;
    private static final float NEAR_ENTER = 3.0f;
    private static final float NEAR_EXIT = 4.0f;
    private static final float MAX_PITCH = 60.0f;
    private static final long LEVEL_DWELL_MS = 150L;
    private static final long MIN_INTERVAL_MS = 120L;

    private Zone zone = Zone.NONE;
    private long zoneEnteredAtMs;
    private long lastFiredMs = Long.MIN_VALUE / 2;
    private boolean levelFired;

    /**
     * Feeds one smoothed sample. Returns the zone to fire a haptic for, or
     * {@code null} when nothing should fire this sample.
     */
    public Zone onAngles(float rollDeg, float pitchDeg, long nowMs) {
        // Level is every quarter turn, so landscape counts too.
        float absRoll = Math.abs(rollDeg - 90f * Math.round(rollDeg / 90f));
        float absPitch = Math.abs(pitchDeg);
        // Roll is only noise when the phone lies flat or points steeply up or down.
        if (absPitch > MAX_PITCH) return null;
        Zone target = zoneWithHysteresis(absRoll, absPitch);
        if (target != zone) {
            zone = target;
            zoneEnteredAtMs = nowMs;
            levelFired = false;
        }
        if (zone == Zone.NONE) return null;
        if (zone == Zone.LEVEL) {
            if (levelFired || nowMs - zoneEnteredAtMs < LEVEL_DWELL_MS) return null;
            if (nowMs - lastFiredMs < MIN_INTERVAL_MS) return null;
            levelFired = true;
            lastFiredMs = nowMs;
            return Zone.LEVEL;
        }
        // NEAR / ROLL / PITCH fire on entry only.
        if (nowMs == zoneEnteredAtMs) {
            if (nowMs - lastFiredMs < MIN_INTERVAL_MS) return null;
            lastFiredMs = nowMs;
            return zone;
        }
        return null;
    }

    public void reset() {
        zone = Zone.NONE;
        levelFired = false;
    }

    private Zone zoneWithHysteresis(float absRoll, float absPitch) {
        boolean rollIn = absRoll <= LEVEL_ENTER;
        boolean pitchIn = absPitch <= LEVEL_ENTER;
        if (rollIn && pitchIn) return Zone.LEVEL;
        // Stay in LEVEL until clearly outside the loose bound.
        if (zone == Zone.LEVEL && absRoll <= LEVEL_EXIT && absPitch <= LEVEL_EXIT) {
            return Zone.LEVEL;
        }
        // Axis-only zones keep their axis until the loose bound.
        if (zone == Zone.ROLL && absRoll <= LEVEL_EXIT && absPitch > LEVEL_ENTER) {
            return Zone.ROLL;
        }
        if (zone == Zone.PITCH && absPitch <= LEVEL_EXIT && absRoll > LEVEL_ENTER) {
            return Zone.PITCH;
        }
        if (rollIn) return Zone.ROLL;
        if (pitchIn) return Zone.PITCH;
        if (absRoll <= NEAR_ENTER && absPitch <= NEAR_ENTER) return Zone.NEAR;
        if (zone != Zone.NONE && absRoll <= NEAR_EXIT && absPitch <= NEAR_EXIT) {
            return Zone.NEAR;
        }
        return Zone.NONE;
    }
}
