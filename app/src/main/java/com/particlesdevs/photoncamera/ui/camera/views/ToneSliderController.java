package com.particlesdevs.photoncamera.ui.camera.views;

import android.os.Handler;
import android.os.Looper;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.view.ViewTreeObserver;
import android.widget.FrameLayout;
import android.widget.ImageButton;
import android.widget.LinearLayout;
import android.widget.TextView;

import androidx.annotation.NonNull;
import androidx.constraintlayout.widget.ConstraintLayout;
import androidx.constraintlayout.widget.ConstraintSet;

import com.google.android.material.slider.Slider;
import com.particlesdevs.photoncamera.R;
import com.particlesdevs.photoncamera.api.CameraMode;
import com.particlesdevs.photoncamera.api.Settings;
import com.particlesdevs.photoncamera.app.PhotonCamera;
import com.particlesdevs.photoncamera.capture.CaptureController;
import com.particlesdevs.photoncamera.circularbarlib.util.Motion;
import com.particlesdevs.photoncamera.control.Vibration;

import java.util.Locale;
import java.util.function.BooleanSupplier;

/**
 * Live Shadows/Highlights sliders shown on viewfinder tap in still modes.
 * Session-only: values live in {@link Settings} transient fields, are never
 * persisted, and reset to neutral on every camera open (the capture
 * controller notifies via its live-tone reset listener). Shadows is
 * inverted into parameter space (drag up = lift shadows, matching the
 * existing Shadows pref's negative-lifts convention); Highlights is direct
 * (drag up = brighter highlights). Placement mirrors the lens-bar position:
 * lens bar right -> both sliders left, left -> both right, center -> split.
 */
public class ToneSliderController {
    private static final long AUTO_HIDE_DELAY_MS = 2500L;
    /** Slider raw progress range is ±1500; displayed/parameter scale is /1000 (±1.5). */
    private static final float SCALE = 1000f;
    private static final float SLIDER_MAX = 1500f;
    private static final float NEAR_ZERO = 0.005f;

    private final FrameLayout shadowsGroup;
    private final FrameLayout highlightsGroup;
    private final Slider shadowsSlider;
    private final Slider highlightsSlider;
    private final TextView shadowsValue;
    private final TextView highlightsValue;
    private final ImageButton shadowsReset;
    private final ImageButton highlightsReset;
    private final CaptureController captureController;
    private final BooleanSupplier stillMode;
    private final Vibration haptics = PhotonCamera.getVibration();
    private final Handler handler = new Handler(Looper.getMainLooper());
    private final Runnable hideRunnable = () -> hide(true);
    private Runnable onShownChanged = () -> {};
    private boolean shown;
    private boolean alwaysShow;
    private boolean applyingFromCode;

    public ToneSliderController(View shadowsGroup, View highlightsGroup,
                                Slider shadowsSlider, Slider highlightsSlider,
                                TextView shadowsValue, TextView highlightsValue,
                                ImageButton shadowsReset, ImageButton highlightsReset,
                                CaptureController captureController,
                                BooleanSupplier stillMode) {
        this.shadowsGroup = (FrameLayout) shadowsGroup;
        this.highlightsGroup = (FrameLayout) highlightsGroup;
        this.shadowsSlider = shadowsSlider;
        this.highlightsSlider = highlightsSlider;
        this.shadowsValue = shadowsValue;
        this.highlightsValue = highlightsValue;
        this.shadowsReset = shadowsReset;
        this.highlightsReset = highlightsReset;
        this.captureController = captureController;
        this.stillMode = stillMode;
    }

    public void init() {
        shadowsSlider.addOnChangeListener((slider, value, fromUser) -> {
            if (fromUser && !applyingFromCode) applyFromUi();
        });
        highlightsSlider.addOnChangeListener((slider, value, fromUser) -> {
            if (fromUser && !applyingFromCode) applyFromUi();
        });
        Slider.OnSliderTouchListener touchListener = new Slider.OnSliderTouchListener() {
            @Override
            public void onStartTrackingTouch(@NonNull Slider slider) {
                handler.removeCallbacks(hideRunnable);
            }

            @Override
            public void onStopTrackingTouch(@NonNull Slider slider) {
                if (haptics != null) haptics.confirm();
                scheduleHide();
            }
        };
        shadowsSlider.addOnSliderTouchListener(touchListener);
        highlightsSlider.addOnSliderTouchListener(touchListener);
        shadowsReset.setOnClickListener(v -> resetSlider(shadowsSlider));
        highlightsReset.setOnClickListener(v -> resetSlider(highlightsSlider));
        syncSlidersFromSettings();
    }

    /** Mirrors the lens-bar position: tone groups dock opposite the pill. */
    public void applyPosition(String position) {
        ViewGroup parent = (ViewGroup) shadowsGroup.getParent();
        if (!(parent instanceof ConstraintLayout)) return;
        ConstraintSet set = new ConstraintSet();
        set.clone((ConstraintLayout) parent);
        int edgeMargin = (int) (10 * parent.getResources().getDisplayMetrics().density);
        int gap = (int) (8 * parent.getResources().getDisplayMetrics().density);
        int shadowsId = shadowsGroup.getId();
        int highlightsId = highlightsGroup.getId();
        set.clear(shadowsId, ConstraintSet.START);
        set.clear(shadowsId, ConstraintSet.END);
        set.clear(highlightsId, ConstraintSet.START);
        set.clear(highlightsId, ConstraintSet.END);
        boolean shadowsInnerRight;
        boolean highlightsInnerLeft;
        if (LensZoomBarController.POSITION_LEFT.equals(position)) {
            // Lens bar left: both tone groups dock right, Highlights outermost.
            set.connect(highlightsId, ConstraintSet.END, ConstraintSet.PARENT_ID, ConstraintSet.END);
            set.setMargin(highlightsId, ConstraintSet.END, edgeMargin);
            set.connect(shadowsId, ConstraintSet.END, highlightsId, ConstraintSet.START);
            set.setMargin(shadowsId, ConstraintSet.END, gap);
            shadowsInnerRight = false;
            highlightsInnerLeft = true;
        } else if (LensZoomBarController.POSITION_CENTER.equals(position)) {
            set.connect(shadowsId, ConstraintSet.START, ConstraintSet.PARENT_ID, ConstraintSet.START);
            set.setMargin(shadowsId, ConstraintSet.START, edgeMargin);
            set.connect(highlightsId, ConstraintSet.END, ConstraintSet.PARENT_ID, ConstraintSet.END);
            set.setMargin(highlightsId, ConstraintSet.END, edgeMargin);
            shadowsInnerRight = true;
            highlightsInnerLeft = true;
        } else {
            // Lens bar right: both tone groups dock left, Shadows outermost.
            set.connect(shadowsId, ConstraintSet.START, ConstraintSet.PARENT_ID, ConstraintSet.START);
            set.setMargin(shadowsId, ConstraintSet.START, edgeMargin);
            set.connect(highlightsId, ConstraintSet.START, shadowsId, ConstraintSet.END);
            set.setMargin(highlightsId, ConstraintSet.START, gap);
            shadowsInnerRight = true;
            highlightsInnerLeft = false;
        }
        set.applyTo((ConstraintLayout) parent);
        setResetGravity(shadowsReset, shadowsInnerRight);
        setResetGravity(highlightsReset, !highlightsInnerLeft);
        // Refresh value padding for the (possibly changed) reset sides.
        syncSlidersFromSettings();
    }

    /**
     * The reset button overlays the panel's inner bottom corner (half
     * outside the panel), so it adds no layout height and the value stays
     * centred under the slider while neutral.
     */
    private void setResetGravity(ImageButton reset, boolean innerRight) {
        if (!(reset.getLayoutParams() instanceof FrameLayout.LayoutParams)) return;
        FrameLayout.LayoutParams params =
                (FrameLayout.LayoutParams) reset.getLayoutParams();
        params.gravity = Gravity.BOTTOM | (innerRight ? Gravity.END : Gravity.START);
        reset.setLayoutParams(params);
    }

    /** Called whenever {@link #hidesOnBack()} may have changed. */
    public void setOnShownChanged(Runnable listener) {
        onShownChanged = listener;
    }

    private void setShown(boolean shown) {
        this.shown = shown;
        onShownChanged.run();
    }

    /** Persistent-panel preference (still modes only). */
    public void setAlwaysShow(boolean enabled, boolean animate) {
        alwaysShow = enabled;
        onShownChanged.run();
        if (enabled) {
            show();
        } else {
            scheduleHide();
        }
    }

    /** Re-shows the persistent panel after a transient hide (panels closed). */
    public void refreshAlwaysShow() {
        if (alwaysShow && !shown) show();
    }

    /** Shows the panel (still modes only) and restarts the auto-hide timer. */
    public void show() {
        showAt(Float.NaN, Float.NaN);
    }

    /** Shows the panel scaling from the tap point (screen coords). */
    public void showAt(float tapX, float tapY) {
        if (!stillMode.getAsBoolean()) return;
        syncSlidersFromSettings();
        setShown(true);
        showGroup(shadowsGroup, tapX, tapY);
        showGroup(highlightsGroup, tapX, tapY);
        if (!alwaysShow) scheduleHide();
        else handler.removeCallbacks(hideRunnable);
    }

    private void pivotAt(View group, float tapX, float tapY) {
        if (Float.isNaN(tapX) || Float.isNaN(tapY)) {
            group.setPivotX(group.getWidth() / 2f);
            group.setPivotY(group.getHeight() / 2f);
            return;
        }
        int[] loc = new int[2];
        group.getLocationOnScreen(loc);
        group.setPivotX(Math.max(0f, Math.min(group.getWidth(), tapX - loc[0])));
        group.setPivotY(Math.max(0f, Math.min(group.getHeight(), tapY - loc[1])));
    }

    public void hide(boolean animate) {
        hide(animate, false);
    }

    public void hide(boolean animate, boolean force) {
        if (alwaysShow && !force && stillMode.getAsBoolean()) return;
        // Already hidden/hiding: repeated calls (frequent model observers)
        // must not restart the fade, or the end action never runs and the
        // groups stay alpha-visible forever.
        if (!shown) return;
        handler.removeCallbacks(hideRunnable);
        setShown(false);
        hideGroup(shadowsGroup, animate);
        hideGroup(highlightsGroup, animate);
    }

    public boolean isShown() {
        return shown;
    }

    /** Back closes the temporary sliders, never the ones that are always shown. */
    public boolean hidesOnBack() {
        return shown && !alwaysShow;
    }

    /** Called when CaptureController resets live trims (new camera open):
     *  snap sliders back to neutral; hide unless persistent mode re-shows. */
    public void resetFromController() {
        shadowsGroup.post(() -> {
            syncSlidersFromSettings();
            if (alwaysShow && stillMode.getAsBoolean()) {
                setShown(true);
                showGroup(shadowsGroup);
                showGroup(highlightsGroup);
            } else {
                hide(false, true);
            }
        });
    }

    private void resetSlider(Slider slider) {
        applyingFromCode = true;
        slider.setValue(0f);
        applyingFromCode = false;
        if (haptics != null) haptics.confirm();
        applyFromUi();
    }

    private void applyFromUi() {
        float shadowsUi = shadowsSlider.getValue() / SCALE;
        float highlightsUi = highlightsSlider.getValue() / SCALE;
        // Parameter space: shadows positive crushes, so invert the UI value.
        captureController.applyLiveToneAdjust(-shadowsUi, highlightsUi);
        shadowsValue.setText(format(shadowsUi));
        highlightsValue.setText(format(highlightsUi));
        updateResetVisibility(shadowsUi, highlightsUi);
        scheduleHide();
    }

    private void syncSlidersFromSettings() {
        Settings s = PhotonCamera.getSettings();
        if (s == null) return;
        float shadowsUi = -s.liveShadowsDelta;
        float highlightsUi = s.liveHighlights;
        applyingFromCode = true;
        shadowsSlider.setValue(clamp(shadowsUi * SCALE));
        highlightsSlider.setValue(clamp(highlightsUi * SCALE));
        applyingFromCode = false;
        shadowsValue.setText(format(shadowsUi));
        highlightsValue.setText(format(highlightsUi));
        updateResetVisibility(shadowsUi, highlightsUi);
    }

    private void updateResetVisibility(float shadowsUi, float highlightsUi) {
        boolean shadowsResetVisible = Math.abs(shadowsUi) >= NEAR_ZERO;
        boolean highlightsResetVisible = Math.abs(highlightsUi) >= NEAR_ZERO;
        shadowsReset.setVisibility(shadowsResetVisible ? View.VISIBLE : View.INVISIBLE);
        highlightsReset.setVisibility(highlightsResetVisible ? View.VISIBLE : View.INVISIBLE);
        applyValuePadding(shadowsValue, shadowsReset, shadowsResetVisible);
        applyValuePadding(highlightsValue, highlightsReset, highlightsResetVisible);
    }

    /** Insets the value text away from the overlaid reset button while it
     *  is visible, so the digits stay clear of the corner button. */
    private void applyValuePadding(TextView value, ImageButton reset, boolean resetVisible) {
        int sidePx = resetVisible
                ? (int) (34f * value.getResources().getDisplayMetrics().density) : 0;
        boolean resetAtEnd = reset.getLayoutParams() instanceof FrameLayout.LayoutParams
                && (((FrameLayout.LayoutParams) reset.getLayoutParams()).gravity
                        & Gravity.END) != 0;
        value.setPaddingRelative(resetAtEnd ? 0 : sidePx, value.getPaddingTop(),
                resetAtEnd ? sidePx : 0, value.getPaddingBottom());
    }

    private static float clamp(float v) {
        return Math.max(-SLIDER_MAX, Math.min(SLIDER_MAX, v));
    }

    private static String format(float v) {
        if (Math.abs(v) < NEAR_ZERO) return "0.00";
        return String.format(Locale.US, "%+.2f", v);
    }

    private void scheduleHide() {
        handler.removeCallbacks(hideRunnable);
        if (!alwaysShow) handler.postDelayed(hideRunnable, AUTO_HIDE_DELAY_MS);
    }

    private void showGroup(View group) {
        showGroup(group, Float.NaN, Float.NaN);
    }

    private void showGroup(View group, float tapX, float tapY) {
        group.animate().cancel();
        if (group.getVisibility() == View.VISIBLE) {
            pivotAt(group, tapX, tapY);
            animateGroupIn(group);
            return;
        }
        group.setAlpha(0f);
        group.setScaleX(0.92f);
        group.setScaleY(0.92f);
        group.setVisibility(View.VISIBLE);
        // The group was GONE: its on-screen location is only valid after
        // the layout pass that follows the visibility change, so set the
        // tap pivot (and start the scale-in) from pre-draw.
        group.getViewTreeObserver().addOnPreDrawListener(
                new ViewTreeObserver.OnPreDrawListener() {
                    private int attempts;

                    @Override
                    public boolean onPreDraw() {
                        if (!shown || group.getVisibility() != View.VISIBLE) {
                            group.getViewTreeObserver().removeOnPreDrawListener(this);
                            return true;
                        }
                        if (group.getWidth() > 0 && group.getHeight() > 0) {
                            group.getViewTreeObserver().removeOnPreDrawListener(this);
                            pivotAt(group, tapX, tapY);
                            animateGroupIn(group);
                        } else if (++attempts > 30) {
                            group.getViewTreeObserver().removeOnPreDrawListener(this);
                            animateGroupIn(group);
                        }
                        return true;
                    }
                });
    }

    private void animateGroupIn(View group) {
        group.animate().alpha(1f).scaleX(1f).scaleY(1f)
                .setDuration(Motion.durationShort3(group.getContext()))
                .setInterpolator(Motion.emphasized(group.getContext())).start();
    }

    private void hideGroup(View group, boolean animate) {
        group.animate().cancel();
        if (!animate) {
            group.setAlpha(1f);
            group.setVisibility(View.GONE);
            return;
        }
        group.animate().alpha(0f).scaleX(0.92f).scaleY(0.92f)
                .setDuration(Motion.durationShort2(group.getContext()))
                .setInterpolator(Motion.emphasizedDecelerate(group.getContext()))
                .withEndAction(() -> {
                    if (!shown) group.setVisibility(View.GONE);
                }).start();
    }

    /** Still-mode gate shared with the QR scanner's still-mode definition. */
    public static boolean isStillMode(CameraMode mode) {
        return mode == CameraMode.PHOTO || mode == CameraMode.MOTION || mode == CameraMode.NIGHT;
    }
}
