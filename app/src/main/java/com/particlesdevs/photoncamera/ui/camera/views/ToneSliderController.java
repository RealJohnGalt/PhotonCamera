package com.particlesdevs.photoncamera.ui.camera.views;

import android.os.Handler;
import android.os.Looper;
import android.view.View;
import android.view.ViewGroup;
import android.view.ViewTreeObserver;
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

    private final LinearLayout shadowsGroup;
    private final LinearLayout highlightsGroup;
    private final android.widget.ImageView shadowsCircle;
    private final android.widget.ImageView highlightsCircle;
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
                                android.widget.ImageView shadowsCircle,
                                android.widget.ImageView highlightsCircle,
                                Slider shadowsSlider, Slider highlightsSlider,
                                TextView shadowsValue, TextView highlightsValue,
                                ImageButton shadowsReset, ImageButton highlightsReset,
                                CaptureController captureController,
                                BooleanSupplier stillMode) {
        this.shadowsGroup = (LinearLayout) shadowsGroup;
        this.highlightsGroup = (LinearLayout) highlightsGroup;
        this.shadowsCircle = shadowsCircle;
        this.highlightsCircle = highlightsCircle;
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
        shadowsCircle.setOnTouchListener(new CircleTouchHandler(shadowsSlider));
        highlightsCircle.setOnTouchListener(new CircleTouchHandler(highlightsSlider));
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
        int shadowsCircleId = shadowsCircle.getId();
        int highlightsCircleId = highlightsCircle.getId();
        set.clear(shadowsCircleId, ConstraintSet.START);
        set.clear(shadowsCircleId, ConstraintSet.END);
        set.clear(highlightsCircleId, ConstraintSet.START);
        set.clear(highlightsCircleId, ConstraintSet.END);
        if (LensZoomBarController.POSITION_LEFT.equals(position)) {
            // Lens bar left: both tone groups dock right, Highlights outermost.
            set.connect(highlightsId, ConstraintSet.END, ConstraintSet.PARENT_ID, ConstraintSet.END);
            set.setMargin(highlightsId, ConstraintSet.END, edgeMargin);
            set.connect(shadowsId, ConstraintSet.END, highlightsId, ConstraintSet.START);
            set.setMargin(shadowsId, ConstraintSet.END, gap);
            set.connect(highlightsCircleId, ConstraintSet.END, ConstraintSet.PARENT_ID, ConstraintSet.END);
            set.setMargin(highlightsCircleId, ConstraintSet.END, edgeMargin);
            set.connect(shadowsCircleId, ConstraintSet.END, highlightsCircleId, ConstraintSet.START);
            set.setMargin(shadowsCircleId, ConstraintSet.END, gap);
        } else if (LensZoomBarController.POSITION_CENTER.equals(position)) {
            set.connect(shadowsId, ConstraintSet.START, ConstraintSet.PARENT_ID, ConstraintSet.START);
            set.setMargin(shadowsId, ConstraintSet.START, edgeMargin);
            set.connect(highlightsId, ConstraintSet.END, ConstraintSet.PARENT_ID, ConstraintSet.END);
            set.setMargin(highlightsId, ConstraintSet.END, edgeMargin);
            set.connect(shadowsCircleId, ConstraintSet.START, ConstraintSet.PARENT_ID, ConstraintSet.START);
            set.setMargin(shadowsCircleId, ConstraintSet.START, edgeMargin);
            set.connect(highlightsCircleId, ConstraintSet.END, ConstraintSet.PARENT_ID, ConstraintSet.END);
            set.setMargin(highlightsCircleId, ConstraintSet.END, edgeMargin);
        } else {
            // Lens bar right: both tone groups dock left, Shadows outermost.
            set.connect(shadowsId, ConstraintSet.START, ConstraintSet.PARENT_ID, ConstraintSet.START);
            set.setMargin(shadowsId, ConstraintSet.START, edgeMargin);
            set.connect(highlightsId, ConstraintSet.START, shadowsId, ConstraintSet.END);
            set.setMargin(highlightsId, ConstraintSet.START, gap);
            set.connect(shadowsCircleId, ConstraintSet.START, ConstraintSet.PARENT_ID, ConstraintSet.START);
            set.setMargin(shadowsCircleId, ConstraintSet.START, edgeMargin);
            set.connect(highlightsCircleId, ConstraintSet.START, shadowsCircleId, ConstraintSet.END);
            set.setMargin(highlightsCircleId, ConstraintSet.START, gap);
        }
        set.applyTo((ConstraintLayout) parent);
    }

    /** Called whenever {@link #hidesOnBack()} may have changed. */
    public void setOnShownChanged(Runnable listener) {
        onShownChanged = listener;
    }

    private void setShown(boolean shown) {
        this.shown = shown;
        onShownChanged.run();
    }

    /** Persistent-panel preference (still modes only). While enabled the
     *  idle state is the compact icon circles; panels morph out on use. */
    public void setAlwaysShow(boolean enabled, boolean animate) {
        alwaysShow = enabled;
        onShownChanged.run();
        if (enabled) {
            showCircles();
        } else {
            hideCircles();
            if (shown) scheduleHide();
        }
    }

    /** Re-shows the persistent circles after a transient hide (panels closed). */
    public void refreshAlwaysShow() {
        if (alwaysShow && !shown) showCircles();
    }

    /** Shows the panel (still modes only) and restarts the auto-hide timer. */
    public void show() {
        showAt(Float.NaN, Float.NaN);
    }

    /** Shows the panel scaling from the tap point (screen coords). */
    public void showAt(float tapX, float tapY) {
        if (!stillMode.getAsBoolean()) return;
        syncSlidersFromSettings();
        if (alwaysShow && isCirclesShown()) {
            expandPanelsFromCircles();
            scheduleCollapseToCircle(AUTO_HIDE_DELAY_MS);
            return;
        }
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
        if (alwaysShow && !force && stillMode.getAsBoolean()) {
            collapseToCircles(animate);
            return;
        }
        // Already hidden/hiding: repeated calls (frequent model observers)
        // must not restart the fade, or the end action never runs and the
        // groups stay alpha-visible forever.
        handler.removeCallbacks(hideRunnable);
        handler.removeCallbacks(collapseToCircleRunnable);
        hideCircles();
        if (!shown) return;
        setShown(false);
        hideGroup(shadowsGroup, animate);
        hideGroup(highlightsGroup, animate);
    }

    private final Runnable collapseToCircleRunnable = () -> collapseToCircles(true);
    private android.animation.ValueAnimator panelMorphAnimator;

    public boolean isCirclesShown() {
        return shadowsCircle.getVisibility() == View.VISIBLE
                || highlightsCircle.getVisibility() == View.VISIBLE;
    }

    private void showCircles() {
        if (!alwaysShow || !stillMode.getAsBoolean()) return;
        for (android.widget.ImageView circle
                : new android.widget.ImageView[]{shadowsCircle, highlightsCircle}) {
            circle.animate().cancel();
            circle.setVisibility(View.VISIBLE);
            circle.setAlpha(0f);
            circle.setScaleX(0.8f);
            circle.setScaleY(0.8f);
            circle.animate().alpha(1f).scaleX(1f).scaleY(1f)
                    .setDuration(Motion.durationShort3(circle.getContext()))
                    .setInterpolator(Motion.emphasized(circle.getContext())).start();
        }
    }

    private void hideCircles() {
        for (android.widget.ImageView circle
                : new android.widget.ImageView[]{shadowsCircle, highlightsCircle}) {
            circle.animate().cancel();
            circle.setAlpha(1f);
            circle.setScaleX(1f);
            circle.setScaleY(1f);
            circle.setVisibility(View.GONE);
        }
    }

    private void scheduleCollapseToCircle(long delayMs) {
        handler.removeCallbacks(collapseToCircleRunnable);
        handler.postDelayed(collapseToCircleRunnable, delayMs);
    }

    private void expandPanelsFromCircles() {
        syncSlidersFromSettings();
        setShown(true);
        morphPanels(true, true);
    }

    private void collapseToCircles(boolean animate) {
        if (!shown) return;
        handler.removeCallbacks(collapseToCircleRunnable);
        setShown(false);
        morphPanels(false, animate);
    }

    /**
     * Morphs both panels between the 44dp circles and their full size.
     * Panels are bias-centred, so growing/shrinking their layout size keeps
     * the centre (the circle position) fixed; circles crossfade opposite.
     */
    private void morphPanels(boolean expand, boolean animate) {
        if (panelMorphAnimator != null) panelMorphAnimator.cancel();
        LinearLayout[] groups = {shadowsGroup, highlightsGroup};
        android.widget.ImageView[] circles = {shadowsCircle, highlightsCircle};
        float density = shadowsGroup.getResources().getDisplayMetrics().density;
        int circlePx = (int) (44f * density);
        int targetW = 0;
        int targetH = 0;
        for (LinearLayout group : groups) {
            int wSpec = View.MeasureSpec.makeMeasureSpec(
                    (int) (68f * density), View.MeasureSpec.EXACTLY);
            int hSpec = View.MeasureSpec.makeMeasureSpec(100000, View.MeasureSpec.AT_MOST);
            group.measure(wSpec, hSpec);
            targetW = Math.max(targetW, group.getMeasuredWidth());
            targetH = Math.max(targetH, group.getMeasuredHeight());
        }
        for (int i = 0; i < groups.length; i++) {
            groups[i].animate().cancel();
            groups[i].setAlpha(1f);
            groups[i].setScaleX(1f);
            groups[i].setScaleY(1f);
            if (expand) groups[i].setVisibility(View.VISIBLE);
        }
        if (!animate) {
            for (int i = 0; i < groups.length; i++) {
                restoreWrapSize(groups[i]);
                if (expand) {
                    circles[i].setVisibility(View.GONE);
                } else {
                    groups[i].setVisibility(View.GONE);
                    circles[i].setAlpha(1f);
                    circles[i].setScaleX(1f);
                    circles[i].setScaleY(1f);
                    circles[i].setVisibility(View.VISIBLE);
                }
            }
            return;
        }
        int startW = expand ? circlePx : targetW;
        int startH = expand ? circlePx : targetH;
        if (!expand && groups[0].getWidth() > 0) {
            startW = groups[0].getWidth();
            startH = groups[0].getHeight();
        }
        for (android.widget.ImageView circle : circles) {
            circle.animate().cancel();
            circle.setVisibility(View.VISIBLE);
            circle.setAlpha(expand ? 1f : 0f);
        }
        final int animStartW = startW;
        final int animStartH = startH;
        final int animTargetW = targetW;
        final int animTargetH = targetH;
        panelMorphAnimator = android.animation.ValueAnimator.ofFloat(0f, 1f);
        panelMorphAnimator.setDuration(Motion.durationShort3(shadowsGroup.getContext()));
        panelMorphAnimator.setInterpolator(expand
                ? Motion.emphasized(shadowsGroup.getContext())
                : Motion.emphasizedDecelerate(shadowsGroup.getContext()));
        panelMorphAnimator.addUpdateListener(animation -> {
            float fraction = (float) animation.getAnimatedValue();
            int w = Math.round(animStartW + (animTargetW - animStartW) * fraction);
            int h = Math.round(animStartH + (animTargetH - animStartH) * fraction);
            for (int i = 0; i < groups.length; i++) {
                ViewGroup.LayoutParams p = groups[i].getLayoutParams();
                p.width = w;
                p.height = h;
                groups[i].setLayoutParams(p);
                circles[i].setAlpha(expand ? 1f - fraction : fraction);
            }
        });
        panelMorphAnimator.addListener(new android.animation.AnimatorListenerAdapter() {
            @Override
            public void onAnimationEnd(android.animation.Animator animation) {
                for (int i = 0; i < groups.length; i++) {
                    restoreWrapSize(groups[i]);
                    circles[i].setAlpha(1f);
                    if (expand) {
                        circles[i].setVisibility(View.GONE);
                    } else {
                        groups[i].setVisibility(View.GONE);
                    }
                }
            }
        });
        panelMorphAnimator.start();
    }

    private void restoreWrapSize(View group) {
        ViewGroup.LayoutParams p = group.getLayoutParams();
        p.width = ViewGroup.LayoutParams.WRAP_CONTENT;
        p.height = ViewGroup.LayoutParams.WRAP_CONTENT;
        group.setLayoutParams(p);
    }

    /** Touch on a collapsed circle: tap expands, vertical drag scrubs. */
    private final class CircleTouchHandler implements View.OnTouchListener {
        private final Slider slider;
        private float downY;
        private float anchorFraction;
        private boolean morphing;

        CircleTouchHandler(Slider slider) {
            this.slider = slider;
        }

        @Override
        public boolean onTouch(View view, android.view.MotionEvent event) {
            if (!alwaysShow || !stillMode.getAsBoolean()
                    || CaptureController.isProcessing) {
                return false;
            }
            float density = view.getResources().getDisplayMetrics().density;
            switch (event.getActionMasked()) {
                case android.view.MotionEvent.ACTION_DOWN:
                    syncSlidersFromSettings();
                    downY = event.getY();
                    anchorFraction = (slider.getValue() - slider.getValueFrom())
                            / (slider.getValueTo() - slider.getValueFrom());
                    morphing = false;
                    handler.removeCallbacks(collapseToCircleRunnable);
                    return true;
                case android.view.MotionEvent.ACTION_MOVE:
                    if (!morphing) {
                        if (Math.abs(event.getY() - downY) <= 24f * density) return true;
                        morphing = true;
                        expandPanelsFromCircles();
                    }
                    applyScrub(event);
                    return true;
                case android.view.MotionEvent.ACTION_UP:
                    if (!morphing) {
                        expandPanelsFromCircles();
                    } else {
                        applyScrub(event);
                    }
                    scheduleCollapseToCircle(800L);
                    return true;
                case android.view.MotionEvent.ACTION_CANCEL:
                    scheduleCollapseToCircle(800L);
                    return true;
                default:
                    return false;
            }
        }

        private void applyScrub(android.view.MotionEvent event) {
            float trackPx = Math.max(1f, slider.getWidth());
            float fraction = Math.max(0f, Math.min(1f,
                    anchorFraction - (event.getY() - downY) / trackPx));
            float value = slider.getValueFrom()
                    + fraction * (slider.getValueTo() - slider.getValueFrom());
            if (Math.abs(value - slider.getValue()) > 0.5f) {
                slider.setValue(value);
                applyFromUi();
            }
        }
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
                setShown(false);
                hideGroup(shadowsGroup, false);
                hideGroup(highlightsGroup, false);
                showCircles();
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
        // GONE while neutral (no reserved tail under the value); the panel
        // grows to fit the reset button below the value while non-neutral.
        shadowsReset.setVisibility(Math.abs(shadowsUi) >= NEAR_ZERO ? View.VISIBLE : View.GONE);
        highlightsReset.setVisibility(Math.abs(highlightsUi) >= NEAR_ZERO ? View.VISIBLE : View.GONE);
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
