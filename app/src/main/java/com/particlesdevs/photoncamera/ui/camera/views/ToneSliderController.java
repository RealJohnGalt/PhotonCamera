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
    /** Per-slider morph units: a circle tap/swipe expands only its own panel. */
    private final PanelUnit shadowsUnit;
    private final PanelUnit highlightsUnit;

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
        this.shadowsUnit = new PanelUnit(this.shadowsGroup, this.shadowsCircle, this.shadowsSlider);
        this.highlightsUnit = new PanelUnit(this.highlightsGroup, this.highlightsCircle, this.highlightsSlider);
    }

    private PanelUnit unitForSlider(Slider slider) {
        return slider == shadowsSlider ? shadowsUnit : highlightsUnit;
    }

    /** Global shown = any panel expanded (or still collapsing). */
    private void syncShown() {
        boolean any = shadowsUnit.expanded || highlightsUnit.expanded;
        if (any != shown) setShown(any);
    }

    public void init() {
        shadowsSlider.addOnChangeListener((slider, value, fromUser) -> {
            if (fromUser && !applyingFromCode) applyFromUi(unitForSlider(slider));
        });
        highlightsSlider.addOnChangeListener((slider, value, fromUser) -> {
            if (fromUser && !applyingFromCode) applyFromUi(unitForSlider(slider));
        });
        shadowsSlider.addOnSliderTouchListener(sliderTouchListener(shadowsUnit));
        highlightsSlider.addOnSliderTouchListener(sliderTouchListener(highlightsUnit));
        shadowsReset.setOnClickListener(v -> resetSlider(shadowsSlider));
        highlightsReset.setOnClickListener(v -> resetSlider(highlightsSlider));
        shadowsCircle.setOnTouchListener(new CircleTouchHandler(shadowsUnit));
        highlightsCircle.setOnTouchListener(new CircleTouchHandler(highlightsUnit));
        syncSlidersFromSettings();
    }

    private Slider.OnSliderTouchListener sliderTouchListener(PanelUnit unit) {
        return new Slider.OnSliderTouchListener() {
            @Override
            public void onStartTrackingTouch(@NonNull Slider slider) {
                unit.interacting = true;
                handler.removeCallbacks(hideRunnable);
                handler.removeCallbacks(unit.collapseRunnable);
            }

            @Override
            public void onStopTrackingTouch(@NonNull Slider slider) {
                if (haptics != null) haptics.confirm();
                unit.interacting = false;
                scheduleHide(unit);
            }
        };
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
            // Viewfinder tap (not on a circle): raise the panels whose
            // circles are idle. Both idle -> both; one already expanded ->
            // just the remaining one.
            for (PanelUnit unit : new PanelUnit[]{shadowsUnit, highlightsUnit}) {
                if (!unit.expanded) expandUnit(unit);
            }
            for (PanelUnit unit : new PanelUnit[]{shadowsUnit, highlightsUnit}) {
                if (unit.expanded) scheduleCollapse(unit, AUTO_HIDE_DELAY_MS);
            }
            return;
        }
        shadowsUnit.expanded = true;
        highlightsUnit.expanded = true;
        syncShown();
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
            collapseToCircles(shadowsUnit, animate);
            collapseToCircles(highlightsUnit, animate);
            return;
        }
        // Already hidden/hiding: repeated calls (frequent model observers)
        // must not restart the fade, or the end action never runs and the
        // groups stay alpha-visible forever.
        handler.removeCallbacks(hideRunnable);
        handler.removeCallbacks(shadowsUnit.collapseRunnable);
        handler.removeCallbacks(highlightsUnit.collapseRunnable);
        cancelUnitMorph(shadowsUnit);
        cancelUnitMorph(highlightsUnit);
        hideCircles();
        boolean wasShown = shown || shadowsUnit.expanded || highlightsUnit.expanded;
        shadowsUnit.expanded = false;
        highlightsUnit.expanded = false;
        if (!wasShown) return;
        setShown(false);
        hideGroup(shadowsGroup, animate);
        hideGroup(highlightsGroup, animate);
    }

    private void cancelUnitMorph(PanelUnit unit) {
        // Invalidate the generation before cancelling, so the cancelled
        // animator's end listener can't run cleanup/onEnd late.
        unit.morphGeneration++;
        if (unit.morphAnimator != null) {
            unit.morphAnimator.cancel();
            unit.morphAnimator = null;
        }
    }

    public boolean isCirclesShown() {
        return shadowsCircle.getVisibility() == View.VISIBLE
                || highlightsCircle.getVisibility() == View.VISIBLE;
    }

    private void showCircles() {
        showCircles(shadowsUnit);
        showCircles(highlightsUnit);
    }

    private void showCircles(PanelUnit unit) {
        if (!alwaysShow || !stillMode.getAsBoolean() || unit.expanded) return;
        android.widget.ImageView circle = unit.circle;
        if (unit.circlesRequested) {
            // Already shown/showing: refresh paths call this constantly in
            // normal use. Restarting the fade-in each time is the idle
            // flicker. If no fade is running, snap any interrupted-morph
            // remnants (partial alpha) straight to the settled state.
            if (!unit.circlesShowAnimating) {
                circle.animate().cancel();
                circle.setAlpha(1f);
                circle.setScaleX(1f);
                circle.setScaleY(1f);
                circle.setVisibility(View.VISIBLE);
            }
            return;
        }
        unit.circlesRequested = true;
        unit.circlesShowAnimating = true;
        int generation = ++unit.circlesAnimGeneration;
        circle.animate().cancel();
        circle.setVisibility(View.VISIBLE);
        circle.setAlpha(0f);
        circle.setScaleX(0.8f);
        circle.setScaleY(0.8f);
        circle.animate().alpha(1f).scaleX(1f).scaleY(1f)
                .setDuration(Motion.durationShort3(circle.getContext()))
                .setInterpolator(Motion.emphasized(circle.getContext()))
                .withEndAction(() -> {
                    if (generation == unit.circlesAnimGeneration) {
                        unit.circlesShowAnimating = false;
                    }
                }).start();
    }

    private void hideCircles() {
        hideCircles(shadowsUnit);
        hideCircles(highlightsUnit);
    }

    private void hideCircles(PanelUnit unit) {
        unit.circlesRequested = false;
        unit.circlesShowAnimating = false;
        unit.circlesAnimGeneration++;
        unit.circle.animate().cancel();
        unit.circle.setAlpha(1f);
        unit.circle.setScaleX(1f);
        unit.circle.setScaleY(1f);
        unit.circle.setVisibility(View.GONE);
    }

    private void scheduleCollapse(PanelUnit unit, long delayMs) {
        handler.removeCallbacks(unit.collapseRunnable);
        handler.postDelayed(unit.collapseRunnable, delayMs);
    }

    private void expandUnit(PanelUnit unit) {
        syncSlidersFromSettings();
        unit.expanded = true;
        syncShown();
        morphUnit(unit, true, true, null);
    }

    private void collapseToCircles(PanelUnit unit, boolean animate) {
        if (!unit.expanded) return;
        handler.removeCallbacks(unit.collapseRunnable);
        // Keep expanded=true until the morph ends so the shown/back state
        // doesn't pop off at collapse start.
        morphUnit(unit, false, animate, () -> {
            unit.expanded = false;
            syncShown();
        });
    }

    /**
     * Morphs one panel between its 44dp circle and its full size. Panels are
     * bias-centred, so growing/shrinking their layout size keeps the centre
     * (the circle position) fixed; the circle crossfades opposite.
     */
    private void morphUnit(PanelUnit unit, boolean expand, boolean animate, Runnable onEnd) {
        int generation = ++unit.morphGeneration;
        if (unit.morphAnimator != null) unit.morphAnimator.cancel();
        // The morph drives this circle from here (crossfade); a pending
        // showCircles fade must not fight it, and the intended end state
        // becomes the panel (expand) or the circle (collapse).
        unit.circlesRequested = !expand;
        unit.circlesShowAnimating = false;
        unit.circlesAnimGeneration++;
        boolean groupWasVisible = unit.group.getVisibility() == View.VISIBLE;
        float density = unit.group.getResources().getDisplayMetrics().density;
        int circlePx = (int) (44f * density);
        int wSpec = View.MeasureSpec.makeMeasureSpec(
                (int) (68f * density), View.MeasureSpec.EXACTLY);
        int hSpec = View.MeasureSpec.makeMeasureSpec(100000, View.MeasureSpec.AT_MOST);
        unit.group.measure(wSpec, hSpec);
        int targetW = unit.group.getMeasuredWidth();
        int targetH = unit.group.getMeasuredHeight();
        unit.group.animate().cancel();
        unit.group.setAlpha(1f);
        unit.group.setScaleX(1f);
        unit.group.setScaleY(1f);
        if (expand) unit.group.setVisibility(View.VISIBLE);
        unit.circle.animate().cancel();
        // A cancelled showCircles fade can leave a partial scale behind;
        // the morph animates alpha only, so reset it or the circle
        // endures at the wrong size after the morph.
        unit.circle.setScaleX(1f);
        unit.circle.setScaleY(1f);
        unit.circle.setVisibility(View.VISIBLE);
        unit.circle.setAlpha(expand ? 1f : 0f);
        if (!animate) {
            restoreWrapSize(unit.group);
            unit.group.setAlpha(1f);
            unit.circle.setAlpha(1f);
            unit.circle.setScaleX(1f);
            unit.circle.setScaleY(1f);
            if (expand) {
                unit.circle.setVisibility(View.GONE);
            } else {
                unit.group.setVisibility(View.GONE);
                unit.circle.setVisibility(View.VISIBLE);
            }
            if (onEnd != null) onEnd.run();
            return;
        }
        // Expand normally starts from the circle: a GONE group's last
        // laid-out size is stale (could still be the full panel), so only
        // reuse the current size when reversing a visible mid-morph panel.
        boolean reversingVisibleMorph = groupWasVisible && unit.group.getWidth() > 0;
        float startW = expand
                ? (reversingVisibleMorph ? unit.group.getWidth() : circlePx)
                : (unit.group.getWidth() > 0 ? unit.group.getWidth() : targetW);
        float startH = expand
                ? (reversingVisibleMorph ? unit.group.getHeight() : circlePx)
                : (unit.group.getHeight() > 0 ? unit.group.getHeight() : targetH);
        final float animStartW = startW;
        final float animStartH = startH;
        final int animTargetW = targetW;
        final int animTargetH = targetH;
        // Apply frame 0 synchronously so the first frost spec/draw already
        // uses the morph-start box (no full-size flash on expand).
        applyMorphFrame(unit, animStartW, animStartH,
                animTargetW, animTargetH, expand, 0f);
        unit.morphAnimator = android.animation.ValueAnimator.ofFloat(0f, 1f);
        unit.morphAnimator.setDuration(Motion.durationShort3(unit.group.getContext()));
        unit.morphAnimator.setInterpolator(expand
                ? Motion.emphasized(unit.group.getContext())
                : Motion.emphasizedDecelerate(unit.group.getContext()));
        unit.morphAnimator.addUpdateListener(animation -> {
            if (generation != unit.morphGeneration) return;
            float fraction = (float) animation.getAnimatedValue();
            applyMorphFrame(unit, animStartW, animStartH,
                    animTargetW, animTargetH, expand, fraction);
        });
        unit.morphAnimator.addListener(new android.animation.AnimatorListenerAdapter() {
            @Override
            public void onAnimationEnd(android.animation.Animator animation) {
                if (generation != unit.morphGeneration) return;
                restoreWrapSize(unit.group);
                unit.group.setAlpha(1f);
                unit.circle.setAlpha(1f);
                unit.circle.setScaleX(1f);
                unit.circle.setScaleY(1f);
                if (expand) {
                    unit.circle.setVisibility(View.GONE);
                } else {
                    unit.group.setVisibility(View.GONE);
                }
                if (onEnd != null) onEnd.run();
            }
        });
        unit.morphAnimator.start();
    }

    private void applyMorphFrame(PanelUnit unit, float startW, float startH,
                                 int targetW, int targetH,
                                 boolean expand, float fraction) {
        int w = Math.round(startW + (targetW - startW) * fraction);
        int h = Math.round(startH + (targetH - startH) * fraction);
        // Fade panel content in/out over the outer part of the travel so it
        // dissolves instead of being sliced by the shrinking box.
        float groupAlpha = expand
                ? Math.min(1f, fraction * 2.5f)
                : Math.max(0f, 1f - fraction * 1.67f);
        ViewGroup.LayoutParams p = unit.group.getLayoutParams();
        p.width = w;
        p.height = h;
        unit.group.setLayoutParams(p);
        unit.group.setAlpha(groupAlpha);
        unit.circle.setAlpha(expand ? 1f - fraction : fraction);
    }

    private void restoreWrapSize(View group) {
        ViewGroup.LayoutParams p = group.getLayoutParams();
        p.width = ViewGroup.LayoutParams.WRAP_CONTENT;
        p.height = ViewGroup.LayoutParams.WRAP_CONTENT;
        group.setLayoutParams(p);
    }

    /** One tone slider's panel+circle pair, with its own morph state. */
    private final class PanelUnit {
        final LinearLayout group;
        final android.widget.ImageView circle;
        final Slider slider;
        final Runnable collapseRunnable;
        boolean expanded;
        boolean interacting;
        /** Intended idle state of the circle, independent of its alpha/scale
         *  mid-animation, so repeated refresh calls can't restart the fade. */
        boolean circlesRequested;
        boolean circlesShowAnimating;
        int circlesAnimGeneration;
        int morphGeneration;
        android.animation.ValueAnimator morphAnimator;

        PanelUnit(LinearLayout group, android.widget.ImageView circle, Slider slider) {
            this.group = group;
            this.circle = circle;
            this.slider = slider;
            this.collapseRunnable = () -> collapseToCircles(this, true);
        }
    }

    /** Touch on a collapsed circle: tap expands only that slider's panel,
     *  vertical drag morphs it and scrubs its slider. */
    private final class CircleTouchHandler implements View.OnTouchListener {
        private final PanelUnit unit;
        private final Slider slider;
        private float downY;
        private float anchorFraction;
        private boolean morphing;

        CircleTouchHandler(PanelUnit unit) {
            this.unit = unit;
            this.slider = unit.slider;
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
                    unit.interacting = true;
                    handler.removeCallbacks(unit.collapseRunnable);
                    return true;
                case android.view.MotionEvent.ACTION_MOVE:
                    if (!morphing) {
                        if (Math.abs(event.getY() - downY) <= 24f * density) return true;
                        morphing = true;
                        expandUnit(unit);
                    }
                    applyScrub(event);
                    return true;
                case android.view.MotionEvent.ACTION_UP:
                    if (!morphing) {
                        expandUnit(unit);
                    } else {
                        applyScrub(event);
                    }
                    unit.interacting = false;
                    scheduleCollapse(unit, 800L);
                    return true;
                case android.view.MotionEvent.ACTION_CANCEL:
                    unit.interacting = false;
                    scheduleCollapse(unit, 800L);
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
                applyFromUi(unit);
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
            // A morph in flight would keep writing sizes/alphas over the
            // instant reset below; cancel it and unwedge the layout size.
            cancelUnitMorph(shadowsUnit);
            cancelUnitMorph(highlightsUnit);
            restoreWrapSize(shadowsGroup);
            restoreWrapSize(highlightsGroup);
            if (alwaysShow && stillMode.getAsBoolean()) {
                shadowsUnit.expanded = false;
                highlightsUnit.expanded = false;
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
        applyFromUi(unitForSlider(slider));
    }

    private void applyFromUi(PanelUnit unit) {
        float shadowsUi = shadowsSlider.getValue() / SCALE;
        float highlightsUi = highlightsSlider.getValue() / SCALE;
        // Parameter space: shadows positive crushes, so invert the UI value.
        captureController.applyLiveToneAdjust(-shadowsUi, highlightsUi);
        shadowsValue.setText(format(shadowsUi));
        highlightsValue.setText(format(highlightsUi));
        updateResetVisibility(shadowsUi, highlightsUi);
        scheduleHide(unit);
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

    /** Per-slider variant: in always-show mode only this unit collapses. */
    private void scheduleHide(PanelUnit unit) {
        if (!alwaysShow) {
            scheduleHide();
            return;
        }
        if (unit == null || !unit.expanded || unit.interacting) return;
        scheduleCollapse(unit, AUTO_HIDE_DELAY_MS);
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
            // Unwedge any explicit morph layout size left by a cancelled morph.
            restoreWrapSize(group);
            group.setAlpha(1f);
            group.setVisibility(View.GONE);
            return;
        }
        group.animate().alpha(0f).scaleX(0.92f).scaleY(0.92f)
                .setDuration(Motion.durationShort2(group.getContext()))
                .setInterpolator(Motion.emphasizedDecelerate(group.getContext()))
                .withEndAction(() -> {
                    if (!shown) {
                        restoreWrapSize(group);
                        group.setVisibility(View.GONE);
                    }
                }).start();
    }

    /** Still-mode gate shared with the QR scanner's still-mode definition. */
    public static boolean isStillMode(CameraMode mode) {
        return mode == CameraMode.PHOTO || mode == CameraMode.MOTION || mode == CameraMode.NIGHT;
    }
}
