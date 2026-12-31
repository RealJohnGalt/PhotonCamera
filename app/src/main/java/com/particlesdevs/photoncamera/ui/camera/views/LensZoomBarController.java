package com.particlesdevs.photoncamera.ui.camera.views;

import android.animation.LayoutTransition;
import android.os.Handler;
import android.os.Looper;
import android.view.Gravity;
import android.view.MotionEvent;
import android.view.View;
import android.view.ViewGroup;
import android.widget.FrameLayout;
import android.widget.ImageButton;
import android.widget.LinearLayout;

import androidx.annotation.NonNull;
import androidx.constraintlayout.widget.ConstraintLayout;
import androidx.constraintlayout.widget.ConstraintSet;
import androidx.transition.ChangeBounds;
import androidx.transition.TransitionManager;

import com.google.android.material.slider.Slider;
import com.particlesdevs.photoncamera.R;
import com.particlesdevs.photoncamera.app.PhotonCamera;
import com.particlesdevs.photoncamera.capture.CaptureController;
import com.particlesdevs.photoncamera.capture.ZoomSliderMapper;
import com.particlesdevs.photoncamera.circularbarlib.util.Motion;
import com.particlesdevs.photoncamera.control.Swipe;
import com.particlesdevs.photoncamera.control.Vibration;
import com.particlesdevs.photoncamera.settings.PreferenceKeys;
import com.particlesdevs.photoncamera.ui.camera.viewmodel.CameraFragmentViewModel;

/**
 * Owns the lens pill ({@code lens_zoom_bar}): a lens switcher that morphs in
 * place into a long zoom slider on pinch-to-zoom or a swipe/drag starting on
 * the pill itself, and collapses back after {@link #COLLAPSE_DELAY_MS} of no
 * zoom interaction. While expanded the slider carries a notch per native
 * lens zoom, since the lens buttons are replaced by the slider.
 *
 * <p>The pill's position is user-configurable: {@link #POSITION_CENTER} keeps
 * the horizontal, screen-centered pill; {@link #POSITION_RIGHT} and
 * {@link #POSITION_LEFT} render it vertically docked to that edge, with the
 * zoom-lock pill directly above it. The slider itself turns vertical in
 * those modes (unzoomed at the bottom, zoomed at the top).
 * Position changes are applied through {@link #applyPosition(String, boolean)},
 * which can animate the transition.
 *
 * <p>Dragging the slider drives the same zoom path as the pinch gesture but
 * with {@code sticky=false} so it stays smooth and skips the lens detent snap
 * and hysteresis (native boundaries still auto-switch).
 * The total-zoom indicator above the pill is driven by data binding; only its
 * constraints are managed here.
 */
public class LensZoomBarController implements Swipe.ZoomGestureListener {
    /** Pill docked to the right edge, rendered vertically. */
    public static final String POSITION_RIGHT = "right";
    /** Pill centered horizontally, rendered horizontally. */
    public static final String POSITION_CENTER = "center";
    /** Pill docked to the left edge, rendered vertically. */
    public static final String POSITION_LEFT = "left";

    /** Idle time after the last zoom interaction before the slider collapses. */
    static final long COLLAPSE_DELAY_MS = 2000L;
    private static final int SLIDER_MAX = 1000;
    private static final float SLIDER_TRANSLATION_DP = 8f;

    private final ConstraintLayout container;
    private final FrameLayout bar;
    private final AuxButtonsLayout auxButtons;
    private final View sliderContainer;
    private final Slider slider;
    private final LensNotchView lensNotches;
    private final View lockPill;
    private final ImageButton lockButton;
    private final CaptureController captureController;
    private final CameraFragmentViewModel viewModel;
    private final Vibration haptics;
    private final ZoomHapticGate zoomHapticGate = new ZoomHapticGate();
    private final Handler handler = new Handler(Looper.getMainLooper());
    private final Runnable collapseRunnable = this::collapse;

    private boolean expanded;
    private boolean sliderTouched;
    private boolean pillSwiping;
    /** True while the expand fade-out of the lens buttons is running. */
    private boolean auxFadingOut;
    private float pillAnchorFraction;
    private float pillAnchorX;
    private float pillAnchorY;
    private boolean pillAnchorSet;
    /** Notch progress snapped to on tap, -1 when no notch tap is pending. */
    private int pendingNotchProgress = -1;
    private boolean settingsHidden;
    private boolean resumed;
    /** Tracks the visibility target so repeated layout callbacks don't restart animations. */
    private boolean barShown = true;
    private String currentPosition;
    /** Track fractions of the native lens notches, recomputed on range changes. */
    private java.util.List<Float> notchFractions = java.util.Collections.emptyList();

    public LensZoomBarController(ConstraintLayout container, FrameLayout bar, AuxButtonsLayout auxButtons,
                                 View sliderContainer, Slider slider, LensNotchView lensNotches,
                                 View lockPill, ImageButton lockButton,
                                 CaptureController captureController, CameraFragmentViewModel viewModel) {
        this.container = container;
        this.bar = bar;
        this.auxButtons = auxButtons;
        this.sliderContainer = sliderContainer;
        this.slider = slider;
        this.lensNotches = lensNotches;
        this.lockPill = lockPill;
        this.lockButton = lockButton;
        this.captureController = captureController;
        this.viewModel = viewModel;
        this.haptics = PhotonCamera.getVibration();
    }

    public void init() {
        // The container animates child visibility changes by itself, and its
        // disappear pass resets alpha to 1 before fading out; that fights our
        // own fades (the pill/slider flash back in before hiding). Every
        // visibility-changing child of the container owns its animation, so
        // drop the appear/disappear passes and keep CHANGING for repositioning.
        LayoutTransition transition = container.getLayoutTransition();
        if (transition != null) {
            transition.disableTransitionType(LayoutTransition.APPEARING);
            transition.disableTransitionType(LayoutTransition.DISAPPEARING);
        }
        syncEffectiveLockState();
        updateLockIcon();
        lockButton.setOnClickListener(v -> toggleLock());
        slider.setValueFrom(0f);
        slider.setValueTo(SLIDER_MAX);
        slider.addOnChangeListener((seekBar, value, fromUser) -> {
            if (!fromUser || !isZoomSliderInteractive()) return;
            applySliderProgress(Math.round(value));
        });
        slider.addOnSliderTouchListener(new Slider.OnSliderTouchListener() {
            @Override
            public void onStartTrackingTouch(@NonNull Slider seekBar) {
                if (!resumed || settingsHidden) {
                    sliderTouched = false;
                    return;
                }
                // The user grabbed the slider: hold the expanded state while dragging.
                sliderTouched = true;
                zoomHapticGate.prime(captureController.getZoomRatio());
                handler.removeCallbacks(collapseRunnable);
                if (!expanded) expand();
            }

            @Override
            public void onStopTrackingTouch(@NonNull Slider seekBar) {
                sliderTouched = false;
                if (haptics != null) haptics.confirm();
                if (expanded) scheduleCollapse();
            }
        });
        // Tapping a lens notch (not grabbing the thumb) snaps exactly to
        // that native lens, so a tap on 3.1x lands on 3.1x with no crop
        // instead of wherever the track's tap-to-seek geometry lands.
        slider.setOnTouchListener((view, event) -> {
            float trackWidth = slider.getWidth() - slider.getPaddingLeft()
                    - slider.getPaddingRight();
            if (trackWidth <= 0) return false;
            float fraction = (event.getX() - slider.getPaddingLeft()) / trackWidth;
            switch (event.getActionMasked()) {
                case MotionEvent.ACTION_DOWN: {
                    if (!isZoomSliderInteractive()) return false;
                    float thumbFraction = slider.getValue() / (float) SLIDER_MAX;
                    int nearest = -1;
                    float nearestDist = Float.MAX_VALUE;
                    for (float notch : notchFractions) {
                        float d = Math.abs(fraction - notch);
                        if (d < nearestDist) {
                            nearestDist = d;
                            nearest = Math.round(notch * SLIDER_MAX);
                        }
                    }
                    if (nearest >= 0 && nearestDist <= 0.025f
                            && Math.abs(fraction - thumbFraction) > 0.02f) {
                        pendingNotchProgress = nearest;
                        return true;
                    }
                    return false;
                }
                case MotionEvent.ACTION_MOVE:
                    return pendingNotchProgress >= 0;
                case MotionEvent.ACTION_UP:
                    if (pendingNotchProgress >= 0) {
                        int progress = pendingNotchProgress;
                        pendingNotchProgress = -1;
                        slider.setValue(progress);
                        applySliderProgress(progress);
                        if (haptics != null) haptics.confirm();
                        return true;
                    }
                    return false;
                case MotionEvent.ACTION_CANCEL: {
                    boolean wasPending = pendingNotchProgress >= 0;
                    pendingNotchProgress = -1;
                    return wasPending;
                }
                default:
                    return false;
            }
        });
        // The lens set changes when the facing flips or lenses load; re-evaluate
        // whether the pill should be shown (single-lens devices hide it when collapsed).
        auxButtons.addOnLayoutChangeListener((v, l, t, r, b, ol, ot, or, ob) -> updateBarVisibility(true));
        // Layout changes alone miss the selfie->rear return: refreshZoomRange()
        // runs before binding rebuilds the buttons (still single-lens), and
        // once the bar is GONE the buttons never lay out to fire the listener
        // above. Child add/remove fires even while GONE, so re-evaluate there.
        auxButtons.addOnChildChangeListener(() -> updateBarVisibility(true));
        // Dragging on the pill itself morphs it into the slider and keeps
        // driving the zoom from the finger position (see AuxButtonsLayout).
        auxButtons.setPillSwipeListener(new AuxButtonsLayout.PillSwipeListener() {
            @Override
            public void onPillSwipeStart() {
                if (!resumed || settingsHidden || CaptureController.isProcessing) return;
                pillSwiping = true;
                pillAnchorSet = false;
                pillAnchorFraction = ZoomSliderMapper.zoomToProgress(
                        captureController.getZoomRatio(), SLIDER_MAX,
                        captureController.getMinZoom(), captureController.getMaxZoom())
                        / (float) SLIDER_MAX;
                sliderTouched = true;
                zoomHapticGate.prime(captureController.getZoomRatio());
                handler.removeCallbacks(collapseRunnable);
                if (!expanded) expand();
            }

            @Override
            public void onPillSwipe(float x, float y) {
                if (!pillSwiping || !expanded) return;
                if (!pillAnchorSet) {
                    pillAnchorX = x;
                    pillAnchorY = y;
                    pillAnchorSet = true;
                    return;
                }
                // Relative scrubbing: zoom delta is finger travel since the
                // swipe started, scaled by the full expanded track length.
                // Absolute mapping would jump to wherever the finger sits on
                // the (still morphing) pill, which feels far too severe.
                boolean vertical = !POSITION_CENTER.equals(currentPosition);
                float trackPx = Math.max(1f, expandedLengthPx(vertical)
                        - 2f * slider.getPaddingLeft());
                float delta = vertical
                        ? -(y - pillAnchorY) / trackPx
                        : (x - pillAnchorX) / trackPx;
                float fraction = Math.max(0f, Math.min(1f, pillAnchorFraction + delta));
                int progress = Math.round(fraction * SLIDER_MAX);
                slider.setValue(progress);
                applySliderProgress(progress);
            }

            @Override
            public void onPillSwipeEnd() {
                pillSwiping = false;
                sliderTouched = false;
                if (haptics != null) haptics.confirm();
                if (expanded) scheduleCollapse();
            }
        });
        applyPosition(PreferenceKeys.getLensBarPosition(), false);
        syncNotchFractions();
    }

    /**
     * Applies a slider progress (0..{@link #SLIDER_MAX}) to the zoom with the
     * smooth path: skips the pinch detent snap and hysteresis so dragging
     * feels continuous, but still auto-switches lenses exactly at the native
     * boundary. Shared by slider drags and pill swipes.
     */
    private void applySliderProgress(int progress) {
        if (CaptureController.isProcessing) return;
        float zoom = ZoomSliderMapper.progressToZoom(progress, SLIDER_MAX,
                captureController.getMinZoom(), captureController.getMaxZoom());
        captureController.setZoom(zoom, 0.5f, 0.5f, false);
        zoomHaptic(captureController.getZoomRatio());
        viewModel.setZoomRatio(captureController.getZoomRatio());
        viewModel.setZoomOffNative(
                !captureController.isZoomOnNative(captureController.getZoomRatio()));
        if (expanded) scheduleCollapse();
    }

    /**
     * Length (px) of the expanded slider along its axis. Centered mode uses
     * the container width inset by the edge protection margin (capped), so
     * the morphed slider is long but never touches the screen edges; side
     * modes keep the standard length, capped to the space above the bar.
     */
    private int expandedLengthPx(boolean vertical) {
        int lengthPx = (int) container.getResources()
                .getDimension(R.dimen.lens_zoom_slider_width);
        float density = container.getResources().getDisplayMetrics().density;
        int insetPx = (int) (16f * density);
        if (!vertical) {
            if (container.getWidth() <= 0) return lengthPx;
            int available = container.getWidth() - 2 * insetPx;
            if (available <= 0) return lengthPx;
            if (available < lengthPx) return available;
            int capPx = (int) (480f * density);
            return Math.min(available, capPx);
        }
        int available = Integer.MAX_VALUE;
        if (bar.getBottom() > 0) available = Math.min(available, bar.getBottom() - insetPx);
        if (container.getHeight() > 0) {
            available = Math.min(available, container.getHeight() - 2 * insetPx);
        }
        if (available == Integer.MAX_VALUE) return lengthPx;
        return Math.max(0, Math.min(lengthPx, available));
    }

    /**
     * Applies the configured pill position ({@code "right"}, {@code "center"} or
     * {@code "left"}). Unknown values fall back to {@code "right"}. When
     * {@code animate} is set and the position actually changes, the pill,
     * lock pill, slider and indicator glide to their new anchors.
     */
    public void applyPosition(String position, boolean animate) {
        String normalized = normalize(position);
        if (normalized.equals(currentPosition)) {
            // Constraints are already correct; re-sync visibility so a pill
            // hidden by onPause() animates back in on resume.
            updateBarVisibility(animate);
            return;
        }
        boolean vertical = !POSITION_CENTER.equals(normalized);
        boolean left = POSITION_LEFT.equals(normalized);
        // The morph geometry differs per position; collapse instantly first.
        if (expanded) collapseExpanded(false);
        if (animate && currentPosition != null) {
            TransitionManager.beginDelayedTransition(container, new ChangeBounds()
                    .setDuration(Motion.durationMedium1(container.getContext()))
                    .setInterpolator(Motion.emphasized(container.getContext())));
        }
        auxButtons.setOrientation(vertical ? LinearLayout.VERTICAL : LinearLayout.HORIZONTAL);
        auxButtons.setVerticalOrder(vertical);
        applySliderGeometry(vertical);
        ConstraintSet set = new ConstraintSet();
        set.clone(container);
        if (vertical) {
            applyVerticalConstraints(set, left);
        } else {
            applyCenteredConstraints(set);
        }
        set.applyTo(container);
        currentPosition = normalized;
        updateBarVisibility(animate);
    }

    private static String normalize(String position) {
        if (POSITION_LEFT.equals(position)) return POSITION_LEFT;
        if (POSITION_CENTER.equals(position)) return POSITION_CENTER;
        return POSITION_RIGHT;
    }

    /**
     * Vertical modes render the slider vertically too: it is rotated
     * counter-clockwise so the start (unzoomed) sits at the bottom and the
     * end (zoomed) at the top. The slider layer always fills the bar; the
     * bar itself grows to the slider length while expanded (see
     * {@link #applyBarMorph(boolean, boolean)}). The notch overlay mirrors
     * the slider's layout and rotation so its fractions stay aligned.
     */
    private void applySliderGeometry(boolean vertical) {
        int lengthPx = expandedLengthPx(vertical);
        int thicknessPx = (int) container.getResources().getDimension(R.dimen.lens_zoom_slider_thickness);
        // Fixed-size layer (not match-parent): while the bar morphs back to
        // wrap-content width, a match-parent child would flash the bar to
        // full width. Centered, the bar clips the layer as it grows/shrinks.
        ViewGroup.LayoutParams containerParams = sliderContainer.getLayoutParams();
        if (vertical) {
            containerParams.width = thicknessPx;
            containerParams.height = lengthPx;
        } else {
            containerParams.width = lengthPx;
            containerParams.height = ViewGroup.LayoutParams.MATCH_PARENT;
        }
        if (containerParams instanceof FrameLayout.LayoutParams) {
            ((FrameLayout.LayoutParams) containerParams).gravity = Gravity.CENTER;
        }
        sliderContainer.setLayoutParams(containerParams);
        ViewGroup.LayoutParams sliderParams = slider.getLayoutParams();
        ViewGroup.LayoutParams notchParams = lensNotches.getLayoutParams();
        if (vertical) {
            sliderParams.width = lengthPx;
            sliderParams.height = thicknessPx;
            notchParams.width = lengthPx;
            notchParams.height = thicknessPx;
            slider.setRotation(-90f);
            lensNotches.setRotation(-90f);
        } else {
            sliderParams.width = ViewGroup.LayoutParams.MATCH_PARENT;
            sliderParams.height = thicknessPx;
            notchParams.width = ViewGroup.LayoutParams.MATCH_PARENT;
            notchParams.height = thicknessPx;
            slider.setRotation(0f);
            lensNotches.setRotation(0f);
        }
        if (sliderParams instanceof FrameLayout.LayoutParams) {
            ((FrameLayout.LayoutParams) sliderParams).gravity = Gravity.CENTER;
        }
        if (notchParams instanceof FrameLayout.LayoutParams) {
            ((FrameLayout.LayoutParams) notchParams).gravity = Gravity.CENTER;
        }
        slider.setLayoutParams(sliderParams);
        lensNotches.setLayoutParams(notchParams);
    }

    /** Docked to the edge: vertical pill, lock pill above it, slider/indicator above the stack. */
    private void applyVerticalConstraints(ConstraintSet set, boolean left) {
        int edge = (int) container.getResources().getDimension(R.dimen.aux_container_margin);
        int gap = (int) container.getResources().getDimension(R.dimen.lens_zoom_stack_gap);
        int edgeAnchor = left ? ConstraintSet.START : ConstraintSet.END;
        int innerAnchor = left ? ConstraintSet.END : ConstraintSet.START;

        set.connect(R.id.lens_zoom_bar, edgeAnchor, R.id.camera_container, edgeAnchor);
        set.clear(R.id.lens_zoom_bar, innerAnchor);
        set.setMargin(R.id.lens_zoom_bar, edgeAnchor, edge);
        set.setMargin(R.id.lens_zoom_bar, innerAnchor, 0);

        set.connect(R.id.zoom_lock_pill, ConstraintSet.BOTTOM, R.id.lens_zoom_bar, ConstraintSet.TOP);
        set.connect(R.id.zoom_lock_pill, edgeAnchor, R.id.lens_zoom_bar, edgeAnchor);
        set.clear(R.id.zoom_lock_pill, innerAnchor);
        set.clear(R.id.zoom_lock_pill, ConstraintSet.TOP);
        set.setMargin(R.id.zoom_lock_pill, ConstraintSet.BOTTOM, gap);
        set.setMargin(R.id.zoom_lock_pill, edgeAnchor, 0);
        set.setMargin(R.id.zoom_lock_pill, innerAnchor, 0);

        set.connect(R.id.zoom_indicator, ConstraintSet.BOTTOM, R.id.lens_zoom_bar, ConstraintSet.TOP);
        set.connect(R.id.zoom_indicator, edgeAnchor, R.id.lens_zoom_bar, edgeAnchor);
        set.clear(R.id.zoom_indicator, innerAnchor);
    }

    /** Centered horizontal pill with the lock pill beside it (original layout). */
    private void applyCenteredConstraints(ConstraintSet set) {
        int gap = (int) container.getResources().getDimension(R.dimen.lens_zoom_stack_gap);

        set.connect(R.id.lens_zoom_bar, ConstraintSet.START, R.id.camera_container, ConstraintSet.START);
        set.connect(R.id.lens_zoom_bar, ConstraintSet.END, R.id.camera_container, ConstraintSet.END);
        set.setHorizontalBias(R.id.lens_zoom_bar, 0.5f);
        set.setMargin(R.id.lens_zoom_bar, ConstraintSet.START, 0);
        set.setMargin(R.id.lens_zoom_bar, ConstraintSet.END, 0);
        // Center the pill in the band between the viewfinder frame bottom
        // (bottom_controls_boundary) and the shutter band (layout_bottombar),
        // equally spaced, instead of straddling the frame edge. The zoom
        // stack above the pill follows via its relative constraints.
        set.connect(R.id.lens_zoom_bar, ConstraintSet.TOP, R.id.bottom_controls_boundary, ConstraintSet.BOTTOM);
        set.connect(R.id.lens_zoom_bar, ConstraintSet.BOTTOM, R.id.layout_bottombar, ConstraintSet.TOP);
        set.setVerticalBias(R.id.lens_zoom_bar, 0.62f);
        set.setMargin(R.id.lens_zoom_bar, ConstraintSet.TOP, 0);
        set.setMargin(R.id.lens_zoom_bar, ConstraintSet.BOTTOM, 0);

        set.connect(R.id.zoom_lock_pill, ConstraintSet.START, R.id.lens_zoom_bar, ConstraintSet.END);
        set.connect(R.id.zoom_lock_pill, ConstraintSet.TOP, R.id.lens_zoom_bar, ConstraintSet.TOP);
        set.connect(R.id.zoom_lock_pill, ConstraintSet.BOTTOM, R.id.lens_zoom_bar, ConstraintSet.BOTTOM);
        set.clear(R.id.zoom_lock_pill, ConstraintSet.END);
        set.setMargin(R.id.zoom_lock_pill, ConstraintSet.START, gap);
        set.setMargin(R.id.zoom_lock_pill, ConstraintSet.BOTTOM, 0);

        set.connect(R.id.zoom_indicator, ConstraintSet.BOTTOM, R.id.lens_zoom_bar, ConstraintSet.TOP);
        set.connect(R.id.zoom_indicator, ConstraintSet.START, R.id.lens_zoom_bar, ConstraintSet.START);
        set.connect(R.id.zoom_indicator, ConstraintSet.END, R.id.lens_zoom_bar, ConstraintSet.END);
    }

    /** Called on every handled pinch-to-zoom movement. Expands and restarts the 2s timer. */
    @Override
    public void onZoomGesture() {
        if (!resumed || settingsHidden) return;
        zoomHaptic(captureController.getZoomRatio());
        if (!expanded) expand();
        syncSlider();
        scheduleCollapse();
    }

    /** Primes the fallback gate so a pinch only ticks once the indicator steps. */
    @Override
    public void onZoomGestureStart() {
        zoomHapticGate.prime(captureController.getZoomRatio());
    }

    /**
     * Zoom detent feedback: composed primitives play on every movement, while
     * fallback effects are gated to displayed indicator steps.
     */
    private void zoomHaptic(float zoomRatio) {
        if (haptics == null) return;
        if (haptics.usesComposedPrimitives()) {
            haptics.zoomDetent();
            return;
        }
        if (zoomHapticGate.accept(zoomRatio)) {
            haptics.zoomDetent();
        }
    }

    /** Called when the bound zoom ratio changes (pinch, slider, lens switch). */
    public void onZoomChanged(float zoomRatio) {
        hideAuxButtonsForSlider();
        if (resumed && !settingsHidden && !sliderTouched && expanded) {
            slider.setValue(ZoomSliderMapper.zoomToProgress(zoomRatio, SLIDER_MAX,
                    captureController.getMinZoom(), captureController.getMaxZoom()));
            syncNotches();
        }
    }

    /** Called after the lens set or active camera changes (range may have changed). */
    public void refreshZoomRange() {
        syncEffectiveLockState();
        applySliderGeometry(!POSITION_CENTER.equals(currentPosition));
        syncNotchFractions();
        syncSlider();
        updateBarVisibility(true);
        if (expanded) scheduleCollapse();
    }

    public void setSettingsHidden(boolean hidden) {
        // BR._all notifications are frequent (bitmap/orientation updates). Do not
        // treat repeated false notifications as a new visibility transition, or
        // they would cancel a pending auto-hide without rescheduling it.
        if (settingsHidden == hidden) return;
        settingsHidden = hidden;
        if (hidden) {
            handler.removeCallbacks(collapseRunnable);
            expanded = false;
            resetSlider();
        }
        updateBarVisibility(true);
    }

    /** Marks the controller active; CameraFragment reapplies the preference afterward. */
    public void onResume() {
        resumed = true;
        // Settings can change while the camera is paused; re-evaluate the
        // effective lock before the camera model is used again.
        syncEffectiveLockState();
    }

    public void onPause() {
        resumed = false;
        handler.removeCallbacks(collapseRunnable);
        expanded = false;
        zoomHapticGate.reset();
        resetSlider();
        updateBarVisibility(false);
    }

    /** Instantly returns the bar to its collapsed pill form (pause, settings). */
    private void resetSlider() {
        sliderTouched = false;
        pillSwiping = false;
        handler.removeCallbacks(collapseRunnable);
        applyBarMorph(false, false);
        sliderContainer.animate().cancel();
        sliderContainer.setAlpha(1f);
        sliderContainer.setTranslationY(0f);
        sliderContainer.setScaleY(1f);
        sliderContainer.setVisibility(View.GONE);
        auxButtons.animate().cancel();
        auxButtons.setSuppressVisibility(false);
        auxButtons.setEnabled(true);
        auxButtons.setAlpha(1f);
        auxButtons.setScaleX(1f);
        auxButtons.setScaleY(1f);
        auxButtons.setVisibility(View.VISIBLE);
    }

    private boolean isZoomSliderInteractive() {
        return resumed && !settingsHidden && expanded;
    }

    /** Fades the slider layer in over the (already morphing) bar. */
    private void showSlider(boolean animate) {
        boolean wasVisible = sliderContainer.getVisibility() == View.VISIBLE;
        sliderContainer.animate().cancel();
        sliderContainer.setVisibility(View.VISIBLE);
        if (animate) {
            if (!wasVisible) {
                sliderContainer.setAlpha(0f);
                sliderContainer.setTranslationY(translationPx());
                // Morph out of the pill: grow from its bottom edge.
                sliderContainer.setPivotY(sliderBottomPivotY());
                sliderContainer.setScaleY(0.6f);
            }
            sliderContainer.animate().alpha(1f).translationY(0f).scaleY(1f)
                    .setDuration(Motion.durationShort3(sliderContainer.getContext()))
                    .setInterpolator(Motion.emphasized(sliderContainer.getContext())).start();
        } else {
            sliderContainer.setAlpha(1f);
            sliderContainer.setTranslationY(0f);
            sliderContainer.setScaleY(1f);
        }
        syncSlider();
    }

    /** Fades the slider layer out; the bar itself shrinks in collapseExpanded. */
    private void hideSlider(boolean animate) {
        sliderContainer.animate().cancel();
        if (!animate) {
            resetSlider();
            return;
        }
        sliderContainer.setPivotY(sliderBottomPivotY());
        sliderContainer.animate().alpha(0f).translationY(translationPx()).scaleY(0.6f)
                .setDuration(Motion.durationShort2(sliderContainer.getContext()))
                .setInterpolator(Motion.emphasizedDecelerate(sliderContainer.getContext()))
                .withEndAction(() -> {
                    if (!expanded) {
                        sliderContainer.setVisibility(View.GONE);
                        sliderContainer.setAlpha(1f);
                        sliderContainer.setTranslationY(0f);
                        sliderContainer.setScaleY(1f);
                    }
                }).start();
    }

    private void expand() {
        if (expanded) return;
        expanded = true;
        handler.removeCallbacks(collapseRunnable);
        // Recompute the fixed slider-layer size with the live container
        // width: at init the container is unmeasured, which would leave the
        // layer (and its notches) stuck at the default length, misaligned
        // with the morphed bar and its tap-to-seek fractions.
        applySliderGeometry(!POSITION_CENTER.equals(currentPosition));
        applyBarMorph(true, true);
        showSlider(true);
        // The lens buttons give way to the slider layer (and stop taking
        // touches, so their fading labels can't be tapped through). The
        // suppress flag also stops lens-switch rebinds from resurrecting
        // them mid-slide (their updateVisibility would set VISIBLE again).
        auxButtons.setSuppressVisibility(true);
        auxButtons.setEnabled(false);
        auxButtons.animate().cancel();
        auxFadingOut = true;
        auxButtons.animate().alpha(0f).scaleX(0.92f).scaleY(0.92f)
                .setDuration(Motion.durationShort3(auxButtons.getContext()))
                .setInterpolator(Motion.emphasizedDecelerate(auxButtons.getContext()))
                .withEndAction(() -> {
                    auxFadingOut = false;
                    if (expanded) auxButtons.setVisibility(View.INVISIBLE);
                }).start();
        updateBarVisibility(true);
        scheduleCollapse();
    }

    private void collapse() {
        collapseExpanded(true);
    }

    private void collapseExpanded(boolean animate) {
        boolean wasExpanded = expanded;
        expanded = false;
        handler.removeCallbacks(collapseRunnable);
        if (wasExpanded && animate) {
            // Fade the slider layer out first, then shrink the bar and bring
            // the lens buttons back: shrinking to wrap-content while the wide
            // layer is still visible makes the bar flash to full width, and
            // showing the buttons under the fading slider layer leaves ghost
            // labels that intercept taps meant for the slider.
            hideSlider(true);
            sliderContainer.postDelayed(() -> {
                if (!expanded) {
                    applyBarMorph(false, true);
                    showAuxButtons(true);
                }
            }, Motion.durationShort2(container.getContext()) + 16L);
        } else {
            if (wasExpanded) applyBarMorph(false, animate);
            hideSlider(animate);
            showAuxButtons(animate);
        }
        updateBarVisibility(animate);
    }

    /**
     * Lens switches rebind the aux model mid-slide, and its visibility
     * refresh resurrects the buttons behind the slider. While expanded,
     * force them back hidden at those refresh points (but never fight the
     * expand fade-out animation itself).
     */
    private void hideAuxButtonsForSlider() {
        if (!expanded || auxFadingOut) return;
        if (auxButtons.getVisibility() != View.VISIBLE && auxButtons.getAlpha() <= 0.99f) {
            return;
        }
        auxButtons.animate().cancel();
        auxButtons.setAlpha(0f);
        auxButtons.setScaleX(0.92f);
        auxButtons.setScaleY(0.92f);
        auxButtons.setVisibility(View.INVISIBLE);
    }

    private void showAuxButtons(boolean animate) {
        auxFadingOut = false;
        auxButtons.setSuppressVisibility(false);
        auxButtons.animate().cancel();
        auxButtons.setEnabled(true);
        if (animate) {
            auxButtons.setVisibility(View.VISIBLE);
            auxButtons.animate().alpha(1f).scaleX(1f).scaleY(1f)
                    .setDuration(Motion.durationShort3(auxButtons.getContext()))
                    .setInterpolator(Motion.emphasized(auxButtons.getContext())).start();
        } else {
            auxButtons.setAlpha(1f);
            auxButtons.setScaleX(1f);
            auxButtons.setScaleY(1f);
            auxButtons.setVisibility(View.VISIBLE);
        }
    }

    /**
     * Grows/shrinks the bar itself between pill size (wrap content) and the
     * long slider size, keeping the cross dimension at its current pill size
     * so the morph reads as the pill stretching along its own axis.
     */
    private void applyBarMorph(boolean expanded, boolean animate) {
        if (currentPosition == null) return;
        boolean vertical = !POSITION_CENTER.equals(currentPosition);
        int lengthPx = expandedLengthPx(vertical);
        int thicknessPx = (int) container.getResources()
                .getDimension(R.dimen.lens_zoom_slider_thickness);
        ConstraintSet set = new ConstraintSet();
        set.clone(container);
        if (expanded) {
            int cross = vertical
                    ? (bar.getWidth() > 0 ? bar.getWidth() : thicknessPx)
                    : (bar.getHeight() > 0 ? bar.getHeight() : thicknessPx);
            if (vertical) {
                set.constrainWidth(R.id.lens_zoom_bar, cross);
                set.constrainHeight(R.id.lens_zoom_bar, lengthPx);
            } else {
                set.constrainWidth(R.id.lens_zoom_bar, lengthPx);
                set.constrainHeight(R.id.lens_zoom_bar, cross);
            }
        } else {
            set.constrainWidth(R.id.lens_zoom_bar, ConstraintSet.WRAP_CONTENT);
            set.constrainHeight(R.id.lens_zoom_bar, ConstraintSet.WRAP_CONTENT);
        }
        if (animate) {
            TransitionManager.beginDelayedTransition(container, new ChangeBounds()
                    .setDuration(Motion.durationShort3(container.getContext()))
                    .setInterpolator(Motion.emphasized(container.getContext())));
        }
        set.applyTo(container);
    }

    /** Recomputes notch fractions from the active lens set's native zooms. */
    private void syncNotchFractions() {
        float minZoom = captureController.getMinZoom();
        float maxZoom = captureController.getMaxZoom();
        java.util.List<Float> fractions = new java.util.ArrayList<>();
        if (maxZoom > minZoom) {
            for (float nativeZoom : captureController.getNativeZoomRatios()) {
                float fraction = ZoomSliderMapper.zoomToProgress(
                        nativeZoom, SLIDER_MAX, minZoom, maxZoom) / (float) SLIDER_MAX;
                if (!fractions.isEmpty()
                        && Math.abs(fraction - fractions.get(fractions.size() - 1)) < 0.002f) {
                    continue;
                }
                fractions.add(fraction);
            }
        }
        notchFractions = fractions.size() > 1 ? fractions : java.util.Collections.emptyList();
        if (lensNotches != null) lensNotches.setNotches(notchFractions);
        syncNotches();
    }

    private void syncNotches() {
        if (lensNotches == null) return;
        lensNotches.setActiveFraction(slider.getValue() / (float) SLIDER_MAX);
    }

    /** Bottom-edge pivot for the slider morph, valid even before first layout. */
    private float sliderBottomPivotY() {
        if (sliderContainer.getHeight() > 0) return sliderContainer.getHeight();
        ViewGroup.LayoutParams params = sliderContainer.getLayoutParams();
        if (params != null && params.height > 0) return params.height;
        if (slider.getHeight() > 0) return slider.getHeight();
        return sliderContainer.getResources().getDimension(R.dimen.lens_zoom_slider_thickness);
    }

    private float translationPx() {
        return SLIDER_TRANSLATION_DP * sliderContainer.getResources().getDisplayMetrics().density;
    }

    private void scheduleCollapse() {
        handler.removeCallbacks(collapseRunnable);
        handler.postDelayed(collapseRunnable, COLLAPSE_DELAY_MS);
    }

    private void syncSlider() {
        slider.setValue(ZoomSliderMapper.zoomToProgress(viewModel.getZoomRatio(), SLIDER_MAX,
                captureController.getMinZoom(), captureController.getMaxZoom()));
        syncNotches();
    }

    private void updateBarVisibility(boolean animate) {
        // Single-lens devices keep the current behaviour (no pill) until a pinch
        // reveals the slider; the settings bar hides the whole pill.
        // The lock pill follows the lens pill (a lock is meaningless with one lens),
        // and stays hidden in video logical mode (member switches never reopen).
        boolean show = !settingsHidden && (expanded || auxButtons.getChildCount() > 1);
        // While expanded the bar is the slider; the lock pill would only be
        // pushed along (or off) by the morph, so it hides until collapse.
        boolean showLock = show && !expanded && !isVideoLogicalActive()
                && PreferenceKeys.isAutoZoomSwitchOn();
        if (show == barShown) {
            // The lens pill is unchanged, but the lock pill may still need a
            // visibility update (e.g. entering/leaving logical mode).
            hideAuxButtonsForSlider();
            syncLockVisibility(animate, showLock);
            return;
        }
        barShown = show;
        if (show) {
            if (animate) {
                animateIn(bar);
                syncLockPillPivot();
            } else {
                showNow(bar);
            }
            if (showLock) {
                if (animate) {
                    animateIn(lockPill);
                } else {
                    showNow(lockPill);
                }
            } else {
                hideLockPill(false);
            }
        } else if (animate) {
            animateOut(bar);
            syncLockPillPivot();
            animateOut(lockPill);
        } else {
            bar.animate().cancel();
            lockPill.animate().cancel();
            bar.setVisibility(View.GONE);
            lockPill.setVisibility(View.GONE);
        }
    }

    private boolean isVideoLogicalActive() {
        try {
            return captureController != null && captureController.isVideoLogicalActive();
        } catch (Exception e) {
            return false;
        }
    }

    /** Updates only the lock pill when the lens pill visibility is unchanged. */
    private void syncLockVisibility(boolean animate, boolean showLock) {
        boolean lockShown = lockPill.getVisibility() == View.VISIBLE;
        if (showLock == lockShown) return;
        if (showLock) {
            syncLockPillPivot();
            if (animate) {
                animateIn(lockPill);
            } else {
                showNow(lockPill);
            }
        } else {
            hideLockPill(animate);
        }
    }

    /** Hides the lock pill independently of the lens pill state. */
    private void hideLockPill(boolean animate) {
        if (animate) {
            syncLockPillPivot();
            lockPill.animate().alpha(0f).scaleX(0.85f).scaleY(0.85f)
                    .setDuration(Motion.durationShort4(lockPill.getContext()))
                    .setInterpolator(Motion.emphasizedDecelerate(lockPill.getContext()))
                    .withEndAction(() -> lockPill.setVisibility(View.GONE)).start();
        } else {
            lockPill.animate().cancel();
            lockPill.setVisibility(View.GONE);
        }
    }

    /**
     * Scales the lock pill around the lens pill's centre (instead of its own),
     * so on show/hide the two read as one rigid unit — the lock pill glides
     * toward the lens pill as it shrinks rather than shrinking in place.
     */
    private void syncLockPillPivot() {
        if (bar.getWidth() <= 0 || bar.getHeight() <= 0) {
            return;
        }
        lockPill.setPivotX(bar.getLeft() + bar.getWidth() / 2f - lockPill.getLeft());
        lockPill.setPivotY(bar.getTop() + bar.getHeight() / 2f - lockPill.getTop());
    }

    private void showNow(View view) {
        view.animate().cancel();
        view.setAlpha(1f);
        view.setScaleX(1f);
        view.setScaleY(1f);
        view.setVisibility(View.VISIBLE);
    }

    private void animateIn(View view) {
        if (view.getVisibility() != View.VISIBLE) {
            view.setAlpha(0f);
            view.setScaleX(0.85f);
            view.setScaleY(0.85f);
        }
        view.setVisibility(View.VISIBLE);
        view.animate().alpha(1f).scaleX(1f).scaleY(1f)
                .setDuration(Motion.durationShort4(view.getContext()))
                .setInterpolator(Motion.emphasized(view.getContext()))
                .start();
    }

    private void animateOut(View view) {
        view.animate().alpha(0f).scaleX(0.85f).scaleY(0.85f)
                .setDuration(Motion.durationShort4(view.getContext()))
                .setInterpolator(Motion.emphasizedDecelerate(view.getContext()))
                .withEndAction(() -> {
                    if (!barShown) view.setVisibility(View.GONE);
                }).start();
    }

    private void toggleLock() {
        boolean locked = !PreferenceKeys.isZoomLockOn();
        if (haptics != null) haptics.toggle(locked);
        captureController.setLensSwitchLocked(locked);
        PreferenceKeys.setZoomLock(locked);
        syncEffectiveLockState();
        updateLockIcon();
        // The zoom range changed (full facing range vs current lens window).
        refreshZoomRange();
    }

    /**
     * Effective zoom-lock state. The photo-mode auto-switch/lock preferences
     * apply to physical lens switches, but video logical members switch on the
     * already-open logical device; locking them would make the pill and the
     * logical zoom range unreachable. Re-read on every open so Settings and
     * mode changes apply without a restart.
     */
    private void syncEffectiveLockState() {
        try {
            captureController.setLensSwitchLocked(LensSwitchLockPolicy.isLocked(
                    PreferenceKeys.isAutoZoomSwitchOn(),
                    PreferenceKeys.isZoomLockOn(),
                    isVideoLogicalActive()));
        } catch (Exception e) {
            // Controller not ready; init/refresh paths retry later.
        }
    }

    private void updateLockIcon() {
        boolean locked = captureController.isLensSwitchLocked();
        lockButton.setImageResource(locked ? R.drawable.ic_zoom_lock : R.drawable.ic_zoom_lock_open);
        lockButton.setContentDescription(lockButton.getContext().getString(
                locked ? R.string.zoom_unlock_desc : R.string.zoom_lock_desc));
    }
}
