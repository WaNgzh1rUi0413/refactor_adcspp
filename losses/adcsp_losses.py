"""TensorFlow losses for the AdCSPP behavior model."""

from __future__ import annotations

import tensorflow as tf


class AdCSPPSurvivalLoss:
    """Right-censoring-aware survival loss for click and post-click conversion.

    For a constant hazard over the observation window, the window-level
    negative log-likelihood of a *fully observed* sample is

        -delta * log(p) - (1 - delta) * log(1 - p)

    which is exactly binary cross-entropy (``delta`` is the observed event
    indicator and ``p = 1 - exp(-integral lambda) = 1 - S(W)``).  Binary
    cross-entropy is therefore the correct survival objective only when every
    observation window is mature.

    The genuinely survival-specific piece required by the design document
    (section 7.3) is right-censoring: a sample whose window has not fully
    matured has only been observed for a fraction ``c`` of the window, so its
    "no event" evidence must be down-weighted.  Under the constant-hazard
    assumption ``S(c*W) = S(W)**c``, hence the negative term becomes
    ``-c * log(1 - p)``.  ``observed_fraction`` in ``(0, 1]`` carries ``c``;
    when it is omitted every sample is treated as fully observed (``c = 1``)
    and the loss reduces exactly to the previous masked Bernoulli behavior.
    """

    def __init__(self, conversion_weight: float = 2.0):
        self.conversion_weight = float(conversion_weight)

    @staticmethod
    def _element_nll(probability, label, observed_fraction):
        probability = tf.clip_by_value(tf.cast(probability, tf.float32), 1e-6, 1.0 - 1e-6)
        label = tf.cast(label, tf.float32)
        log_p = tf.math.log(probability)
        log_1mp = tf.math.log(1.0 - probability)
        if observed_fraction is None:
            fraction = tf.ones_like(label)
        else:
            fraction = tf.clip_by_value(tf.cast(observed_fraction, tf.float32), 0.0, 1.0)
        # delta * (-log p) is the event-within-window term; the censored
        # survival term (1 - delta) * c * (-log(1 - p)) down-weights immature
        # windows instead of counting them as full negatives.
        return -(label * log_p + (1.0 - label) * fraction * log_1mp)

    def __call__(
        self,
        click_probability,
        click_label,
        conversion_probability,
        conversion_label,
        mask=None,
        conversion_mask=None,
        click_observed_fraction=None,
        conversion_observed_fraction=None,
    ):
        click_label = tf.cast(click_label, tf.float32)
        conversion_label = tf.cast(conversion_label, tf.float32)
        click_mask = tf.ones_like(click_label) if mask is None else tf.cast(mask, tf.float32)
        conversion_mask = click_mask if conversion_mask is None else tf.cast(conversion_mask, tf.float32)
        click_element_loss = self._element_nll(click_probability, click_label, click_observed_fraction)
        conversion_element_loss = self._element_nll(conversion_probability, conversion_label, conversion_observed_fraction)
        click_denominator = tf.maximum(tf.reduce_sum(click_mask), 1.0)
        conversion_denominator = tf.maximum(tf.reduce_sum(conversion_mask), 1.0)
        click_loss = tf.reduce_sum(click_element_loss * click_mask) / click_denominator
        conversion_loss = tf.reduce_sum(conversion_element_loss * conversion_mask) / conversion_denominator
        return {
            "loss": click_loss + self.conversion_weight * conversion_loss,
            "click_loss": click_loss,
            "conversion_loss": conversion_loss,
        }


class ExposureOpportunityLoss:
    """Exponential point-process NLL for observed inter-exposure gaps."""

    def __init__(self, minimum_rate: float = 1e-6):
        self.minimum_rate = float(minimum_rate)

    def __call__(self, rate, gap_seconds, mask=None):
        rate = tf.maximum(tf.cast(rate, tf.float32), self.minimum_rate)
        gap_seconds = tf.maximum(tf.cast(gap_seconds, tf.float32), 0.0)
        element_loss = rate * gap_seconds - tf.math.log(rate)
        if mask is None:
            return tf.reduce_mean(element_loss)
        mask = tf.cast(mask, tf.float32)
        return tf.reduce_sum(element_loss * mask) / tf.maximum(tf.reduce_sum(mask), 1.0)


class AdSelectionLoss:
    """Masked conditional cross-entropy for the observed selected candidate."""

    def __call__(self, logits, selected_index, valid_mask=None):
        logits = tf.cast(logits, tf.float32)
        selected_index = tf.cast(selected_index, tf.int32)
        if valid_mask is not None:
            valid_mask = tf.cast(valid_mask, tf.bool)
            logits = tf.where(valid_mask, logits, tf.constant(-1e9, dtype=logits.dtype))
        return tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(selected_index, logits))


class AdCSPPJointLoss:
    """Joint objective for opportunity timing and candidate selection."""

    def __init__(self, opportunity_weight: float = 1.0, selection_weight: float = 1.0):
        self.opportunity_weight = float(opportunity_weight)
        self.selection_weight = float(selection_weight)
        self.opportunity_loss = ExposureOpportunityLoss()
        self.selection_loss = AdSelectionLoss()

    def __call__(self, opportunity_rate, gap_seconds, selection_logits, selected_index, valid_mask=None, gap_mask=None):
        opportunity = self.opportunity_loss(opportunity_rate, gap_seconds, gap_mask)
        selection = self.selection_loss(selection_logits, selected_index, valid_mask)
        total = self.opportunity_weight * opportunity + self.selection_weight * selection
        return {"loss": total, "opportunity_loss": opportunity, "selection_loss": selection}

