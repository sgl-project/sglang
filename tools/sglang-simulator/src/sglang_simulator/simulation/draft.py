"""Sample the number of correct drafts per verify step, excluding the bonus token."""

import random
from decimal import Decimal


class CorrectDraftsDistribution:
    _NUM_SLOTS = 1000
    _ALLOWED_DICT_KEYS = frozenset(
        {
            "histogram",
            "request_profiles",
            "initial_steps",
            "initial_histogram",
            "initial_histograms",
        }
    )

    def __init__(self, distribution, seed: int = 0):
        self.enabled = distribution is not None
        self.max_correct_drafts = 0
        self._rng = random.Random(seed)
        self.slots: tuple[int, ...] = ()
        self._profile_slots: tuple[tuple[int, ...], ...] = ()
        self._remaining_profile_indices: list[int] = []
        # Unified per-step prefix slot tables; both initial_steps+initial_histogram
        # and initial_histograms normalize into this single representation at parse time.
        self._prefix_slots: tuple[tuple[int, ...], ...] = ()
        if not self.enabled:
            return
        if isinstance(distribution, dict):
            self._init_from_dict(distribution)
        else:
            self.slots = self._build_slots(distribution)
            self.max_correct_drafts = len(distribution) - 1

    def _init_from_dict(self, distribution: dict) -> None:
        unknown = set(distribution) - self._ALLOWED_DICT_KEYS
        if unknown:
            raise ValueError(
                f"spec_correct_drafts_histogram has unsupported keys: {sorted(unknown)}"
            )
        has_hist = "histogram" in distribution
        has_profiles = "request_profiles" in distribution
        if has_hist == has_profiles:
            raise ValueError(
                "spec_correct_drafts_histogram dict requires exactly one of "
                "'histogram' or 'request_profiles'"
            )
        if has_profiles:
            profiles = distribution["request_profiles"]
            if not isinstance(profiles, list) or not profiles:
                raise ValueError(
                    "spec_correct_drafts_histogram requires a nonempty request_profiles array"
                )
            self._profile_slots = tuple(
                self._build_slots(profile) for profile in profiles
            )
            if len({len(profile) for profile in profiles}) != 1:
                raise ValueError(
                    "spec_correct_drafts_histogram request profiles must have equal width"
                )
            width = len(profiles[0])
        else:
            histogram = distribution["histogram"]
            self.slots = self._build_slots(histogram)
            width = len(histogram)

        self._prefix_slots = self._parse_prefix_slots(distribution, width)
        self.max_correct_drafts = width - 1

    def _parse_prefix_slots(
        self, distribution: dict, width: int
    ) -> tuple[tuple[int, ...], ...]:
        has_init_steps = "initial_steps" in distribution
        has_init_hist = "initial_histogram" in distribution
        has_init_hists = "initial_histograms" in distribution
        if has_init_hists and (has_init_steps or has_init_hist):
            raise ValueError(
                "spec_correct_drafts_histogram cannot combine 'initial_histograms' "
                "with 'initial_steps' or 'initial_histogram'"
            )
        if has_init_steps != has_init_hist:
            raise ValueError(
                "spec_correct_drafts_histogram requires both 'initial_steps' and "
                "'initial_histogram' when configuring initial verify steps"
            )
        if has_init_steps:
            initial_steps = distribution["initial_steps"]
            if type(initial_steps) is not int or initial_steps <= 0:
                raise ValueError(
                    "spec_correct_drafts_histogram initial_steps must be a positive int"
                )
            initial_hist = distribution["initial_histogram"]
            slots = self._build_slots(initial_hist)
            if len(initial_hist) != width:
                raise ValueError(
                    "spec_correct_drafts_histogram initial_histogram must match steady width"
                )
            return (slots,) * initial_steps
        if has_init_hists:
            initial_hists = distribution["initial_histograms"]
            if not isinstance(initial_hists, list) or not initial_hists:
                raise ValueError(
                    "spec_correct_drafts_histogram requires a nonempty initial_histograms array"
                )
            step_slots = []
            for hist in initial_hists:
                slots = self._build_slots(hist)
                if len(hist) != width:
                    raise ValueError(
                        "spec_correct_drafts_histogram initial_histograms entries must match steady width"
                    )
                step_slots.append(slots)
            return tuple(step_slots)
        return ()

    def _build_slots(self, distribution) -> tuple[int, ...]:
        if not isinstance(distribution, list) or not distribution:
            raise ValueError(
                "spec_correct_drafts_histogram must be a nonempty array of weights"
            )
        weights = []
        for weight in distribution:
            if type(weight) not in (int, float):
                raise ValueError(
                    "spec_correct_drafts_histogram weights must be numbers"
                )
            value = Decimal(str(weight))
            if not value.is_finite() or value < 0:
                raise ValueError(
                    "spec_correct_drafts_histogram weights must be finite and nonnegative"
                )
            weights.append(value)
        total = sum(weights)
        if total == 0:
            raise ValueError(
                "spec_correct_drafts_histogram requires at least one positive weight"
            )
        slots = [weight / total * self._NUM_SLOTS for weight in weights]
        counts = [int(slot) for slot in slots]
        # Assign the remaining slots to the largest fractional remainders.
        order = sorted(
            range(len(slots)), key=lambda i: slots[i] - counts[i], reverse=True
        )
        for i in order[: self._NUM_SLOTS - sum(counts)]:
            counts[i] += 1
        return tuple(
            num_correct_drafts
            for num_correct_drafts, count in enumerate(counts)
            for _ in range(count)
        )

    def sample(self, max_correct_drafts: int, req=None) -> int:
        """Sample correct drafts for one verify step.

        Initial-step counters advance only on sampleable calls
        (``max_correct_drafts > 0``); calls capped at zero return immediately
        without consuming an initial histogram slot.
        """
        if not self.enabled or max_correct_drafts == 0:
            return 0
        if self._prefix_slots:
            if req is None:
                raise ValueError("sampling an initial histogram requires a request")
            step = req.__dict__.get("_sim_draft_step", 0)
            req._sim_draft_step = step + 1
            if step < len(self._prefix_slots):
                return min(
                    self._rng.choice(self._prefix_slots[step]), max_correct_drafts
                )
        slots = self.slots
        if self._profile_slots:
            if req is None:
                raise ValueError("sampling a request profile requires a request")
            index = req.__dict__.get("_sim_draft_profile_index")
            if index is None:
                # Sample without replacement within each cycle so small workloads
                # include the calibrated share of low-acceptance requests.
                if not self._remaining_profile_indices:
                    self._remaining_profile_indices = list(
                        range(len(self._profile_slots))
                    )
                    self._rng.shuffle(self._remaining_profile_indices)
                index = self._remaining_profile_indices.pop()
                req._sim_draft_profile_index = index
            slots = self._profile_slots[index]
        return min(self._rng.choice(slots), max_correct_drafts)
