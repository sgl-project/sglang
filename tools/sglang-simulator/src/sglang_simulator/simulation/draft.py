"""Sample the number of correct drafts per verify step, excluding the bonus token."""

import random
from decimal import Decimal


class CorrectDraftsDistribution:
    _NUM_SLOTS = 1000
    _ALLOWED_DICT_KEYS = frozenset(
        {"histogram", "request_profiles", "initial_steps", "initial_histogram"}
    )

    def __init__(self, distribution, seed: int = 0):
        self.enabled = distribution is not None
        self.max_correct_drafts = 0
        # Compact step-range tables: tuple of (end_step_exclusive, slots).
        self._step_range_slots: tuple[tuple[int, tuple[int, ...]], ...] = ()
        # Per-request step-range profiles: tuple of (step_range_slots, tail_slots).
        self._step_profile_slots: tuple[
            tuple[tuple[tuple[int, tuple[int, ...]], ...], tuple[int, ...]], ...
        ] = ()
        self._rng = random.Random(seed)
        self.slots = []
        self._profile_slots = []
        self._remaining_profile_indices = []
        self._initial_steps = 0
        self._initial_slots = []
        if not self.enabled:
            return
        if isinstance(distribution, dict):
            self._init_from_dict(distribution)
        else:
            self.slots = self._build_slots(distribution)
            self.max_correct_drafts = len(distribution) - 1

    def _init_from_dict(self, distribution: dict) -> None:
        if "step_profiles" in distribution:
            if len(distribution) != 1:
                raise ValueError(
                    "spec_correct_drafts_histogram cannot combine 'step_profiles' "
                    "with other keys"
                )
            width = self._parse_step_profiles(distribution["step_profiles"])
            self.max_correct_drafts = width - 1
            return

        if "step_ranges" not in distribution:
            self._init_histograms(distribution)
            return
        # A range table supplies a shared prefix before ordinary steady sampling.
        if distribution.keys() & {
            "initial_steps",
            "initial_histogram",
            "initial_histograms",
        }:
            raise ValueError(
                "spec_correct_drafts_histogram cannot combine 'step_ranges' "
                "with initial step keys"
            )
        steady = distribution.copy()
        ranges = steady.pop("step_ranges")
        self._init_histograms(steady)
        self._step_range_slots = self._parse_step_ranges(
            ranges, self.max_correct_drafts + 1
        )

    def _parse_step_ranges(
        self, raw_ranges, width: int
    ) -> tuple[tuple[int, tuple[int, ...]], ...]:
        if not isinstance(raw_ranges, list) or not raw_ranges:
            raise ValueError(
                "spec_correct_drafts_histogram requires a nonempty step_ranges array"
            )
        parsed = []
        prev_end = 0
        for entry in raw_ranges:
            if not isinstance(entry, dict) or set(entry) != {"end_step", "histogram"}:
                raise ValueError(
                    "spec_correct_drafts_histogram step_ranges entries require "
                    "'end_step' and 'histogram'"
                )
            end_step = entry["end_step"]
            if type(end_step) is not int or end_step <= prev_end:
                raise ValueError(
                    "spec_correct_drafts_histogram step_ranges end_step must be "
                    "strictly increasing positive ints"
                )
            hist = entry["histogram"]
            slots = tuple(self._build_slots(hist))
            if len(hist) != width:
                raise ValueError(
                    "spec_correct_drafts_histogram step_ranges histograms must match steady width"
                )
            parsed.append((end_step, slots))
            prev_end = end_step
        return tuple(parsed)

    def _parse_step_profiles(self, raw_profiles) -> int:
        if not isinstance(raw_profiles, list) or not raw_profiles:
            raise ValueError(
                "spec_correct_drafts_histogram requires a nonempty step_profiles array"
            )
        width = None
        parsed_profiles = []
        for entry in raw_profiles:
            if not isinstance(entry, dict) or "histogram" not in entry:
                raise ValueError(
                    "spec_correct_drafts_histogram step_profiles entries require 'histogram'"
                )
            extra = set(entry) - {"histogram", "step_ranges"}
            if extra:
                raise ValueError(
                    f"spec_correct_drafts_histogram step_profiles entry has unsupported keys: {sorted(extra)}"
                )
            tail_hist = entry["histogram"]
            tail_slots = tuple(self._build_slots(tail_hist))
            entry_width = len(tail_hist)
            if width is None:
                width = entry_width
            elif entry_width != width:
                raise ValueError(
                    "spec_correct_drafts_histogram step_profiles must have equal width"
                )
            raw_ranges = entry.get("step_ranges")
            ranges = (
                self._parse_step_ranges(raw_ranges, width)
                if raw_ranges is not None
                else ()
            )
            parsed_profiles.append((ranges, tail_slots))
        self._step_profile_slots = tuple(parsed_profiles)
        return width

    def _next_profile_index(self, req, num_profiles: int) -> int:
        index = req.__dict__.get("_sim_draft_profile_index")
        if index is None:
            # Sample without replacement within each cycle so small workloads
            # include the calibrated share of low-acceptance requests.
            if not self._remaining_profile_indices:
                self._remaining_profile_indices = list(range(num_profiles))
                self._rng.shuffle(self._remaining_profile_indices)
            index = self._remaining_profile_indices.pop()
            req._sim_draft_profile_index = index
        return index

    @staticmethod
    def _select_step_range_slots(
        ranges: tuple[tuple[int, tuple[int, ...]], ...],
        step: int,
        fallback_slots,
    ):
        for end_step, slots in ranges:
            if step < end_step:
                return slots
        return fallback_slots

    def _init_histograms(self, distribution: dict) -> None:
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
            self._profile_slots = [self._build_slots(profile) for profile in profiles]
            if len({len(profile) for profile in profiles}) != 1:
                raise ValueError(
                    "spec_correct_drafts_histogram request profiles must have equal width"
                )
            width = len(profiles[0])
        else:
            histogram = distribution["histogram"]
            self.slots = self._build_slots(histogram)
            width = len(histogram)

        has_init_steps = "initial_steps" in distribution
        has_init_hist = "initial_histogram" in distribution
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
            self._initial_slots = self._build_slots(initial_hist)
            if len(initial_hist) != width:
                raise ValueError(
                    "spec_correct_drafts_histogram initial_histogram must match steady width"
                )
            self._initial_steps = initial_steps
        self.max_correct_drafts = width - 1

    def _build_slots(self, distribution):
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
        return [
            num_correct_drafts
            for num_correct_drafts, count in enumerate(counts)
            for _ in range(count)
        ]

    def sample(self, max_correct_drafts: int, req=None) -> int:
        if not self.enabled or max_correct_drafts == 0:
            return 0
        if self._initial_steps:
            if req is None:
                raise ValueError("sampling an initial histogram requires a request")
            step = req.__dict__.get("_sim_draft_step", 0)
            req._sim_draft_step = step + 1
            if step < self._initial_steps:
                return min(self._rng.choice(self._initial_slots), max_correct_drafts)
        slots = self.slots
        if self._step_profile_slots:
            if req is None:
                raise ValueError("sampling a step profile requires a request")
            step = req.__dict__.get("_sim_draft_step", 0)
            req._sim_draft_step = step + 1
            index = self._next_profile_index(req, len(self._step_profile_slots))
            ranges, tail_slots = self._step_profile_slots[index]
            slots = self._select_step_range_slots(ranges, step, tail_slots)
            return min(self._rng.choice(slots), max_correct_drafts)

        if self._step_range_slots:
            if req is None:
                raise ValueError("sampling step ranges requires a request")
            step = req.__dict__.get("_sim_draft_step", 0)
            req._sim_draft_step = step + 1
            for end_step, range_slots in self._step_range_slots:
                if step < end_step:
                    return min(self._rng.choice(range_slots), max_correct_drafts)

        if self._profile_slots:
            if req is None:
                raise ValueError("sampling a request profile requires a request")
            index = self._next_profile_index(req, len(self._profile_slots))
            slots = self._profile_slots[index]
        return min(self._rng.choice(slots), max_correct_drafts)
