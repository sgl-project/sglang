"""Sample the number of correct drafts per verify step, excluding the bonus token."""

import random
from decimal import Decimal


class CorrectDraftsDistribution:
    _NUM_SLOTS = 1000

    def __init__(self, distribution, seed: int = 0):
        self.enabled = distribution is not None
        self.max_correct_drafts = 0
        self._rng = random.Random(seed)
        self.slots = []
        self._profile_slots = []
        self._remaining_profile_indices = []
        if not self.enabled:
            return
        if isinstance(distribution, dict):
            profiles = distribution.get("request_profiles")
            if (
                set(distribution) != {"request_profiles"}
                or not isinstance(profiles, list)
                or not profiles
            ):
                raise ValueError(
                    "spec_correct_drafts_histogram requires a nonempty request_profiles array"
                )
            self._profile_slots = [self._build_slots(profile) for profile in profiles]
            if len({len(profile) for profile in profiles}) != 1:
                raise ValueError(
                    "spec_correct_drafts_histogram request profiles must have equal width"
                )
            self.max_correct_drafts = len(profiles[0]) - 1
        else:
            self.slots = self._build_slots(distribution)
            self.max_correct_drafts = len(distribution) - 1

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
        slots = self.slots
        if self._profile_slots:
            if req is None:
                raise ValueError("sampling a request profile requires a request")
            index = getattr(req, "_sim_draft_profile_index", None)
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
