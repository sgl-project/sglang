"""Invariants of the streaming session, registered once per process: a module
that is executed again must not register them twice."""

from sglang.srt.utils.invariants import Bucket, Invariant, IsTrue

# Only a finished turn becomes the turn the session continues from; a turn that
# is retracted or requeued is still in flight.
FINISH_OF_RUNNING_TURN = Invariant(
    "session.finish_of_running_turn", Bucket.FATAL_UNCONTAINABLE, IsTrue()
)
# A session's KV record runs one turn at a time: no request borrows it while
# another turn that took it has not finished.
ONE_TURN_PER_RECORD = Invariant(
    "session.one_turn_per_record", Bucket.FATAL_UNCONTAINABLE, IsTrue()
)
