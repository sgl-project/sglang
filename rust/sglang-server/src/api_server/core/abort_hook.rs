//! The seam a model package uses to learn which requests a client aborted by
//! name, whichever entry the abort came through.

/// Installed at launch with [`crate::Server::start_with_extensions`].
/// Named HTTP, peer, and legacy gRPC aborts notify the hook before ending a
/// request. A gRPC retirement wait notifies once per operation admitted to the
/// receipt registry, including a recorded capture failure. Replays, early
/// rejections, and a full registry skip notification. An `abort_all` names no
/// request.
pub trait AbortHook: Send + Sync + std::fmt::Debug {
    /// An abort names `rid`, whether or not it selects a live request here.
    fn named_abort(&self, rid: &str);
}
