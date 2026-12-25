//! The sibling-replica set a snapshot may be pulled from.

use parking_lot::Mutex;
use rand::seq::SliceRandom;
use std::collections::BTreeSet;
use std::net::{IpAddr, SocketAddr};
use tracing::{debug, info};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ReplicaPosition {
    pub ordinal: usize,
    pub count: usize,
}

impl ReplicaPosition {
    fn from_peers(peers: &[String], mut me: SocketAddr, is_static: bool) -> Option<Self> {
        // A wildcard HTTP listener owns its loopback port on a colocated deployment.
        if is_static && me.ip().is_unspecified() && me.is_ipv4() {
            me.set_ip(std::net::Ipv4Addr::LOCALHOST.into());
        }
        // A lone static address could front every replica. EndpointSlices list actual pods.
        if me.port() == 0
            || me.ip().is_unspecified()
            || (is_static && peers.len() < 2 && !me.ip().is_loopback())
        {
            return None;
        }
        let mut members = BTreeSet::new();
        for url in peers {
            let endpoint = url.strip_prefix("http://")?.trim_end_matches('/');
            let addr: SocketAddr = endpoint.parse().ok()?;
            if addr.port() == 0
                || addr.ip().is_unspecified()
                || addr.ip().is_loopback() != me.ip().is_loopback()
                || !members.insert((addr.ip().to_string(), addr.port()))
            {
                return None;
            }
        }
        let key = (me.ip().to_string(), me.port());
        if !members.insert(key.clone()) && !is_static {
            return None;
        }
        let count = members.len();
        let ordinal = members.range(..key).count();
        (count > 1).then_some(Self { ordinal, count })
    }
}

/// Sibling replicas a snapshot may be pulled from. An empty set is conclusive
/// only after a sync and only if siblings were never seen: before the first
/// delivery it means "not told yet", and after siblings were seen it is a
/// transient dip (slice repack, rolling update). All state is behind one lock
/// so a reader never pairs fields from different writes.
#[derive(Debug, Default)]
pub struct PeerRegistry {
    state: Mutex<PeerState>,
}

#[derive(Debug, Default)]
struct PeerState {
    peers: Vec<String>,
    position: Option<ReplicaPosition>,
    /// Whether a peer set has been delivered at least once, even an empty one.
    synced: bool,
    /// Whether a non-empty peer set has ever been delivered.
    ever_had_peers: bool,
    /// Whether the set came from a static seed that nothing will update.
    is_static: bool,
}

impl PeerRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Replace the peer set wholesale, as a relist or a slice event produces.
    pub fn replace(&self, peers: Vec<String>) {
        self.publish(peers, None);
    }

    pub(crate) fn position(&self) -> Option<ReplicaPosition> {
        self.state.lock().position
    }

    pub(crate) fn publish(&self, peers: Vec<String>, me: Option<SocketAddr>) {
        let changed = {
            let mut state = self.state.lock();
            state.position =
                me.and_then(|addr| ReplicaPosition::from_peers(&peers, addr, state.is_static));
            state.synced = true;
            state.ever_had_peers |= !peers.is_empty();
            let changed = (state.peers != peers).then(|| peers.clone());
            state.peers = peers;
            changed
        };
        if let Some(peers) = changed {
            // Count at info; the full URL list only at debug — on a large
            // fleet every rolling update re-lists every sibling, and one log
            // line per change carrying every URL gets loud.
            info!(count = peers.len(), "kv-bootstrap: peer set updated");
            debug!(peers = ?peers, "kv-bootstrap: peer set contents");
        }
    }

    /// Seed the set from a static list that nothing will update. Marks the
    /// registry synced like any delivery, so an empty-set verdict never waits
    /// on a watch that does not exist.
    pub fn seed_static(&self, peers: Vec<String>) {
        self.seed_static_at(peers, "", 0);
    }

    pub fn seed_static_at(&self, peers: Vec<String>, host: &str, port: u16) {
        let me = host
            .parse::<IpAddr>()
            .ok()
            .map(|ip| SocketAddr::new(ip, port));
        self.state.lock().is_static = true;
        self.publish(peers, me);
    }

    /// Whether the set came from [`Self::seed_static`].
    pub fn is_static(&self) -> bool {
        self.state.lock().is_static
    }

    pub fn len(&self) -> usize {
        self.state.lock().peers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.state.lock().peers.is_empty()
    }

    /// Whether peer discovery has reported at least once. An empty peer set is
    /// only conclusive once this is true.
    pub fn synced(&self) -> bool {
        self.state.lock().synced
    }

    /// Peer count and `synced`, read together.
    pub fn len_and_synced(&self) -> (usize, bool) {
        let state = self.state.lock();
        (state.peers.len(), state.synced)
    }

    /// True when discovery has confirmed this replica has no siblings, so
    /// there is no point waiting for one.
    pub fn known_to_have_no_peers(&self) -> bool {
        let state = self.state.lock();
        state.synced && state.peers.is_empty() && !state.ever_had_peers
    }

    /// Candidate peers in shuffled order, so simultaneous boots spread their
    /// snapshot fetches instead of stampeding whichever peer sorts first.
    pub fn candidates(&self) -> Vec<String> {
        let mut peers = self.state.lock().peers.clone();
        peers.shuffle(&mut rand::thread_rng());
        peers
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_peers_require_distinct_endpoints() {
        let r = PeerRegistry::new();
        let urls = |ports: &[u16]| {
            ports
                .iter()
                .map(|p| format!("http://127.0.0.1:{p}"))
                .collect()
        };
        for host in ["127.0.0.1", "0.0.0.0"] {
            r.seed_static_at(urls(&[9002, 9000]), host, 9001);
            assert_eq!(r.position().map(|p| (p.ordinal, p.count)), Some((1, 3)));
        }
        r.seed_static_at(urls(&[9001]), "127.0.0.1", 9001);
        assert_eq!(r.position(), None);
        r.seed_static_at(urls(&[9002, 9002]), "127.0.0.1", 9001);
        assert_eq!(r.position(), None);
        for url in ["http://shared:9000", "http://10.0.0.1:9000"] {
            r.seed_static_at(vec![url.into()], "10.0.0.2", 9000);
            assert_eq!(r.position(), None);
        }
    }

    /// An empty peer set is only conclusive if siblings were never seen.
    #[test]
    fn transient_empty_peer_set_is_not_conclusive() {
        let r = PeerRegistry::new();
        assert!(!r.known_to_have_no_peers(), "unsynced is never conclusive");

        r.replace(vec![]);
        assert!(
            r.known_to_have_no_peers(),
            "synced + never any peers ⇒ genuinely alone",
        );

        r.replace(vec!["http://sibling:8090".into()]);
        r.replace(vec![]);
        assert!(
            !r.known_to_have_no_peers(),
            "once siblings have been seen, an empty set must be read as transient",
        );
    }

    #[test]
    fn peer_registry_shuffles_without_losing_entries() {
        let r = PeerRegistry::new();
        assert!(r.is_empty());
        let peers: Vec<String> = (0..16).map(|i| format!("http://r{i}")).collect();
        r.replace(peers.clone());
        assert_eq!(r.len(), 16);

        let mut got = r.candidates();
        assert_eq!(got.len(), 16);
        got.sort();
        let mut want = peers;
        want.sort();
        assert_eq!(got, want);
    }

    #[test]
    fn a_synced_empty_set_with_no_history_means_no_siblings() {
        let reg = PeerRegistry::new();
        reg.replace(vec![]);
        assert!(reg.synced());
        assert!(reg.known_to_have_no_peers());
    }
}
