use super::*;
use crate::components::FULL;
use crate::node::{NodeArena, NodeIdx_, ValueSlotIdx};

fn order(list: &UnifiedLRUList) -> Vec<NodeIdx_> {
    list.iter().collect()
}

#[test]
fn fresh_list_reads_are_empty() {
    let list = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    assert_eq!(list.get_lru_where(|_| true), None);
    assert_eq!(list.iter().count(), 0);
    assert_eq!(list.len(), 0);
    list.validate();
}

#[test]
fn insert_mru_orders_most_recent_first() {
    let mut list = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    list.insert_mru(NodeIdx_(10));
    list.insert_mru(NodeIdx_(20));
    list.insert_mru(NodeIdx_(30));
    assert_eq!(order(&list), vec![NodeIdx_(30), NodeIdx_(20), NodeIdx_(10)]);
    assert_eq!(list.len(), 3);
    assert!(list.in_list(Some(NodeIdx_(10))));
    list.validate();
}

#[test]
#[should_panic(expected = "already in the LRU list")]
fn insert_mru_panics_when_already_a_member() {
    let mut list = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    list.insert_mru(NodeIdx_(1));
    list.insert_mru(NodeIdx_(1));
}

#[test]
fn remove_node_updates_membership_immediately() {
    let mut list = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    list.insert_mru(NodeIdx_(10));
    list.insert_mru(NodeIdx_(20));
    list.insert_mru(NodeIdx_(30));
    list.remove_node(NodeIdx_(20));
    assert_eq!(order(&list), vec![NodeIdx_(30), NodeIdx_(10)]);
    assert!(!list.in_list(Some(NodeIdx_(20))));
    assert_eq!(list.len(), 2);
    list.validate();
}

#[test]
#[should_panic(expected = "index out of bounds")]
fn remove_node_panics_when_absent() {
    let mut list = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    list.remove_node(NodeIdx_(1));
}

#[test]
#[should_panic(expected = "not in the LRU list")]
fn remove_node_panics_on_a_node_removed_earlier() {
    let mut list = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    list.insert_mru(NodeIdx_(10));
    list.insert_mru(NodeIdx_(20));
    list.remove_node(NodeIdx_(10));
    // The cell is still allocated but reset; membership must gate the removal.
    list.remove_node(NodeIdx_(10));
}

#[test]
#[should_panic(expected = "not in the LRU list")]
fn remove_node_panics_on_an_unlisted_cell() {
    let mut list = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    list.insert_mru(NodeIdx_(10));
    list.remove_node(NodeIdx_(10));
    list.remove_node_(UnifiedLRUList::cell_of_(NodeIdx_(10)));
}

#[test]
#[should_panic(expected = "already in the LRU list")]
fn add_node_panics_on_a_linked_cell() {
    let mut list = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    list.insert_mru(NodeIdx_(10));
    list.add_node_(UnifiedLRUList::cell_of_(NodeIdx_(10)));
}

#[test]
fn removed_nodes_can_be_reinserted() {
    let mut list = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    list.insert_mru(NodeIdx_(10));
    list.insert_mru(NodeIdx_(20));
    list.remove_node(NodeIdx_(10));
    list.insert_mru(NodeIdx_(10));
    assert_eq!(order(&list), vec![NodeIdx_(10), NodeIdx_(20)]);
    list.validate();
}

#[test]
fn reset_node_mru_moves_a_member_to_the_front() {
    let mut list = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    list.insert_mru(NodeIdx_(10));
    list.insert_mru(NodeIdx_(20));
    list.insert_mru(NodeIdx_(30));
    list.reset_node_mru(NodeIdx_(10));
    assert_eq!(order(&list), vec![NodeIdx_(10), NodeIdx_(30), NodeIdx_(20)]);
    list.validate();
}

#[test]
#[should_panic(expected = "index out of bounds")]
fn reset_node_mru_panics_on_a_non_member() {
    let mut list = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    list.reset_node_mru(NodeIdx_(7));
}

// Arena chain root -> a -> b -> c plus a sibling, two atoms per key.
fn arena_chain() -> (
    NodeArena<Vec<i64>>,
    NodeIdx_,
    NodeIdx_,
    NodeIdx_,
    NodeIdx_,
    NodeIdx_,
) {
    let mut arena = NodeArena::new(vec![crate::components::FULL], /* page_size = */ 1);
    let root = arena.root();
    let a = arena
        .alloc_child(
            root,
            /* key = */ vec![1, 11],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let b = arena
        .alloc_child(
            a,
            /* key = */ vec![2, 22],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let c = arena
        .alloc_child(
            b,
            /* key = */ vec![3, 33],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let other = arena
        .alloc_child(
            root,
            /* key = */ vec![9, 99],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    (arena, root, a, b, c, other)
}

#[test]
fn reset_parents_mru_reranks_included_nodes_deepest_first() {
    let (arena, _root, a, b, c, other) = arena_chain();
    let mut list = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    list.insert_mru(a);
    list.insert_mru(c);
    list.insert_mru(other);
    // b is excluded and skipped; c then a become the MRU run.
    list.reset_node_and_parents_mru(c, &arena, |node| node.idx != b);
    assert_eq!(order(&list), vec![c, a, other]);
    list.validate();
}

#[test]
fn reset_parents_mru_reranks_ancestors_when_the_deepest_is_excluded() {
    let (arena, _root, a, _b, c, other) = arena_chain();
    let mut list = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    list.insert_mru(a);
    list.insert_mru(other);
    // c and b are excluded; a alone becomes the new MRU head.
    list.reset_node_and_parents_mru(c, &arena, |node| node.idx == a);
    assert_eq!(order(&list), vec![a, other]);
    list.validate();
}

#[test]
fn reset_walks_are_noops_when_node_is_the_root() {
    let (arena, root, a, _b, _c, _other) = arena_chain();
    let mut list = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    list.insert_mru(a);
    list.reset_node_and_parents_mru(root, &arena, |_| true);
    list.reset_node_and_window_ancestors_mru(root, 4, &arena, |_| true);
    assert_eq!(order(&list), vec![a]);
    list.validate();
}

#[test]
#[should_panic(expected = "not in the LRU list")]
fn reset_parents_mru_panics_on_an_unlisted_included_node() {
    let (arena, _root, _a, _b, c, _other) = arena_chain();
    let mut list = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    list.insert_mru(c);
    list.remove_node(c);
    list.reset_node_and_parents_mru(c, &arena, |_| true);
}

#[test]
fn reset_window_ancestors_mru_stops_at_the_window() {
    let (arena, _root, a, b, c, other) = arena_chain();
    let mut list = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    list.insert_mru(b);
    list.insert_mru(c);
    list.insert_mru(a);
    list.insert_mru(other);
    // A window of 4 atoms covers c and b; a stays put beyond it.
    list.reset_node_and_window_ancestors_mru(c, 4, &arena, |_| true);
    assert_eq!(order(&list), vec![c, b, other, a]);
    list.validate();
}

#[test]
fn reset_window_ancestors_mru_includes_the_straddling_ancestor() {
    let (arena, _root, a, b, c, other) = arena_chain();
    let mut list = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    list.insert_mru(a);
    list.insert_mru(b);
    list.insert_mru(c);
    list.insert_mru(other);
    // A window of 5 atoms ends mid-a: the straddling ancestor is still included.
    list.reset_node_and_window_ancestors_mru(c, 5, &arena, |_| true);
    assert_eq!(order(&list), vec![c, b, a, other]);
    list.validate();
}

#[test]
fn reset_walks_stop_at_the_salted_chains_root() {
    let mut arena: NodeArena<Vec<i64>> =
        NodeArena::new(vec![crate::components::FULL], /* page_size = */ 1);
    let named = arena.root();
    let a = arena
        .alloc_child(
            named,
            /* key = */ vec![1, 11],
            /* priority = */ 0,
            Some("lora-1"),
        )
        .unwrap();
    let b = arena
        .alloc_child(
            a,
            /* key = */ vec![2, 22],
            /* priority = */ 0,
            /* extra_key = */ None,
        )
        .unwrap();
    let mut list = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    list.insert_mru(a);
    list.insert_mru(b);
    // Both walks terminate at the root without visiting it.
    list.reset_node_and_parents_mru(b, &arena, |_| true);
    assert_eq!(order(&list), vec![b, a]);
    list.reset_node_and_window_ancestors_mru(b, 100, &arena, |_| true);
    assert_eq!(order(&list), vec![b, a]);
    list.validate();
}

#[test]
fn get_lru_no_lock_returns_the_lru_most_unlocked_member() {
    let (mut arena, _root, a, b, c, _other) = arena_chain();
    let mut list = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    list.insert_mru(a);
    list.insert_mru(b);
    list.insert_mru(c);
    assert_eq!(list.get_lru_no_lock(&arena), Some(a));
    // A lock on the list's own slot hides the LRU end from the walker.
    arena
        .node_mut(a)
        .set_lock_ref_(ValueSlotIdx::device(FULL), 1);
    assert_eq!(list.get_lru_no_lock(&arena), Some(b));
    arena
        .node_mut(b)
        .set_lock_ref_(ValueSlotIdx::device(FULL), 1);
    arena
        .node_mut(c)
        .set_lock_ref_(ValueSlotIdx::device(FULL), 1);
    assert_eq!(list.get_lru_no_lock(&arena), None);
}

#[test]
fn spared_members_keep_their_order_behind_the_marker() {
    let (arena, _root, a, b, c, other) = arena_chain();
    let mut list = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    for node in [a, b, c, other] {
        list.insert_mru(node);
    }
    assert_eq!(list.first_unspared(), Some(a));
    // A walk carries members behind the marker from the LRU end toward the head.
    list.spare(a);
    list.spare(b);
    assert!(list.is_spared(a) && list.is_spared(b) && !list.is_spared(c));
    assert_eq!(order(&list), vec![other, c, b, a]);
    assert_eq!(list.first_unspared(), Some(c));
    assert_eq!(list.get_lru_no_lock(&arena), Some(a));
    assert_eq!(list.get_prev_no_lock(b, &arena), Some(c));
    // A refresh takes a member back out of the spare partition.
    list.reset_node_mru(a);
    assert!(!list.is_spared(a));
    assert_eq!(list.get_lru_no_lock(&arena), Some(b));
    list.remove_node(b);
    assert_eq!(list.first_unspared(), Some(c));
    list.validate();
}

#[test]
fn unspare_returns_only_spared_members_to_the_unspared_lru_end() {
    let (_arena, _root, a, b, c, other) = arena_chain();
    let mut list = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    for node in [a, b, c] {
        list.insert_mru(node);
    }
    list.spare(a);
    // A split's new node lands beside its child, inside the partition.
    list.insert_after(a, other);
    assert!(list.is_spared(other));
    list.unspare(c);
    assert_eq!(order(&list), vec![c, b, a, other]);
    list.unspare(other);
    assert_eq!(order(&list), vec![c, b, other, a]);
    assert_eq!(list.first_unspared(), Some(other));
    list.unspare(a);
    assert!(!list.is_spared(a));
    assert_eq!(order(&list), vec![c, b, other, a]);
    list.validate();
}

#[test]
fn get_prev_no_lock_skips_locked_members_toward_the_mru_end() {
    let (mut arena, _root, a, b, c, other) = arena_chain();
    let mut list = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    list.insert_mru(a);
    list.insert_mru(b);
    list.insert_mru(c);
    list.insert_mru(other);
    assert_eq!(list.get_prev_no_lock(a, &arena), Some(b));
    // The locked b is skipped; from the MRU end there is no predecessor left.
    arena
        .node_mut(b)
        .set_lock_ref_(ValueSlotIdx::device(FULL), 1);
    assert_eq!(list.get_prev_no_lock(a, &arena), Some(c));
    assert_eq!(list.get_prev_no_lock(other, &arena), None);
    // A lock on a different slot does not gate this list's walker.
    arena.node_mut(c).set_lock_ref_(ValueSlotIdx::host(FULL), 1);
    assert_eq!(list.get_prev_no_lock(a, &arena), Some(c));
}

#[test]
fn reset_window_accumulation_counts_excluded_nodes() {
    let (arena, _root, a, b, c, other) = arena_chain();
    let mut list = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    list.insert_mru(c);
    list.insert_mru(a);
    list.insert_mru(other);
    // b is excluded but its atoms still consume the window, keeping a out of reach.
    list.reset_node_and_window_ancestors_mru(c, 4, &arena, |node| node.idx != b);
    assert_eq!(order(&list), vec![c, other, a]);
    list.validate();
}

#[test]
#[should_panic(expected = "not in the LRU list")]
fn reset_node_mru_panics_on_a_node_removed_earlier() {
    let mut list = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    list.insert_mru(NodeIdx_(10));
    list.remove_node(NodeIdx_(10));
    // The cell is still allocated but unlisted; the gated read must reject it.
    list.reset_node_mru(NodeIdx_(10));
}

#[test]
fn in_list_is_false_for_none_and_non_members() {
    let mut list = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    assert!(!list.in_list(None));
    assert!(!list.in_list(Some(NodeIdx_(5))));
    list.insert_mru(NodeIdx_(5));
    assert!(list.in_list(Some(NodeIdx_(5))));
}

#[test]
fn get_lru_where_walks_from_the_tail() {
    let mut list = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    list.insert_mru(NodeIdx_(10));
    list.insert_mru(NodeIdx_(20));
    list.insert_mru(NodeIdx_(30));
    assert_eq!(list.get_lru_where(|_| true), Some(NodeIdx_(10)));
    assert_eq!(
        list.get_lru_where(|id| id != NodeIdx_(10)),
        Some(NodeIdx_(20))
    );
    assert_eq!(list.get_lru_where(|_| false), None);
}

#[test]
fn get_prev_where_walks_toward_the_head_from_a_member() {
    let mut list = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    list.insert_mru(NodeIdx_(10));
    list.insert_mru(NodeIdx_(20));
    list.insert_mru(NodeIdx_(30));
    // Order is [30, 20, 10]; 10's predecessors are 20 then 30.
    assert_eq!(
        list.get_prev_where(NodeIdx_(10), |_| true),
        Some(NodeIdx_(20))
    );
    assert_eq!(
        list.get_prev_where(NodeIdx_(10), |id| id != NodeIdx_(20)),
        Some(NodeIdx_(30))
    );
    assert_eq!(list.get_prev_where(NodeIdx_(30), |_| true), None);
}

#[test]
#[should_panic(expected = "index out of bounds")]
fn get_prev_where_panics_on_a_non_member() {
    let list = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    list.get_prev_where(NodeIdx_(7), |_| true);
}

#[test]
#[should_panic(expected = "not in the LRU list")]
fn get_prev_where_panics_on_a_node_removed_earlier() {
    let mut list = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    list.insert_mru(NodeIdx_(10));
    list.insert_mru(NodeIdx_(20));
    list.remove_node(NodeIdx_(10));
    // The cell is still allocated but unlisted; the gated read must reject it.
    list.get_prev_where(NodeIdx_(10), |_| true);
}

#[test]
fn get_prev_before_remove_keeps_the_walk_consistent() {
    let mut list = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    list.insert_mru(NodeIdx_(10));
    list.insert_mru(NodeIdx_(20));
    list.insert_mru(NodeIdx_(30));
    // The eviction-cursor contract: compute the predecessor, then remove.
    let next = list.get_prev_where(NodeIdx_(10), |_| true);
    list.remove_node(NodeIdx_(10));
    assert_eq!(next, Some(NodeIdx_(20)));
    assert!(list.in_list(next));
    assert_eq!(
        list.get_prev_where(NodeIdx_(20), |_| true),
        Some(NodeIdx_(30))
    );
    list.validate();
}

#[test]
fn insert_mru_grows_the_cell_table_one_by_one() {
    let mut list = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    list.insert_mru(NodeIdx_(0));
    list.insert_mru(NodeIdx_(1));
    list.insert_mru(NodeIdx_(2));
    assert_eq!(order(&list), vec![NodeIdx_(2), NodeIdx_(1), NodeIdx_(0)]);
    list.validate();
}

#[test]
#[should_panic(expected = "broken prev link")]
fn validate_panics_on_a_corrupted_prev_link() {
    let mut list = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    list.insert_mru(NodeIdx_(10));
    list.insert_mru(NodeIdx_(20));
    let cell = UnifiedLRUList::cell_of_(NodeIdx_(10));
    list.cells[cell.0].prev = cell;
    list.validate();
}

#[test]
#[should_panic(expected = "membership mismatch")]
fn validate_panics_on_a_linked_cell_without_the_flag() {
    let mut list = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    list.insert_mru(NodeIdx_(10));
    list.cells[UnifiedLRUList::cell_of_(NodeIdx_(10)).0].in_list = false;
    list.validate();
}

#[test]
#[should_panic(expected = "membership mismatch")]
fn validate_panics_on_a_flagged_unlinked_cell() {
    let mut list = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    list.insert_mru(NodeIdx_(10));
    list.insert_mru(NodeIdx_(20));
    list.remove_node(NodeIdx_(20));
    // The cell is reset but a stray flag claims membership.
    list.cells[UnifiedLRUList::cell_of_(NodeIdx_(20)).0].in_list = true;
    list.validate();
}

#[test]
fn reset_window_ancestors_mru_is_a_noop_on_a_zero_window() {
    let (arena, _root, a, _b, c, _other) = arena_chain();
    let mut list = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    list.insert_mru(a);
    list.insert_mru(c);
    list.reset_node_and_window_ancestors_mru(c, 0, &arena, |_| true);
    assert_eq!(order(&list), vec![c, a]);
    list.validate();
}

#[test]
#[should_panic(expected = "out of bounds")]
fn validate_panics_on_an_out_of_range_link() {
    let mut list = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    list.insert_mru(NodeIdx_(10));
    list.cells[UnifiedLRUList::cell_of_(NodeIdx_(10)).0].next = CellId(99);
    list.validate();
}

#[test]
#[should_panic(expected = "length mismatch")]
fn validate_panics_on_a_desynced_member_counter() {
    let mut list = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    list.insert_mru(NodeIdx_(10));
    list.len = 2;
    list.validate();
}

#[test]
fn len_drops_to_zero_after_all_members_removed() {
    let mut list = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    list.insert_mru(NodeIdx_(1));
    list.remove_node(NodeIdx_(1));
    assert_eq!(list.len(), 0);
    assert_eq!(list.iter().count(), 0);
    list.validate();
}

#[test]
fn check_linked_list_accepts_a_clean_list() {
    let mut lru = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    lru.insert_mru(NodeIdx_(0));
    lru.insert_mru(NodeIdx_(1));
    lru.insert_mru(NodeIdx_(2));
    let mut errors = Vec::new();
    lru.check_linked_list_("[t]", &mut errors);
    assert!(errors.is_empty());
}

#[test]
fn check_linked_list_reports_a_broken_prev() {
    let mut lru = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    lru.insert_mru(NodeIdx_(0));
    lru.insert_mru(NodeIdx_(1));
    lru.cells[UnifiedLRUList::cell_of_(NodeIdx_(0)).0].prev = UnifiedLRUList::cell_of_(NodeIdx_(0));
    let mut errors = Vec::new();
    lru.check_linked_list_("[t]", &mut errors);
    assert_eq!(errors.len(), 1);
    assert!(errors[0].contains("broken prev at node 0"));
}

#[test]
fn check_linked_list_reports_an_unflagged_member() {
    let mut lru = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    lru.insert_mru(NodeIdx_(0));
    lru.insert_mru(NodeIdx_(1));
    lru.cells[UnifiedLRUList::cell_of_(NodeIdx_(0)).0].in_list = false;
    let mut errors = Vec::new();
    lru.check_linked_list_("[t]", &mut errors);
    assert_eq!(errors.len(), 1);
    assert!(errors[0].contains("node 0 in list not flagged"));
}

#[test]
fn check_linked_list_reports_a_cycle() {
    let mut lru = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    lru.insert_mru(NodeIdx_(0));
    lru.insert_mru(NodeIdx_(1));
    // 0's next loops back to 1 instead of reaching the tail.
    lru.cells[UnifiedLRUList::cell_of_(NodeIdx_(0)).0].next = UnifiedLRUList::cell_of_(NodeIdx_(1));
    let mut errors = Vec::new();
    lru.check_linked_list_("[t]", &mut errors);
    assert!(errors.iter().any(|e| e.contains("cycle at node 1")));
}

#[test]
fn check_linked_list_reports_a_count_mismatch() {
    let mut lru = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    lru.insert_mru(NodeIdx_(0));
    lru.len = 2;
    let mut errors = Vec::new();
    lru.check_linked_list_("[t]", &mut errors);
    assert_eq!(errors.len(), 1);
    assert!(errors[0].contains("list=1 != len=2"));
}

#[test]
fn check_linked_list_reports_an_out_of_bounds_link() {
    let mut lru = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    lru.insert_mru(NodeIdx_(0));
    lru.cells[UnifiedLRUList::cell_of_(NodeIdx_(0)).0].next = CellId(999);
    let mut errors = Vec::new();
    lru.check_linked_list_("[t]", &mut errors);
    assert!(errors.iter().any(|e| e.contains("cell 999 out of bounds")));
}

#[test]
fn check_linked_list_reports_a_broken_tail_backlink() {
    let mut lru = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    lru.insert_mru(NodeIdx_(0));
    lru.cells[TAIL.0].prev = HEAD;
    let mut errors = Vec::new();
    lru.check_linked_list_("[t]", &mut errors);
    assert_eq!(errors.len(), 1);
    assert!(errors[0].contains("broken tail backlink"));
}

#[test]
fn check_linked_list_reports_a_flagged_unreachable_cell() {
    let mut lru = UnifiedLRUList::new(ValueSlotIdx::device(FULL));
    lru.insert_mru(NodeIdx_(0));
    lru.insert_mru(NodeIdx_(1));
    lru.remove_node(NodeIdx_(0));
    // Re-flag the unlinked cell without relinking it.
    lru.cells[UnifiedLRUList::cell_of_(NodeIdx_(0)).0].in_list = true;
    let mut errors = Vec::new();
    lru.check_linked_list_("[t]", &mut errors);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("node 0 flagged but unreachable"))
    );
}

// Eviction priority keys.

// A node with distinct field values: last_access 5, creation 7, hits 3, priority 9.
fn arena_with_node() -> (NodeArena<Vec<i64>>, NodeIdx_) {
    let mut arena: NodeArena<Vec<i64>> = NodeArena::new(vec![FULL], /* page_size = */ 1);
    let root = arena.root();
    let a = arena
        .alloc_child(
            root,
            /* key = */ vec![1],
            /* priority = */ 9,
            /* extra_key = */ None,
        )
        .unwrap();
    let node = arena.node_mut(a);
    node.last_access_counter = 5;
    node.creation_counter = 7;
    node.hit_count = 3;
    node.tlru_cached_prefix_len = 1;
    node.tlru_history_len = 1;
    (arena, NodeIdx_(a.0))
}

#[test]
fn each_strategy_maps_its_node_fields_into_the_key() {
    let (arena, a) = arena_with_node();
    let node = arena.node(NodeIdx_(a.0));
    assert_eq!(LruStrategy.get_priority(node), PriorityKey(5, 0));
    assert_eq!(LfuStrategy.get_priority(node), PriorityKey(3, 5));
    assert_eq!(FifoStrategy.get_priority(node), PriorityKey(7, 0));
    assert_eq!(MruStrategy.get_priority(node), PriorityKey(-5, 0));
    assert_eq!(FiloStrategy.get_priority(node), PriorityKey(-7, 0));
    assert_eq!(PriorityStrategy.get_priority(node), PriorityKey(9, 5));
}

#[test]
fn slru_segments_on_the_protected_threshold() {
    let (mut arena, a) = arena_with_node();
    let slru = SlruStrategy {
        protected_threshold: 2,
    };
    // 3 hits >= threshold 2: protected segment.
    assert_eq!(
        slru.get_priority(arena.node(NodeIdx_(a.0))),
        PriorityKey(1, 5)
    );
    // Exactly at the threshold counts as protected.
    arena.node_mut(NodeIdx_(a.0)).hit_count = 2;
    assert_eq!(
        slru.get_priority(arena.node(NodeIdx_(a.0))),
        PriorityKey(1, 5)
    );
    arena.node_mut(NodeIdx_(a.0)).hit_count = 1;
    assert_eq!(
        slru.get_priority(arena.node(NodeIdx_(a.0))),
        PriorityKey(0, 5)
    );
}

#[test]
fn tlru_evicts_a_whole_node_only_when_its_uncached_history_fits_the_budget() {
    let (mut arena, a) = arena_with_node();
    let node = arena.node_mut(a);
    // This one-token node ends at depth 6; its branch once reached depth 8.
    // Removing it leaves three history tokens uncached, not just its own one.
    node.tlru_cached_prefix_len = 6;
    node.tlru_history_len = 8;
    for (tail_budget, expected_class) in [(0, 0), (2, 0), (3, -1), (4, -1)] {
        assert_eq!(
            TlruStrategy {
                tail_budget,
                float_config: None,
            }
            .get_priority(node),
            PriorityKey(expected_class, 5),
            "tail budget {tail_budget}"
        );
    }
}

#[test]
fn tlru_safe_nodes_precede_older_unsafe_nodes_but_keep_recency_within_each_phase() {
    let (mut arena, a) = arena_with_node();
    let strategy = TlruStrategy {
        tail_budget: 2,
        float_config: None,
    };
    let node = arena.node_mut(a);
    node.tlru_cached_prefix_len = 4;
    node.tlru_history_len = 8;
    node.last_access_counter = 1;
    let old_unsafe = strategy.get_priority(node);
    node.last_access_counter = 2;
    let new_unsafe = strategy.get_priority(node);
    node.tlru_history_len = 4;
    node.last_access_counter = 100;
    let old_safe = strategy.get_priority(node);
    node.last_access_counter = 101;
    let new_safe = strategy.get_priority(node);
    assert!(old_safe < new_safe);
    assert!(new_safe < old_unsafe);
    assert!(old_unsafe < new_unsafe);
}

#[test]
fn tlru_handles_full_usize_depths_and_budgets_without_overflow() {
    let (mut arena, a) = arena_with_node();
    let node = arena.node_mut(a);
    node.tlru_history_len = usize::MAX;
    // Valid cumulative metadata can span the entire unsigned domain even
    // though this leaf itself has only one atom. Check exact boundaries.
    for (prefix, budget, expected_class) in [
        (usize::MAX, 0, 0),
        (usize::MAX, 1, -1),
        (usize::MAX - 5, 5, 0),
        (usize::MAX - 5, 6, -1),
        (1, usize::MAX - 1, 0),
        (1, usize::MAX, -1),
    ] {
        node.tlru_cached_prefix_len = prefix;
        assert_eq!(
            TlruStrategy {
                tail_budget: budget,
                float_config: None,
            }
            .get_priority(node),
            PriorityKey(expected_class, 5),
            "prefix {prefix}, budget {budget}"
        );
    }
}

fn tlru_float_strategy(threshold: f64, next_prompt_estimate: TlruPromptEstimate) -> TlruStrategy {
    TlruStrategy {
        // A nonzero integer budget makes accidental use of the integer path
        // visible in the float cases that must remain unsafe.
        tail_budget: usize::MAX,
        float_config: Some(TlruFloatConfig {
            threshold,
            next_prompt_estimate,
        }),
    }
}

#[test]
fn tlru_float_counts_preserve_fractional_eviction_boundaries() {
    let (mut arena, a) = arena_with_node();
    let node = arena.node_mut(a);
    node.tlru_history_len = 8;
    let strategy = tlru_float_strategy(2.0, TlruPromptEstimate::Float(0.25));
    // Python's budget is 8 + 0.25 - 2 == 6.25: six cached tokens are
    // insufficient, while seven suffice. Truncating the budget changes this.
    node.tlru_cached_prefix_len = 7;
    assert_eq!(strategy.get_priority(node), PriorityKey(0, 5));
    node.tlru_cached_prefix_len = 8;
    assert_eq!(strategy.get_priority(node), PriorityKey(-1, 5));
}

#[test]
fn tlru_float_counts_add_history_before_subtracting_threshold() {
    let (mut arena, a) = arena_with_node();
    let node = arena.node_mut(a);
    let boundary = 2.0_f64.powi(53);
    let strategy = tlru_float_strategy(boundary, TlruPromptEstimate::Float(boundary));
    // Python rounds 1 + 2**53 down to 2**53, then subtracts the threshold.
    // Folding threshold - estimate first would classify this leaf as unsafe.
    assert_eq!(strategy.get_priority(node), PriorityKey(-1, 5));
    node.tlru_history_len = 2;
    node.tlru_cached_prefix_len = 2;
    assert_eq!(strategy.get_priority(node), PriorityKey(0, 5));
}

#[test]
fn tlru_mixed_counts_add_integer_history_exactly_before_float_conversion() {
    let (mut arena, a) = arena_with_node();
    let node = arena.node_mut(a);
    let boundary = 2.0_f64.powi(53);
    let strategy = tlru_float_strategy(boundary, TlruPromptEstimate::Integer((1_i128 << 53) + 1));
    // (1 + (2**53 + 1)) - float(2**53) == 2. Converting the estimate
    // before the integer sum would round twice and incorrectly produce zero.
    assert_eq!(strategy.get_priority(node), PriorityKey(0, 5));
    let strategy = tlru_float_strategy(
        -boundary,
        TlruPromptEstimate::Integer(-((1_i128 << 53) + 1)),
    );
    assert_eq!(strategy.get_priority(node), PriorityKey(-1, 5));

    // A midpoint much wider than usize still changes its rounded value when
    // integer history crosses the tie; casting the estimate first loses it.
    let strategy = tlru_float_strategy(
        2.0_f64.powi(100),
        TlruPromptEstimate::Integer((1_i128 << 100) + (1_i128 << 47)),
    );
    assert_eq!(strategy.get_priority(node), PriorityKey(0, 5));
}

#[test]
fn tlru_mixed_counts_cover_both_ends_of_the_exact_i128_sum_range() {
    let (mut arena, a) = arena_with_node();
    let node = arena.node_mut(a);
    node.tlru_history_len = usize::MAX;
    node.tlru_cached_prefix_len = usize::MAX;
    for estimate in [i128::MIN, i128::MAX - usize::MAX as i128] {
        let strategy = tlru_float_strategy(
            (estimate + usize::MAX as i128) as f64,
            TlruPromptEstimate::Integer(estimate),
        );
        assert_eq!(strategy.get_priority(node), PriorityKey(-1, 5));
    }
    // A large estimate remains valid while this node's actual history fits;
    // it need not reserve space for every possible native history length.
    node.tlru_history_len = 1;
    node.tlru_cached_prefix_len = 1;
    let strategy =
        tlru_float_strategy(i128::MAX as f64, TlruPromptEstimate::Integer(i128::MAX - 1));
    assert_eq!(strategy.get_priority(node), PriorityKey(-1, 5));
}

#[test]
fn tlru_float_counts_preserve_nan_infinity_and_zero_behavior() {
    let (arena, a) = arena_with_node();
    let node = arena.node(a);
    for (threshold, estimate, expected_class) in [
        (f64::NAN, 0.0, 0),
        (0.0, f64::NAN, 0),
        (f64::INFINITY, f64::INFINITY, 0),
        (f64::NEG_INFINITY, f64::NEG_INFINITY, 0),
        (f64::INFINITY, 0.0, -1),
        (f64::NEG_INFINITY, 0.0, 0),
        (0.0, f64::INFINITY, 0),
        (0.0, f64::NEG_INFINITY, -1),
        (-f64::MAX, f64::MAX, 0),
        (f64::MAX, -f64::MAX, -1),
        (1.0, -0.0, -1),
        (-0.0, 0.0, 0),
    ] {
        let strategy = tlru_float_strategy(threshold, TlruPromptEstimate::Float(estimate));
        assert_eq!(
            strategy.get_priority(node),
            PriorityKey(expected_class, 5),
            "threshold {threshold}, estimate {estimate}"
        );
    }
}

#[test]
#[cfg(target_pointer_width = "64")]
fn tlru_float_budget_compares_cached_integer_lengths_without_rounding_them() {
    let (mut arena, a) = arena_with_node();
    let node = arena.node_mut(a);
    node.tlru_history_len = (1_usize << 53) + 4;
    node.tlru_cached_prefix_len = node.tlru_history_len;
    // Cached length 2**53 + 3 rounds upward to the budget 2**53 + 4 as
    // f64, but the exact Python integer/float comparison must remain false.
    let strategy = tlru_float_strategy(0.0, TlruPromptEstimate::Float(0.0));
    assert_eq!(strategy.get_priority(node), PriorityKey(0, 5));
    let strategy = tlru_float_strategy(2.0, TlruPromptEstimate::Float(0.0));
    node.tlru_cached_prefix_len = node.tlru_history_len - 2;
    assert_eq!(strategy.get_priority(node), PriorityKey(0, 5));
    node.tlru_cached_prefix_len += 1;
    assert_eq!(strategy.get_priority(node), PriorityKey(-1, 5));

    // At the unsigned limit, converting history produces 2**64, which
    // cannot be met by any usize cached length. Saturating that conversion
    // or rounding the cached length first would misclassify the last leaf.
    node.tlru_history_len = usize::MAX;
    node.tlru_cached_prefix_len = usize::MAX;
    let strategy = tlru_float_strategy(0.0, TlruPromptEstimate::Float(0.0));
    assert_eq!(strategy.get_priority(node), PriorityKey(0, 5));
    assert!(
        !strategy
            .float_config
            .as_ref()
            .unwrap()
            .is_tel_safe(usize::MAX, usize::MAX)
    );
    let strategy = tlru_float_strategy(2048.0, TlruPromptEstimate::Float(0.0));
    node.tlru_cached_prefix_len = usize::MAX - 2047;
    assert_eq!(strategy.get_priority(node), PriorityKey(0, 5));
    node.tlru_cached_prefix_len += 1;
    assert_eq!(strategy.get_priority(node), PriorityKey(-1, 5));
}

#[test]
#[should_panic(expected = "T-LRU history + next_prompt_estimate overflowed i128")]
fn tlru_integer_history_overflow_panics_before_float_conversion() {
    let (arena, a) = arena_with_node();
    let strategy = tlru_float_strategy(i128::MAX as f64, TlruPromptEstimate::Integer(i128::MAX));
    strategy.get_priority(arena.node(a));
}

#[test]
fn tlru_factory_forwards_float_config_instead_of_the_integer_budget() {
    let (arena, a) = arena_with_node();
    let strategy = get_eviction_strategy::<Vec<i64>>(
        "TLrU",
        999,
        0,
        Some(TlruFloatConfig {
            threshold: 2.0,
            next_prompt_estimate: TlruPromptEstimate::Float(0.5),
        }),
    );
    assert_eq!(strategy.get_priority(arena.node(a)), PriorityKey(-1, 5));
}

#[test]
fn get_eviction_strategy_resolves_each_policy_name() {
    let (arena, a) = arena_with_node();
    let node = arena.node(NodeIdx_(a.0));
    // Distinct node fields make each policy's key identify its strategy.
    let cases = [
        ("lru", PriorityKey(5, 0)),
        ("LFU", PriorityKey(3, 5)),
        ("fifo", PriorityKey(7, 0)),
        ("mru", PriorityKey(-5, 0)),
        ("filo", PriorityKey(-7, 0)),
        ("priority", PriorityKey(9, 5)),
        ("slru", PriorityKey(1, 5)),
        ("tlru", PriorityKey(0, 5)),
    ];
    for (policy, expected) in cases {
        assert_eq!(
            get_eviction_strategy::<Vec<i64>>(policy, 2, 0, None).get_priority(node),
            expected,
            "policy {policy}"
        );
    }
}

#[test]
fn eviction_policy_names_are_case_insensitive() {
    let (arena, a) = arena_with_node();
    let node = arena.node(NodeIdx_(a.0));
    // Mixed-case names resolve to the same strategies as their lowercase forms.
    assert_eq!(
        get_eviction_strategy::<Vec<i64>>("LRU", 2, 0, None).get_priority(node),
        PriorityKey(5, 0)
    );
    assert_eq!(
        get_eviction_strategy::<Vec<i64>>("Priority", 2, 0, None).get_priority(node),
        PriorityKey(9, 5)
    );
}

#[test]
fn get_eviction_strategy_slru_default_threshold_is_two() {
    let (mut arena, a) = arena_with_node();
    let slru = get_eviction_strategy::<Vec<i64>>("slru", 2, 0, None);
    // Exactly 2 hits is protected under the factory default; 1 is not.
    arena.node_mut(NodeIdx_(a.0)).hit_count = 2;
    assert_eq!(
        slru.get_priority(arena.node(NodeIdx_(a.0))),
        PriorityKey(1, 5)
    );
    arena.node_mut(NodeIdx_(a.0)).hit_count = 1;
    assert_eq!(
        slru.get_priority(arena.node(NodeIdx_(a.0))),
        PriorityKey(0, 5)
    );
}

#[test]
fn tlru_factory_uses_the_tail_budget_and_accepts_mixed_case_names() {
    let (arena, a) = arena_with_node();
    let node = arena.node(a);
    assert_eq!(
        get_eviction_strategy::<Vec<i64>>("TLrU", 999, 0, None).get_priority(node),
        PriorityKey(0, 5)
    );
    assert_eq!(
        get_eviction_strategy::<Vec<i64>>("TLrU", 999, 1, None).get_priority(node),
        PriorityKey(-1, 5)
    );
}

#[test]
#[should_panic(expected = "Unknown eviction policy: random. Supported policies:")]
fn get_eviction_strategy_panics_on_an_unknown_policy() {
    get_eviction_strategy::<Vec<i64>>("Random", 2, 0, None);
}

#[test]
fn priority_keys_order_lexicographically() {
    assert!(PriorityKey(0, 9) < PriorityKey(1, 0));
    assert!(PriorityKey(1, 2) < PriorityKey(1, 3));
}
