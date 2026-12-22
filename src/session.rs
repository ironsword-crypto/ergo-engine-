//! Session-keyed expert residency (wave-2 step 4, code-side).
//!
//! The research's finding: within one session (a serve stream, a
//! mainnet-check pass) routing concentrates on a topical working
//! set, and a cache that knows the session's set holds it better
//! than global heat alone. This module is the policy half: given
//! a heat file from a PRIOR session on the same corpus (the route
//! analyzer's "layer expert count" lines), choose the protected
//! set — the experts the cache must prefer to keep resident —
//! under a byte budget drawn from the cache's own budget.
//!
//! Protection is a preference, never a pin: protected entries are
//! evicted only when no unprotected entry can free the room, so
//! the cache ceiling holds by the same construction as before.
//! The Forward wiring (ERGO_SESSION_HEAT / ERGO_SESSION_GB) lives
//! in model.rs; the measured benefit is a desktop A/B that stands
//! held with the rest of the wave-2 measurements.

use std::collections::HashSet;

/// Choose the protected set: global heat order (the shared
/// ordering — count desc, ties by (layer, expert)) over the
/// parsed counts, taken until the byte budget is covered.
/// `expert_bytes` is one expert's staged size at the running
/// config's dims.
pub fn choose_protected(
    counts: &[(usize, usize, u64)],
    budget_bytes: usize,
    expert_bytes: usize,
) -> HashSet<(usize, usize)> {
    let mut set = HashSet::new();
    if expert_bytes == 0 {
        return set;
    }
    let mut spent = 0usize;
    for (layer, expert) in crate::tier::heat_order(counts) {
        if spent + expert_bytes > budget_bytes {
            break;
        }
        set.insert((layer, expert));
        spent += expert_bytes;
    }
    set
}

/// Parse + choose in one step, from heat-file text.
pub fn protected_from_heat_text(
    text: &str,
    budget_bytes: usize,
    expert_bytes: usize,
) -> Result<HashSet<(usize, usize)>, String> {
    let counts = crate::tier::parse_heat(text)?;
    Ok(choose_protected(&counts, budget_bytes, expert_bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn protected_set_follows_global_heat_and_budget() {
        // expert = 100 B; budget 250 B -> exactly the two hottest.
        let counts = vec![(1, 5, 10), (2, 9, 40), (1, 3, 30), (2, 1, 20)];
        let set = choose_protected(&counts, 250, 100);
        assert_eq!(set.len(), 2);
        assert!(set.contains(&(2, 9)), "hottest first");
        assert!(set.contains(&(1, 3)), "second hottest");
        assert!(!set.contains(&(2, 1)), "budget spent before third");
    }

    #[test]
    fn protected_set_empty_on_zero_budget_or_expert() {
        let counts = vec![(1, 5, 10)];
        assert!(choose_protected(&counts, 0, 100).is_empty());
        assert!(choose_protected(&counts, 100, 0).is_empty());
        assert!(choose_protected(&[], 100, 100).is_empty());
    }

    #[test]
    fn protected_from_text_round_trips() {
        let set = protected_from_heat_text("4 12 7\n4 9 99\n", 100, 100).unwrap();
        assert_eq!(set, HashSet::from([(4, 9)]));
        assert!(protected_from_heat_text("bogus\n", 100, 100).is_err());
    }
}
