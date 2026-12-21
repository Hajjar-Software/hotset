//! Replay results against hand-computed traces and exhaustive search.

mod common;

use common::{layer, small_stream, stream, trace};
use hotset_model::{Fingerprint, ModelLayout};
use hotset_sim::{Cache, Error, LayerCounts, Policy, Pool, Replay, Scope, Semantics};
use hotset_trace::{Phase, Trace};
use proptest::prelude::*;

fn run(
    trace: &Trace,
    pools: Vec<Pool>,
    policy: Policy<'_>,
    semantics: Semantics,
) -> Vec<LayerCounts> {
    Replay::new(trace, pools)
        .unwrap()
        .run(policy, semantics)
        .unwrap()
}

/// `(hits, admissions)` of a single-layer stream.
fn single(steps: &[u16], slots: usize, policy: Policy<'_>, semantics: Semantics) -> (u64, u64) {
    let steps: Vec<_> = steps.iter().map(|&e| vec![e]).collect();
    let pool = Pool {
        layers: vec![0],
        slots,
    };
    let c = run(&stream(4, &steps), vec![pool], policy, semantics)[0];
    (c.hits, c.admissions)
}

#[test]
fn lru_evicts_the_least_recent_expert() {
    assert_eq!(
        single(&[0, 1, 2, 0], 2, Policy::Lru, Semantics::Fetch),
        (0, 4)
    );
    assert_eq!(
        single(&[0, 0, 1, 2, 0], 2, Policy::Lru, Semantics::Fetch),
        (1, 4)
    );
}

#[test]
fn lfu_keeps_the_most_requested_expert() {
    assert_eq!(
        single(&[0, 0, 1, 2, 0], 2, Policy::Lfu, Semantics::Fetch),
        (2, 3)
    );
    // Counts survive eviction: 1 returns with count 2, so 2 is evicted.
    assert_eq!(
        single(&[0, 1, 0, 2, 1], 2, Policy::Lfu, Semantics::Fetch),
        (1, 4)
    );
}

#[test]
fn decayed_lfu_forgets_old_requests() {
    let steps = [0, 0, 0, 1, 1, 2, 1];
    assert_eq!(single(&steps, 2, Policy::Lfu, Semantics::Fetch), (3, 4));
    let decayed = Policy::DecayedLfu {
        half_life: 1.0,
        admit: 0.0,
    };
    assert_eq!(single(&steps, 2, decayed, Semantics::Fetch), (4, 3));
    let slow = Policy::DecayedLfu {
        half_life: 1e9,
        admit: 0.0,
    };
    assert_eq!(single(&steps, 2, slow, Semantics::Fetch), (3, 4));
}

#[test]
fn decayed_lfu_admission_ratio_keeps_hot_experts_under_bypass() {
    let steps = [0, 0, 0, 1, 1, 1, 2, 0, 1];
    let lfu = |admit| Policy::DecayedLfu {
        half_life: 1e9,
        admit,
    };
    // Admitting every miss lets the one-off 2 evict 0, which then misses.
    assert_eq!(single(&steps, 2, lfu(0.0), Semantics::Bypass), (5, 4));
    // 2 has a third of 0's count, below the ratio 2: it is computed in the
    // slow tier and 0 stays.
    assert_eq!(single(&steps, 2, lfu(2.0), Semantics::Bypass), (6, 2));
    // Fetch must admit, so the ratio does not apply.
    assert_eq!(
        single(&steps, 2, lfu(2.0), Semantics::Fetch),
        single(&steps, 2, lfu(0.0), Semantics::Fetch)
    );
}

#[test]
fn min_evicts_the_expert_needed_furthest_ahead() {
    let steps = [0, 1, 2, 0, 1];
    assert_eq!(single(&steps, 2, Policy::Lru, Semantics::Fetch), (0, 5));
    assert_eq!(single(&steps, 2, Policy::Min, Semantics::Fetch), (1, 4));
}

#[test]
fn min_under_bypass_declines_experts_that_do_not_pay_off() {
    let steps = [0, 1, 2, 0, 1];
    assert_eq!(single(&steps, 2, Policy::Min, Semantics::Bypass), (2, 2));
    // Never used again: not admitted even into a free slot.
    assert_eq!(
        single(&[3, 0, 0], 2, Policy::Min, Semantics::Bypass),
        (1, 1)
    );
    // Online policies admit every miss under both semantics.
    assert_eq!(single(&steps, 2, Policy::Lru, Semantics::Bypass), (0, 5));
}

#[test]
fn min_under_bypass_does_not_admit_what_it_evicts_in_the_same_step() {
    // One slot, steps {0, 1}, {1, 2}, {0, 2}: admitting 0 before 1 would
    // evict it again at once; MIN admits 1, then 2.
    let trace = stream(3, &[vec![0, 1], vec![1, 2], vec![0, 2]]);
    let counts = run(
        &trace,
        vec![Pool {
            layers: vec![0],
            slots: 1,
        }],
        Policy::Min,
        Semantics::Bypass,
    );
    assert_eq!((counts[0].hits, counts[0].admissions), (2, 2));
}

#[test]
fn static_keeps_its_pins_and_admits_nothing() {
    let pins = [vec![0]];
    let fixed = Policy::Static(&pins);
    assert_eq!(single(&[0, 1, 0, 1, 0], 1, fixed, Semantics::Fetch), (3, 0));
    assert_eq!(
        single(&[0, 1, 0, 1, 0], 1, fixed, Semantics::Bypass),
        (3, 0)
    );
    // MIN under fetch must admit every miss, so static can beat it.
    assert_eq!(
        single(&[0, 1, 0, 1, 0], 1, Policy::Min, Semantics::Fetch),
        (0, 5)
    );
}

#[test]
fn decayed_lfu_needs_a_positive_half_life() {
    let trace = stream(2, &[vec![0]]);
    let replay = Replay::new(
        &trace,
        vec![Pool {
            layers: vec![0],
            slots: 1,
        }],
    )
    .unwrap();
    for half_life in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let err = replay
            .run(
                Policy::DecayedLfu {
                    half_life,
                    admit: 0.0,
                },
                Semantics::Fetch,
            )
            .unwrap_err();
        assert!(err.to_string().contains("half-life"), "{err}");
    }
    for admit in [-1.0, f64::NAN, f64::INFINITY] {
        let err = replay
            .run(
                Policy::DecayedLfu {
                    half_life: 1.0,
                    admit,
                },
                Semantics::Bypass,
            )
            .unwrap_err();
        assert!(err.to_string().contains("admission"), "{err}");
    }
}

#[test]
fn experts_of_the_current_step_are_not_evicted() {
    // Cap 2, step {0, 1} then {0, 2}: 2 may only replace 1, never 0.
    let steps = [vec![0, 1], vec![0, 2], vec![0, 1]];
    let pool = Pool {
        layers: vec![0],
        slots: 2,
    };
    let c = run(
        &stream(4, &steps),
        vec![pool.clone()],
        Policy::Lru,
        Semantics::Fetch,
    )[0];
    assert_eq!((c.requests, c.hits, c.admissions), (6, 2, 4));
    // With a single slot, the second miss of a step finds no victim.
    let one = Pool {
        layers: vec![0],
        slots: 1,
    };
    let c = run(
        &stream(4, &steps[..1]),
        vec![one],
        Policy::Lru,
        Semantics::Fetch,
    )[0];
    assert_eq!((c.hits, c.admissions), (0, 1));
}

#[test]
fn a_micro_batch_requests_the_union_of_its_tokens_and_prefill_is_skipped() {
    let tokens = [
        (Phase::Prefill, 0, vec![vec![2]]),
        (Phase::Decode, 1, vec![vec![1]]),
        (Phase::Decode, 1, vec![vec![1]]),
        (Phase::Decode, 1, vec![vec![0]]),
        (Phase::Decode, 2, vec![vec![1]]),
    ];
    let pool = Pool {
        layers: vec![0],
        slots: 4,
    };
    let c = run(
        &trace(&[4], 1, &tokens),
        vec![pool],
        Policy::Lru,
        Semantics::Fetch,
    )[0];
    assert_eq!((c.requests, c.hits, c.admissions), (3, 1, 2));
}

#[test]
fn a_global_pool_is_shared_and_counted_per_layer() {
    // Layer 0 alternates two experts, layer 1 always wants expert 0.
    let tokens: Vec<_> = (0u32..4)
        .map(|t| {
            (
                Phase::Decode,
                t,
                vec![vec![u16::try_from(t % 2).unwrap()], vec![0]],
            )
        })
        .collect();
    let trace = trace(&[2, 2], 1, &tokens);
    let shared = Pool {
        layers: vec![0, 1],
        slots: 3,
    };
    let c = run(&trace, vec![shared], Policy::Lru, Semantics::Fetch);
    assert_eq!((c[0].requests, c[0].hits, c[0].admissions), (4, 2, 2));
    assert_eq!((c[1].requests, c[1].hits, c[1].admissions), (4, 3, 1));
    let split = vec![
        Pool {
            layers: vec![0],
            slots: 1,
        },
        Pool {
            layers: vec![1],
            slots: 1,
        },
    ];
    let c = run(&trace, split.clone(), Policy::Lru, Semantics::Fetch);
    assert_eq!((c[0].hits, c[1].hits), (0, 3));

    let mut resized = Replay::new(&trace, split).unwrap();
    resized.resize(&[2, 0]).unwrap();
    let c = resized.run(Policy::Lru, Semantics::Fetch).unwrap();
    assert_eq!((c[0].hits, c[1].hits), (2, 0));
    let err = resized.resize(&[1]).unwrap_err().to_string();
    assert_eq!(err, "invalid pools: 1 slot counts for 2 pools");
}

#[test]
fn top_requested_fills_each_pool_with_its_most_requested_experts() {
    let tokens: Vec<_> = [[0, 1], [0, 1], [1, 1], [2, 0]]
        .iter()
        .zip(0u32..)
        .map(|(ids, t)| (Phase::Decode, t, ids.iter().map(|&e| vec![e]).collect()))
        .collect();
    let trace = trace(&[3, 3], 1, &tokens);
    let shared = Pool {
        layers: vec![0, 1],
        slots: 2,
    };
    let replay = Replay::new(&trace, vec![shared]).unwrap();
    assert_eq!(replay.requests(), vec![vec![2, 1, 1], vec![1, 3, 0]]);
    // Layer 1 expert 1 has 3 requests, layer 0 expert 0 has 2.
    let pins = replay.top_requested();
    assert_eq!(pins, vec![vec![0], vec![1]]);
    let c = replay.run(Policy::Static(&pins), Semantics::Fetch).unwrap();
    assert_eq!((c[0].hits, c[1].hits), (2, 3));
}

#[test]
fn scopes_split_the_budget_into_whole_experts() {
    let model = ModelLayout {
        arch: "test".into(),
        n_blocks: 3,
        moe_layers: vec![layer(0, 4, 100), layer(1, 4, 100), layer(2, 2, 300)],
        dense_blocks: Vec::new(),
        mtp_blocks: Vec::new(),
        mtp_bytes: 0,
        dense_bytes: 0,
        dense_read_bytes: 0,
        kv_bytes_per_token: None,
        state_bytes: None,
        fingerprint: Fingerprint([0; 32]),
    };
    let slots = |scope: Scope, budget| -> Vec<(Vec<usize>, usize)> {
        scope
            .pools(&model, budget)
            .into_iter()
            .map(|p| (p.layers, p.slots))
            .collect()
    };
    assert_eq!(
        slots(Scope::Layer, 900),
        [(vec![0], 3), (vec![1], 3), (vec![2], 1)]
    );
    // 800 of 1400 expert bytes are in the 100-byte class: 514 bytes, 5 slots.
    assert_eq!(slots(Scope::Global, 900), [(vec![0, 1], 5), (vec![2], 1)]);
    assert_eq!(slots(Scope::Global, 0), [(vec![0, 1], 0), (vec![2], 0)]);
    assert_eq!(
        slots(Scope::Global, u64::MAX),
        [(vec![0, 1], 8), (vec![2], 2)]
    );
}

#[test]
fn pools_must_cover_each_layer_once() {
    let trace = stream(4, &[vec![0]]);
    let pool = |layers: Vec<usize>| Pool { layers, slots: 1 };
    let err = |pools| Replay::new(&trace, pools).unwrap_err().to_string();
    assert_eq!(err(vec![]), "invalid pools: layer 0 is in no pool");
    assert_eq!(
        err(vec![pool(vec![0]), pool(vec![0])]),
        "invalid pools: layer 0 is in two pools"
    );
    assert_eq!(
        err(vec![pool(vec![0, 1])]),
        "invalid pools: layer 1 is not in the trace (1 layers)"
    );
}

#[test]
fn pins_must_fit_the_pools() {
    let trace = stream(4, &[vec![0]]);
    let pool = Pool {
        layers: vec![0],
        slots: 1,
    };
    let replay = Replay::new(&trace, vec![pool]).unwrap();
    let err = |sets: &[Vec<u16>]| {
        let e = replay
            .run(Policy::Static(sets), Semantics::Fetch)
            .unwrap_err();
        assert!(matches!(e, Error::Pins(_)));
        e.to_string()
    };
    assert_eq!(err(&[]), "invalid pins: 0 pin sets for 1 trace layers");
    assert_eq!(err(&[vec![4]]), "invalid pins: layer 0: expert 4 out of 4");
    assert_eq!(
        err(&[vec![1, 1]]),
        "invalid pins: layer 0: expert 1 pinned twice"
    );
    assert_eq!(
        err(&[vec![0, 1]]),
        "invalid pins: 2 experts pinned in a pool of 1 slots (layers [0])"
    );
}

/// Fewest misses of any schedule, by dynamic programming over resident sets.
fn exhaustive_misses(
    universe: usize,
    slots: usize,
    steps: &[Vec<u16>],
    semantics: Semantics,
) -> u64 {
    let states: Vec<u32> = (0u32..1 << universe)
        .filter(|s| s.count_ones() as usize <= slots)
        .collect();
    let mut best = vec![u64::MAX; 1 << universe];
    best[0] = 0;
    for step in steps {
        let reqs = step.iter().fold(0u32, |m, &e| m | 1 << e);
        let mut next = vec![u64::MAX; 1 << universe];
        for &s in &states {
            if best[s as usize] == u64::MAX {
                continue;
            }
            let cost = best[s as usize] + u64::from((reqs & !s).count_ones());
            for &s2 in &states {
                let complete = semantics == Semantics::Bypass || reqs & !s2 == 0;
                if complete && (s2 & !s) & !reqs == 0 {
                    next[s2 as usize] = next[s2 as usize].min(cost);
                }
            }
        }
        best = next;
    }
    best.into_iter().min().unwrap()
}

fn misses(c: &[LayerCounts]) -> u64 {
    c.iter().map(LayerCounts::misses).sum()
}

fn hits(c: &[LayerCounts]) -> u64 {
    c.iter().map(|c| c.hits).sum()
}

proptest! {
    #[test]
    fn min_matches_exhaustive_search((universe, slots, steps) in small_stream()) {
        let trace = stream(u32::try_from(universe).unwrap(), &steps);
        let pool = Pool { layers: vec![0], slots };
        let replay = Replay::new(&trace, vec![pool]).unwrap();
        let bypass = replay.run(Policy::Min, Semantics::Bypass).unwrap();
        prop_assert_eq!(misses(&bypass), exhaustive_misses(universe, slots, &steps, Semantics::Bypass));
        // Fetch needs room for a whole step.
        if steps[0].len() <= slots {
            let fetch = replay.run(Policy::Min, Semantics::Fetch).unwrap();
            prop_assert_eq!(misses(&fetch), exhaustive_misses(universe, slots, &steps, Semantics::Fetch));
        }
    }

    #[test]
    fn min_hits_at_least_as_often_as_every_policy(
        steps in proptest::collection::vec(
            (proptest::sample::subsequence((0u16..6).collect::<Vec<_>>(), 2),
             proptest::sample::subsequence((0u16..6).collect::<Vec<_>>(), 2)),
            1..40,
        ),
        slots in 2usize..=6,
        half_life in 0.5f64..64.0,
    ) {
        let tokens: Vec<_> = (0u32..)
            .zip(&steps)
            .map(|(t, (a, b))| (Phase::Decode, t, vec![a.clone(), b.clone()]))
            .collect();
        let trace = trace(&[6, 6], 2, &tokens);
        let pool = Pool { layers: vec![0, 1], slots };
        let replay = Replay::new(&trace, vec![pool]).unwrap();
        let pins = replay.top_requested();
        let online = [
            Policy::Lru,
            Policy::Lfu,
            Policy::DecayedLfu { half_life, admit: 0.0 },
            Policy::DecayedLfu { half_life, admit: 1.5 },
        ];
        let min_fetch = hits(&replay.run(Policy::Min, Semantics::Fetch).unwrap());
        let min_bypass = hits(&replay.run(Policy::Min, Semantics::Bypass).unwrap());
        for policy in online {
            let fetch = replay.run(policy, Semantics::Fetch).unwrap();
            prop_assert!(min_fetch >= hits(&fetch), "{policy:?} under fetch");
            prop_assert!(min_bypass >= hits(&fetch), "{policy:?} under fetch vs bypass");
            prop_assert!(min_bypass >= hits(&replay.run(policy, Semantics::Bypass).unwrap()));
        }
        // Pins start resident for free; MIN pays one miss to load each.
        let fixed = replay.run(Policy::Static(&pins), Semantics::Bypass).unwrap();
        let pinned: usize = pins.iter().map(Vec::len).sum();
        prop_assert!(min_bypass + pinned as u64 >= hits(&fixed));
        // Same input, same counts.
        prop_assert_eq!(replay.run(Policy::Lfu, Semantics::Fetch).unwrap(),
                        replay.run(Policy::Lfu, Semantics::Fetch).unwrap());
    }

    #[test]
    fn cache_serves_a_stream_like_the_replay(
        (universe, slots, steps) in small_stream(),
        half_life in 0.5f64..16.0,
        admit in 0.0f64..2.0,
    ) {
        let trace = stream(u32::try_from(universe).unwrap(), &steps);
        let replay = Replay::new(&trace, vec![Pool { layers: vec![0], slots }]).unwrap();
        for policy in [Policy::Lru, Policy::Lfu, Policy::DecayedLfu { half_life, admit }] {
            for semantics in [Semantics::Fetch, Semantics::Bypass] {
                let want = replay.run(policy, semantics).unwrap()[0];
                let mut cache = Cache::new(universe, slots, policy, semantics).unwrap();
                let (mut misses, mut admissions) = (0, 0);
                let mut resident = vec![false; universe];
                for step in &steps {
                    let ids: Vec<u32> = step.iter().map(|&e| u32::from(e)).collect();
                    let missed = cache.step(&ids).to_vec();
                    prop_assert!(ids.iter().all(|e| missed.contains(e) != resident[*e as usize]));
                    misses += missed.len() as u64;
                    for &(id, victim) in cache.admitted() {
                        prop_assert!(missed.contains(&id));
                        if let Some(v) = victim {
                            prop_assert!(resident[v as usize]);
                            resident[v as usize] = false;
                        }
                        resident[id as usize] = true;
                        admissions += 1;
                    }
                    prop_assert!(resident.iter().filter(|&&r| r).count() <= slots);
                }
                prop_assert_eq!(want.requests - want.hits, misses, "{:?} {:?}", policy, semantics);
                prop_assert_eq!(want.admissions, admissions, "{:?} {:?}", policy, semantics);
            }
        }
    }
}

#[test]
fn cache_refuses_min_and_static_pins() {
    assert!(matches!(
        Cache::new(4, 2, Policy::Min, Semantics::Fetch),
        Err(Error::Policy(_))
    ));
    let pins = [vec![0u16]];
    assert!(matches!(
        Cache::new(4, 2, Policy::Static(&pins), Semantics::Fetch),
        Err(Error::Policy(_))
    ));
}

#[test]
#[should_panic(expected = "id 5 repeated in one step")]
fn cache_panics_on_an_id_repeated_in_one_step() {
    let mut cache = Cache::new(8, 2, Policy::Lru, Semantics::Fetch).unwrap();
    cache.step(&[5, 5]);
}

#[test]
fn scope_and_semantics_parse_their_names_and_list_them_on_a_typo() {
    for s in [Scope::Layer, Scope::Global] {
        assert_eq!(s.name().parse::<Scope>(), Ok(s));
    }
    for s in [Semantics::Fetch, Semantics::Bypass] {
        assert_eq!(s.name().parse::<Semantics>(), Ok(s));
    }
    assert_eq!(
        "fetched".parse::<Semantics>().unwrap_err().to_string(),
        "semantics must be one of `fetch`, `bypass`, not `fetched`"
    );
}
