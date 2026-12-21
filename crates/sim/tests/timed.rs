//! Timed replays against hand-computed seconds, and the bound against every
//! policy.

mod common;

use common::{layer, small_stream, stream, trace};
use hotset_hw::{Backend, CurvePoint, Link, Profile, Source, System, Tier};
use hotset_model::{Fingerprint, ModelLayout};
use hotset_sim::{Error, Policy, Pool, Replay, Scope, Semantics, Settings, Tiers, compare};
use hotset_trace::Phase;
use proptest::prelude::*;

/// One GB: with rates in GB/s, an expert of this size reads in 1/rate s.
const GB: u64 = 1_000_000_000;

fn model(n_experts: u32, expert_bytes: u64, dense_read_bytes: u64) -> ModelLayout {
    ModelLayout {
        arch: "test".into(),
        n_blocks: 1,
        moe_layers: vec![layer(0, n_experts, expert_bytes)],
        dense_blocks: Vec::new(),
        mtp_blocks: Vec::new(),
        mtp_bytes: 0,
        dense_bytes: dense_read_bytes,
        dense_read_bytes,
        kv_bytes_per_token: None,
        state_bytes: None,
        fingerprint: Fingerprint([0; 32]),
    }
}

fn tier(name: &str, read_gbps: Option<f64>, latency_us: Option<f64>) -> Tier {
    Tier {
        name: name.into(),
        capacity_bytes: 1 << 50,
        read_gbps,
        compute_gbps: None,
        curve: Vec::new(),
        latency_us,
        source: Source::User,
    }
}

fn link(gbps: f64) -> Link {
    Link {
        from: "slow".into(),
        to: "fast".into(),
        gbps,
        source: Source::User,
    }
}

fn one_slot(steps: &[u16]) -> Replay {
    let steps: Vec<_> = steps.iter().map(|&e| vec![e]).collect();
    let pool = Pool {
        layers: vec![0],
        slots: 1,
    };
    Replay::new(&stream(4, &steps), vec![pool]).unwrap()
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * b.abs().max(1.0)
}

#[test]
fn fetch_copies_every_miss_before_reading_it() {
    // Fast 10 GB/s, slow 2 GB/s behind a 1 GB/s link, 100 us latency.
    let (fast, slow, link) = (
        tier("fast", Some(10.0), None),
        tier("slow", Some(2.0), Some(100.0)),
        link(1.0),
    );
    let tiers = Tiers {
        fast: &fast,
        slow: &slow,
        link: Some(&link),
    };
    let model = model(4, GB, GB);
    // LRU with one slot misses all of 0, 1, 0.
    let t = one_slot(&[0, 1, 0])
        .timed(Policy::Lru, Semantics::Fetch, &model, &tiers)
        .unwrap();
    assert_eq!(t.tokens, 3);
    assert!(close(t.dense, 0.3), "{t:?}");
    assert!(close(t.fast, 0.3), "{t:?}");
    assert!(close(t.transfer, 3.0 * 1.0001), "{t:?}");
    assert!(close(t.slow, 0.0), "{t:?}");
    assert!(close(t.seconds, 0.3 + 0.3 + 3.0003), "{t:?}");
    assert!(close(t.tokens_per_second(), 3.0 / 3.6003), "{t:?}");
}

#[test]
fn a_compute_rate_replaces_the_read_bandwidth_in_compute_terms() {
    // Same run as above, but the fast tier computes at 5 GB/s: dense and
    // expert reads take twice as long, copies are unchanged.
    let fast = Tier {
        compute_gbps: Some(5.0),
        ..tier("fast", Some(10.0), None)
    };
    let (slow, link) = (tier("slow", Some(2.0), Some(100.0)), link(1.0));
    let tiers = Tiers {
        fast: &fast,
        slow: &slow,
        link: Some(&link),
    };
    let t = one_slot(&[0, 1, 0])
        .timed(Policy::Lru, Semantics::Fetch, &model(4, GB, GB), &tiers)
        .unwrap();
    assert!(close(t.dense, 0.6), "{t:?}");
    assert!(close(t.fast, 0.6), "{t:?}");
    assert!(close(t.seconds, 0.6 + 0.6 + 3.0003), "{t:?}");
}

#[test]
fn bypass_overlaps_slow_compute_with_admissions() {
    let (fast, slow, link) = (
        tier("fast", Some(10.0), None),
        tier("slow", Some(2.0), Some(100.0)),
        link(1.0),
    );
    let tiers = Tiers {
        fast: &fast,
        slow: &slow,
        link: Some(&link),
    };
    let model = model(4, GB, GB);
    // MIN admits 0 (needed again), computes 1 in place, then hits 0:
    // max(0.5, 1.0001) + 0.5 + 0.1, plus 0.3 of dense reads.
    let replay = one_slot(&[0, 1, 0]);
    let t = replay
        .timed(Policy::Min, Semantics::Bypass, &model, &tiers)
        .unwrap();
    assert!(close(t.slow, 1.0), "{t:?}");
    assert!(close(t.transfer, 1.0001), "{t:?}");
    assert!(close(t.fast, 0.1), "{t:?}");
    assert!(close(t.seconds, 1.0001 + 0.5 + 0.1 + 0.3), "{t:?}");
    // The fast tier and the slow tier split the 3 GB of dense and expert
    // reads at 1 GB to the slow tier: 0.5 s each.
    let bound = replay.bound(&model, &tiers).unwrap();
    assert!(close(bound, 0.5), "{bound}");
}

#[test]
fn copies_follow_the_curve_and_the_link_caps_them() {
    let fast = tier("fast", Some(10.0), None);
    let slow = Tier {
        curve: vec![
            CurvePoint {
                block: GB,
                qd: 1,
                gbps: 0.5,
                backend: Backend::Threads,
            },
            CurvePoint {
                block: GB,
                qd: 2,
                gbps: 4.0,
                backend: Backend::Threads,
            },
        ],
        ..tier("slow", None, None)
    };
    let model = model(4, GB, 0);
    let steps = [vec![0, 1]];
    let pool = Pool {
        layers: vec![0],
        slots: 2,
    };
    let replay = Replay::new(&stream(4, &steps), vec![pool]).unwrap();
    let timed = |link: Option<&Link>| {
        let tiers = Tiers {
            fast: &fast,
            slow: &slow,
            link,
        };
        replay
            .timed(Policy::Lru, Semantics::Fetch, &model, &tiers)
            .unwrap()
            .transfer
    };
    // Two misses at once read at the qd 2 point.
    assert!(close(timed(None), 0.5));
    assert!(close(timed(Some(&link(1.0))), 2.0));
}

#[test]
fn comparing_a_trace_without_decode_tokens_on_hardware_is_refused() {
    let model = model(4, GB, GB);
    let trace = trace(&[4], 1, &[(Phase::Prefill, 0, vec![vec![1]])]);
    let hw = Profile {
        tiers: vec![
            tier("fast", Some(10.0), None),
            tier("slow", Some(2.0), None),
        ],
        links: Vec::new(),
        system: System {
            unified_memory: false,
            cpu_isa: Vec::new(),
            cores: 1,
        },
        calibrations: Vec::new(),
    };
    let tiers = Tiers::pick(&hw, None, None).unwrap();
    let settings = Settings {
        budget: GB,
        scope: Scope::Layer,
        semantics: Semantics::Fetch,
        half_life: 16.0,
        admit: 0.0,
        prefetch: None,
    };
    let err = compare(&model, &trace, None, &settings, Some((&hw, tiers))).unwrap_err();
    assert!(matches!(err, Error::NoTokens), "{err}");
    assert!(compare(&model, &trace, None, &settings, None).is_ok());
    let settings = Settings {
        prefetch: Some(5.0),
        ..settings
    };
    let err = compare(&model, &trace, None, &settings, None).unwrap_err();
    assert!(err.to_string().contains("hardware profile"), "{err}");
}

#[test]
fn timing_refuses_hardware_that_cannot_run_the_model() {
    let fast = tier("fast", Some(10.0), None);
    let slow = tier("slow", Some(2.0), None);
    let model = model(4, GB, GB);
    let replay = one_slot(&[0, 1, 0]);
    let err = |fast: &Tier, slow: &Tier, semantics| {
        let tiers = Tiers {
            fast,
            slow,
            link: None,
        };
        replay
            .timed(Policy::Lru, semantics, &model, &tiers)
            .unwrap_err()
            .to_string()
    };
    let fetch = Semantics::Fetch;
    let no_rate = tier("fast", None, None);
    assert!(err(&no_rate, &slow, fetch).contains("needs read_gbps"));
    let curve_only = Tier {
        curve: vec![CurvePoint {
            block: GB,
            qd: 1,
            gbps: 1.0,
            backend: Backend::Threads,
        }],
        ..tier("slow", None, None)
    };
    assert!(err(&fast, &curve_only, Semantics::Bypass).contains("use fetch"));
    // Dense weights plus one slot need 2 GB.
    let small = Tier {
        capacity_bytes: 2 * GB - 1,
        ..fast.clone()
    };
    assert!(err(&small, &slow, fetch).contains("exceed tier `fast`"));
    let tight = Tier {
        capacity_bytes: 4 * GB - 1,
        ..slow.clone()
    };
    assert!(err(&fast, &tight, fetch).contains("exceed tier `slow`"));

    let tiers = Tiers {
        fast: &fast,
        slow: &slow,
        link: None,
    };
    let mut two_layers = model.clone();
    two_layers.moe_layers.push(layer(1, 4, GB));
    let e = replay.bound(&two_layers, &tiers).unwrap_err();
    assert!(matches!(e, Error::Pools(_)), "{e}");

    let mut mixed = two_layers.clone();
    mixed.moe_layers[1] = layer(1, 4, 2 * GB);
    let shared = Pool {
        layers: vec![0, 1],
        slots: 1,
    };
    let steps = [(Phase::Decode, 0, vec![vec![0], vec![1]])];
    let both = Replay::new(&trace(&[4, 4], 1, &steps), vec![shared]).unwrap();
    let e = both.bound(&mixed, &tiers).unwrap_err();
    assert!(e.to_string().contains("mixes expert sizes"), "{e}");
    assert!(both.bound(&two_layers, &tiers).is_ok());

    let stalled = Tier {
        read_gbps: Some(0.0),
        ..slow.clone()
    };
    assert!(err(&fast, &stalled, fetch).contains("positive, finite speeds"));
    let late = tier("slow", Some(2.0), Some(f64::NAN));
    assert!(err(&fast, &late, fetch).contains("positive, finite speeds"));
}

proptest! {
    #[test]
    fn no_policy_beats_the_bound(
        (universe, slots, steps) in small_stream(),
        expert_mb in 1u64..64,
        dense_mb in 0u64..64,
        rates in (0.5f64..100.0, proptest::option::of(0.1f64..50.0), 0.1f64..50.0),
        link_gbps in proptest::option::of(0.1f64..50.0),
        latency_us in proptest::option::of(0.0f64..200.0),
    ) {
        let (fast_gbps, slow_gbps, curve_gbps) = rates;
        let fast = tier("fast", Some(fast_gbps), None);
        let slow = Tier {
            curve: vec![CurvePoint { block: expert_mb << 20, qd: 2, gbps: curve_gbps , backend: Backend::Threads}],
            ..tier("slow", slow_gbps, latency_us)
        };
        let link = link_gbps.map(link);
        let tiers = Tiers { fast: &fast, slow: &slow, link: link.as_ref() };
        let model = model(
            u32::try_from(universe).unwrap(),
            expert_mb << 20,
            dense_mb << 20,
        );
        let pool = Pool { layers: vec![0], slots };
        let replay = Replay::new(&stream(u32::try_from(universe).unwrap(), &steps), vec![pool])
            .unwrap();
        let bound = replay.bound(&model, &tiers).unwrap();
        prop_assert!(bound > 0.0);
        let pins = replay.top_requested();
        let policies = [
            Policy::Static(&pins),
            Policy::Lru,
            Policy::Lfu,
            Policy::DecayedLfu { half_life: 2.0, admit: 0.0 },
            Policy::DecayedLfu { half_life: 2.0, admit: 1.5 },
            Policy::Min,
        ];
        let semantics: &[Semantics] = if slow_gbps.is_some() {
            &[Semantics::Fetch, Semantics::Bypass]
        } else {
            &[Semantics::Fetch]
        };
        for policy in policies {
            for &s in semantics {
                let t = replay.timed(policy, s, &model, &tiers).unwrap();
                prop_assert!(
                    bound <= t.seconds * (1.0 + 1e-9),
                    "{policy:?} {s:?}: bound {bound} > {}", t.seconds
                );
            }
        }
    }
}

/// `(universe, slots per pool, steps)` over four layers, `k` experts each.
fn four_layers() -> impl Strategy<Value = (usize, [usize; 2], Vec<Vec<Vec<u16>>>)> {
    (2usize..=5, 1usize..=3).prop_flat_map(|(universe, k)| {
        let ids: Vec<u16> = (0..u16::try_from(universe).unwrap()).collect();
        let step = proptest::sample::subsequence(ids, k.min(universe));
        (
            Just(universe),
            [0usize..=4, 0usize..=4],
            proptest::collection::vec(proptest::collection::vec(step, 4), 1..=6),
        )
    })
}

fn curve_point() -> impl Strategy<Value = CurvePoint> {
    (1u64..64, 1u32..=4, 0.1f64..50.0).prop_map(|(mb, qd, gbps)| CurvePoint {
        block: mb << 20,
        qd,
        gbps,
        backend: Backend::Threads,
    })
}

proptest! {
    #[test]
    fn no_policy_beats_the_bound_across_pools_of_two_layers(
        (universe, slots, steps) in four_layers(),
        expert_mb in [1u64..64, 1u64..64],
        micro_batch in 1u32..=3,
        dense_mb in 0u64..64,
        fast_gbps in 0.5f64..100.0,
        slow_gbps in proptest::option::of(0.1f64..50.0),
        curve in proptest::collection::vec(curve_point(), 1..=3),
        link_gbps in proptest::option::of(0.1f64..50.0),
        latency_us in proptest::option::of(0.0f64..200.0),
    ) {
        let fast = tier("fast", Some(fast_gbps), None);
        let slow = Tier { curve, ..tier("slow", slow_gbps, latency_us) };
        let link = link_gbps.map(link);
        let tiers = Tiers { fast: &fast, slow: &slow, link: link.as_ref() };
        let n = u32::try_from(universe).unwrap();
        // Pools 0 and 1 hold layers {0, 2} and {1, 3}, so pool steps
        // interleave two layers of one size.
        let mut model = model(n, expert_mb[0] << 20, dense_mb << 20);
        model.n_blocks = 4;
        model.moe_layers = (0..4)
            .map(|l| layer(l, n, expert_mb[l as usize % 2] << 20))
            .collect();
        let tokens: Vec<_> = (0u32..)
            .zip(steps)
            .map(|(t, ids)| (Phase::Decode, t / micro_batch, ids))
            .collect();
        let k = u32::try_from(tokens[0].2[0].len()).unwrap();
        let pools = (0..2)
            .map(|p| Pool { layers: vec![p, p + 2], slots: slots[p] })
            .collect();
        let replay = Replay::new(&trace(&[n; 4], k, &tokens), pools).unwrap();
        let bound = replay.bound(&model, &tiers).unwrap();
        prop_assert!(bound > 0.0);
        let pins = replay.top_requested();
        let policies = [
            Policy::Static(&pins),
            Policy::Lru,
            Policy::Lfu,
            Policy::DecayedLfu { half_life: 2.0, admit: 0.0 },
            Policy::DecayedLfu { half_life: 2.0, admit: 1.5 },
            Policy::Min,
        ];
        let semantics: &[Semantics] = if slow_gbps.is_some() {
            &[Semantics::Fetch, Semantics::Bypass]
        } else {
            &[Semantics::Fetch]
        };
        for policy in policies {
            for &s in semantics {
                let t = replay.timed(policy, s, &model, &tiers).unwrap();
                prop_assert!(
                    bound <= t.seconds * (1.0 + 1e-9),
                    "{policy:?} {s:?}: bound {bound} > {}", t.seconds
                );
            }
        }
    }
}

/// Two one-slot layers routing 0, 1 and 1, 0 over two tokens: LRU misses
/// every request. Experts are 1 GB, dense reads 1 GB per micro-batch.
fn two_layers_missing_everything() -> (ModelLayout, Replay) {
    let model = ModelLayout {
        moe_layers: vec![layer(0, 4, GB), layer(1, 4, GB)],
        n_blocks: 2,
        ..model(4, GB, GB)
    };
    let tokens = [
        (Phase::Decode, 0, vec![vec![0], vec![1]]),
        (Phase::Decode, 1, vec![vec![1], vec![0]]),
    ];
    let pools = (0..2)
        .map(|l| Pool {
            layers: vec![l],
            slots: 1,
        })
        .collect();
    let replay = Replay::new(&trace(&[4, 4], 1, &tokens), pools).unwrap();
    (model, replay)
}

#[test]
fn prefetch_hides_the_next_layers_reads_behind_compute() {
    // Each layer computes 2 s of expert reads plus 1 s of dense reads,
    // longer than the 1 s copy of its miss.
    let (fast, slow) = (tier("fast", Some(0.5), None), tier("slow", Some(1.0), None));
    let tiers = Tiers {
        fast: &fast,
        slow: &slow,
        link: None,
    };
    let (model, replay) = two_layers_missing_everything();
    let plain = replay
        .timed(Policy::Lru, Semantics::Fetch, &model, &tiers)
        .unwrap();
    assert!(close(plain.seconds, 2.0 * (4.0 + 2.0 + 2.0)), "{plain:?}");
    let ahead = replay.prefetched(Policy::Lru, &model, &tiers, 1.0).unwrap();
    // Only layer 0 waits for its copy.
    assert!(close(ahead.seconds, 2.0 * (1.0 + 3.0 + 3.0)), "{ahead:?}");
    assert!(close(ahead.transfer, plain.transfer), "{ahead:?}");
}

#[test]
fn prefetch_stalls_when_the_copy_outlasts_compute_and_wrong_guesses_cost() {
    // A layer computes 0.15 s; a copy takes 1 s.
    let (fast, slow) = (
        tier("fast", Some(10.0), None),
        tier("slow", Some(1.0), None),
    );
    let tiers = Tiers {
        fast: &fast,
        slow: &slow,
        link: None,
    };
    let (model, replay) = two_layers_missing_everything();
    let seconds = |accuracy| {
        replay
            .prefetched(Policy::Lru, &model, &tiers, accuracy)
            .unwrap()
    };
    let plain = replay
        .timed(Policy::Lru, Semantics::Fetch, &model, &tiers)
        .unwrap();
    assert!(close(plain.seconds, 2.0 * 2.3), "{plain:?}");
    // Layer 1 waits 0.85 s for its read ahead.
    assert!(
        close(seconds(1.0).seconds, 2.0 * 2.15),
        "{:?}",
        seconds(1.0)
    );
    // All guesses wrong: the read ahead and the demand read.
    let wrong = seconds(0.0);
    assert!(close(wrong.seconds, 2.0 * 3.15), "{wrong:?}");
    assert!(close(wrong.transfer, 6.0), "{wrong:?}");
    let mut last = wrong.seconds;
    for tenth in 1..=10 {
        let t = seconds(f64::from(tenth) / 10.0).seconds;
        assert!(t <= last, "{tenth}: {t} > {last}");
        last = t;
    }
    assert!(matches!(
        replay.prefetched(Policy::Lru, &model, &tiers, 1.5),
        Err(Error::Policy(_))
    ));
}

#[test]
fn prefetch_changes_nothing_with_one_layer() {
    let (fast, slow) = (
        tier("fast", Some(10.0), None),
        tier("slow", Some(1.0), Some(100.0)),
    );
    let tiers = Tiers {
        fast: &fast,
        slow: &slow,
        link: None,
    };
    let model = model(4, GB, GB);
    let replay = one_slot(&[0, 1, 0]);
    let plain = replay
        .timed(Policy::Lru, Semantics::Fetch, &model, &tiers)
        .unwrap();
    let ahead = replay.prefetched(Policy::Lru, &model, &tiers, 1.0).unwrap();
    assert!(close(ahead.seconds, plain.seconds), "{ahead:?} {plain:?}");
}
