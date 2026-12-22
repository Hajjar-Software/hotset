//! Serves requests from packs of synthetic models and checks every returned
//! byte against the pack file.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use hotset_hw::{Backend, CurvePoint, Source, Tier};
use hotset_model::ModelLayout;
use hotset_pack::{ALIGNMENT, Pack};
use hotset_runtime::{Config, Error, Runtime, Slots, footprint, slot_budget, staging_bytes};
use hotset_sim::{Cache, Policy, Semantics};
use hotset_synth::Moe;
use proptest::prelude::*;

const EXPERTS: u32 = 16;

fn write_pack(name: &str, alignment: u32) -> PathBuf {
    // Under target/, so direct reads hit a disk filesystem, not tmpfs.
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("hotset-runtime-{}-{name}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let model = dir.join("m.gguf");
    Moe {
        blocks: 3,
        experts: EXPERTS,
        embd: 128,
        ff: 64,
        ..Moe::default()
    }
    .gguf()
    .write(&model)
    .unwrap();
    let out = dir.join("m.hspack");
    hotset_pack::write(&model, &out, alignment).unwrap();
    out
}

/// One pack shared by every test that does not need its own.
fn pack() -> &'static Path {
    static PACK: OnceLock<PathBuf> = OnceLock::new();
    PACK.get_or_init(|| write_pack("shared", ALIGNMENT))
}

/// The bytes of expert `id` of MoE layer `layer` in the pack file.
fn expert<'f>(file: &'f [u8], pack: &Pack, layer: usize, id: u32) -> &'f [u8] {
    let l = &pack.layers[layer];
    let at = usize::try_from(l.experts[id as usize].offset).unwrap();
    &file[at..][..usize::try_from(l.expert_bytes()).unwrap()]
}

fn config(depth: usize) -> Config {
    Config {
        depth,
        ..Config::default()
    }
}

fn steps() -> impl Strategy<Value = Vec<(usize, Vec<u32>)>> {
    let ids: Vec<u32> = (0..EXPERTS).collect();
    proptest::collection::vec(
        (
            0usize..3,
            proptest::sample::subsequence(ids, 1..=6).prop_shuffle(),
        ),
        1..40,
    )
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn cache_returns_pack_bytes_and_counts_like_the_simulator(
        steps in steps(),
        slots in proptest::collection::vec(0usize..8, 3),
        policy in 0usize..3,
        backend in proptest::sample::select(Backend::usable(pack())),
        depth in 1usize..5,
    ) {
        let policy = [
            Policy::Lru,
            Policy::Lfu,
            Policy::DecayedLfu { half_life: 4.0, admit: 1.5 },
        ][policy];
        let file = fs::read(pack()).unwrap();
        let mut rt = Runtime::open(pack(), policy, &slots, Config {
            backend,
            depth,
            ..Config::default()
        }).unwrap();
        let index = rt.pack().clone();
        let mut sims: Vec<_> = slots
            .iter()
            .map(|&n| Cache::new(EXPERTS as usize, n, policy, Semantics::Fetch).unwrap())
            .collect();
        let mut misses = [0u64; 3];
        for (layer, ids) in &steps {
            let got = rt.request(*layer, ids).unwrap();
            prop_assert_eq!(got.len(), ids.len());
            for (bytes, &id) in got.iter().zip(ids) {
                prop_assert!(*bytes == expert(&file, &index, *layer, id), "layer {layer} expert {id}");
            }
            misses[*layer] += sims[*layer].step(ids).len() as u64;
        }
        for (l, s) in rt.stats().iter().enumerate() {
            let requests: usize = steps.iter().filter(|(x, _)| *x == l).map(|(_, ids)| ids.len()).sum();
            prop_assert_eq!(s.requests, requests as u64);
            prop_assert_eq!(s.misses, misses[l]);
            prop_assert_eq!(s.hits + s.misses, s.requests);
            let stride = rt.pack().layers[l].expert_bytes().next_multiple_of(u64::from(ALIGNMENT));
            prop_assert_eq!(s.bytes_read, s.misses * stride);
        }
    }
}

#[test]
fn pins_hit_and_other_experts_pass_through_staging() {
    for backend in Backend::usable(pack()) {
        pins_and_staging(backend);
    }
}

fn pins_and_staging(backend: Backend) {
    let file = fs::read(pack()).unwrap();
    let pins = [vec![3u16, 7], vec![], vec![0]];
    let config = Config {
        backend,
        depth: 4,
        ..Config::default()
    };
    let mut rt = Runtime::open(pack(), Policy::Static(&pins), &[2, 0, 4], config).unwrap();
    let index = rt.pack().clone();

    for (layer, ids) in [
        (0, vec![7, 3]),
        (0, vec![1, 3]),
        (0, vec![9, 3, 12, 1]),
        (1, vec![15, 0, 4]),
        (2, vec![0]),
        (0, vec![7, 1]),
    ] {
        let got = rt.request(layer, &ids).unwrap();
        for (bytes, &id) in got.iter().zip(&ids) {
            assert!(
                *bytes == expert(&file, &index, layer, id),
                "{backend}: layer {layer} expert {id}"
            );
        }
    }

    let counts: Vec<_> = rt.stats().iter().map(|s| (s.hits, s.misses)).collect();
    assert_eq!(counts, [(5, 5), (0, 3), (1, 0)]);
    let stride = index.layers[0].expert_bytes().next_multiple_of(4096);
    assert_eq!(rt.stats()[0].bytes_read, 5 * stride);
    assert!(rt.stats()[0].read_seconds > 0.0);
}

#[test]
fn staging_beyond_the_configured_units_is_released_when_the_next_request_starts() {
    let file = fs::read(pack()).unwrap();
    let pins = [vec![], vec![], vec![]];
    let config = Config {
        staging: 2,
        ..config(4)
    };
    let mut rt = Runtime::open(pack(), Policy::Static(&pins), &[0, 0, 0], config).unwrap();
    let index = rt.pack().clone();
    let unit = rt.slots(0).stride as u64;
    // A prompt batch stages six experts in layer 0; any next request
    // releases all but two, its own staging stays until then.
    for (layer, ids, resident) in [
        (0, vec![0, 1, 2, 3, 4, 5], 6),
        (1, vec![9], 2 + 1),
        (0, vec![4, 8], 2 + 1),
        (0, vec![1, 2, 3], 3 + 1),
        (1, vec![6], 2 + 1),
    ] {
        let got = rt.request(layer, &ids).unwrap();
        for (bytes, &id) in got.iter().zip(&ids) {
            assert!(*bytes == expert(&file, &index, layer, id), "expert {id}");
        }
        assert_eq!(rt.resident_bytes(), resident * unit, "after {ids:?}");
    }
}

#[test]
fn requests_name_the_bad_layer_or_expert() {
    let mut rt = Runtime::open(pack(), Policy::Lru, &[2, 2, 2], config(2)).unwrap();

    assert!(matches!(
        rt.request(3, &[0]),
        Err(Error::Layer {
            layer: 3,
            layers: 3
        })
    ));
    assert!(matches!(
        rt.request(1, &[2, EXPERTS]),
        Err(Error::Expert { layer: 1, expert, .. }) if expert == EXPERTS
    ));
    assert!(matches!(
        rt.request(1, &[5, 2, 5]),
        Err(Error::Repeated {
            layer: 1,
            expert: 5
        })
    ));
    // Refused requests change nothing.
    assert!(rt.stats().iter().all(|s| s.requests == 0));
    rt.request(1, &[5, 2]).unwrap();
    assert_eq!(rt.stats()[1].misses, 2);
}

#[test]
fn a_failed_read_refuses_every_later_request() {
    for backend in Backend::usable(pack()) {
        refuses_after_failed_read(backend);
    }
}

fn refuses_after_failed_read(backend: Backend) {
    let path = write_pack(&format!("truncated-{backend}"), ALIGNMENT);
    let config = Config {
        backend,
        depth: 2,
        ..Config::default()
    };
    let mut rt = Runtime::open(&path, Policy::Lru, &[2, 2, 2], config).unwrap();
    rt.request(0, &[1]).unwrap();
    let first = rt.pack().layers[0].experts[0].offset;
    fs::OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(first)
        .unwrap();

    assert!(matches!(rt.request(0, &[2, 3]), Err(Error::Read { .. })));
    // LRU admitted 2 and 3 into slots the failed read never filled.
    assert!(matches!(rt.request(0, &[1]), Err(Error::Poisoned)));
}

#[test]
fn open_refuses_what_it_cannot_serve() {
    let setup = |r: Result<Runtime, Error>, what: &str| match r {
        Err(e @ (Error::Setup(_) | Error::Policy(_))) => {
            assert!(e.to_string().contains(what), "{what}: {e}");
        }
        Err(e) => panic!("{what}: {e}"),
        Ok(_) => panic!("{what}: opened"),
    };
    setup(
        Runtime::open(pack(), Policy::Lru, &[1, 1], config(1)),
        "2 slot counts for a pack of 3",
    );
    setup(
        Runtime::open(pack(), Policy::Min, &[1, 1, 1], config(1)),
        "MIN",
    );
    let pins = [vec![1u16, 2], vec![], vec![]];
    setup(
        Runtime::open(pack(), Policy::Static(&pins), &[1, 1, 1], config(1)),
        "layer 0 pins 2 experts into 1 slots",
    );
    setup(
        Runtime::open(pack(), Policy::Static(&pins[..2]), &[2, 1, 1], config(1)),
        "pins for 2 layers",
    );
    let small = write_pack("small-alignment", 512);
    setup(
        Runtime::open(&small, Policy::Lru, &[1, 1, 1], config(1)),
        "--alignment 4096",
    );
}

#[test]
fn returned_experts_start_at_distinct_slots() {
    let mut rt = Runtime::open(pack(), Policy::Lru, &[2, 2, 2], config(4)).unwrap();
    let Slots {
        base,
        stride,
        count,
    } = rt.slots(1);
    assert_eq!(stride % ALIGNMENT as usize, 0);
    for ids in [[5, 0, 11], [0, 7, 11]] {
        let mut slots: Vec<usize> = rt
            .request(1, &ids)
            .unwrap()
            .iter()
            .map(|bytes| {
                let offset = bytes.as_ptr() as usize - base as usize;
                assert_eq!(offset % stride, 0);
                offset / stride
            })
            .collect();
        slots.sort_unstable();
        slots.dedup();
        assert_eq!(slots.len(), 3);
        assert!(slots.iter().all(|&s| s < count));
    }
}

#[test]
fn fastest_picks_the_quickest_usable_backend_with_a_curve() {
    let usable = Backend::usable(pack());
    let curve = usable
        .iter()
        .enumerate()
        .map(|(i, &backend)| CurvePoint {
            block: 1 << 20,
            qd: 16,
            gbps: 1.0 + i as f64,
            backend,
        })
        .collect();
    let tier = Tier {
        name: "disk".into(),
        capacity_bytes: 1 << 40,
        read_gbps: None,
        compute_gbps: None,
        curve,
        latency_us: None,
        source: Source::User,
    };
    let picked = Config::fastest(&tier, pack(), 1 << 20, 8);
    assert_eq!(picked.backend, *usable.last().unwrap());
    assert_eq!(picked.depth, 8);

    let bare = Tier {
        curve: Vec::new(),
        ..tier
    };
    assert_eq!(
        Config::fastest(&bare, pack(), 1 << 20, 8).backend,
        Backend::Threads
    );
}

/// A request, preceded by an optional read ahead of some layer.
type Step = (usize, Vec<u32>, Option<(usize, Vec<u32>)>);

/// Requests as in [`steps`], each preceded by an optional read ahead.
fn steps_with_reads_ahead() -> impl Strategy<Value = Vec<Step>> {
    let ids: Vec<u32> = (0..EXPERTS).collect();
    let guess = (0usize..3, proptest::sample::subsequence(ids.clone(), 0..=6));
    proptest::collection::vec(
        (
            0usize..3,
            proptest::sample::subsequence(ids, 1..=6).prop_shuffle(),
            proptest::option::of(guess),
        ),
        1..40,
    )
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn reads_ahead_change_no_byte_and_no_hit(
        steps in steps_with_reads_ahead(),
        slots in proptest::collection::vec(0usize..8, 3),
        pinned in any::<bool>(),
        backend in proptest::sample::select(Backend::usable(pack())),
    ) {
        let file = fs::read(pack()).unwrap();
        let pins: Vec<Vec<u16>> = slots.iter().map(|&n| (0..u16::try_from(n).unwrap()).collect()).collect();
        let policy = if pinned { Policy::Static(&pins) } else { Policy::Lru };
        let config = Config { backend, depth: 3, staging: 4 };
        let mut rt = Runtime::open(pack(), policy, &slots, config).unwrap();
        let mut plain = Runtime::open(pack(), policy, &slots, config).unwrap();
        let index = rt.pack().clone();
        for (layer, ids, guess) in &steps {
            if let Some((l, guess)) = guess {
                rt.prefetch(*l, guess).unwrap();
            }
            let got = rt.request(*layer, ids).unwrap();
            for (bytes, &id) in got.iter().zip(ids) {
                prop_assert!(*bytes == expert(&file, &index, *layer, id), "layer {layer} expert {id}");
            }
            plain.request(*layer, ids).unwrap();
        }
        for (l, (s, p)) in rt.stats().iter().zip(plain.stats()).enumerate() {
            prop_assert_eq!((s.requests, s.hits, s.misses), (p.requests, p.hits, p.misses));
            prop_assert!(s.read_ahead_used <= s.read_ahead.min(s.misses));
            let stride = index.layers[l].expert_bytes().next_multiple_of(u64::from(ALIGNMENT));
            prop_assert_eq!(s.bytes_read, p.bytes_read + (s.read_ahead - s.read_ahead_used) * stride);
        }
    }
}

#[test]
fn a_read_ahead_for_the_layer_just_served_leaves_its_slices_be() {
    let file = fs::read(pack()).unwrap();
    let config = Config {
        staging: 2,
        ..config(4)
    };
    let mut rt = Runtime::open(pack(), Policy::Lru, &[1, 1, 1], config).unwrap();
    let index = rt.pack().clone();
    let held: Vec<(*const u8, usize)> = rt
        .request(1, &[4, 5])
        .unwrap()
        .iter()
        .map(|b| (b.as_ptr(), b.len()))
        .collect();
    // One of the two kept units stages an expert just served.
    rt.prefetch(1, &[6, 7]).unwrap();
    // An empty prefetch waits for the batch in flight without a request.
    rt.prefetch(0, &[]).unwrap();
    for (&(ptr, len), id) in held.iter().zip([4, 5]) {
        // SAFETY: units stay committed until the next request.
        let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
        assert!(bytes == expert(&file, &index, 1, id), "expert {id}");
    }
    assert_eq!(rt.stats()[1].read_ahead, 1);
}

#[test]
fn footprint_counts_the_slots_and_staging_open_model_commits() {
    let model = ModelLayout::open(&pack().with_file_name("m.gguf")).unwrap();
    let slots = [2, 1, 5];
    let (slot_bytes, staging) = footprint(&model, pack(), &slots).unwrap();
    let rt = Runtime::open_model(&model, pack(), Policy::Lru, &slots, Backend::Threads, 1).unwrap();
    assert_eq!(slot_bytes, rt.resident_bytes());
    // The kept units of every layer and the rest of one layer's experts.
    let kept = rt.kept_bytes() - rt.resident_bytes();
    let rest = u64::from(EXPERTS - model.moe_layers[0].top_k) * rt.slots(0).stride as u64;
    assert!(kept > 0);
    assert_eq!(staging, kept + rest);
    let short = footprint(&model, pack(), &[1, 1]).unwrap_err();
    assert!(short.to_string().contains("rewrite the pack"), "{short}");
}

#[test]
fn footprint_counts_the_staging_of_a_batch_that_routes_to_every_expert() {
    // A prompt, or a drafted run being verified, routes its tokens to up to
    // every expert of a layer; without slots each one is staged.
    let model = ModelLayout::open(&pack().with_file_name("m.gguf")).unwrap();
    let (_, staging) = footprint(&model, pack(), &[0, 0, 0]).unwrap();
    let pins = [vec![], vec![], vec![]];
    let mut rt = Runtime::open_model(
        &model,
        pack(),
        Policy::Static(&pins),
        &[0, 0, 0],
        Backend::Threads,
        1,
    )
    .unwrap();
    let every: Vec<u32> = (0..EXPERTS).collect();
    let mut peak = 0;
    for layer in [0, 1, 2, 0, 1, 2] {
        rt.request(layer, &every).unwrap();
        peak = peak.max(rt.resident_bytes());
    }
    assert_eq!(peak, staging);
}

#[test]
fn auto_sizes_staging_and_slots_as_open_model_commits_them() {
    let model = ModelLayout::open(&pack().with_file_name("m.gguf")).unwrap();
    let (_, staging) = footprint(&model, pack(), &[0, 0, 0]).unwrap();
    assert_eq!(staging_bytes(&model), staging);
    // The synthetic experts are smaller than a page, so padding is large.
    let expert = model.moe_layers[0].expert_bytes();
    for spare in [0, 1 << 16, 10 << 16, 1 << 20] {
        let budget = slot_budget(&model, spare);
        let slots = usize::try_from(budget / expert).unwrap();
        // However the planner spreads the slots, they fit; one more does not.
        for spread in [
            [slots, 0, 0],
            [slots / 3, slots / 3, slots - 2 * (slots / 3)],
        ] {
            assert!(
                footprint(&model, pack(), &spread).unwrap().0 <= spare,
                "{spare} {spread:?}"
            );
        }
        assert!(footprint(&model, pack(), &[slots + 1, 0, 0]).unwrap().0 > spare);
    }
}

#[test]
fn a_read_ahead_is_used_once_and_goes_to_kept_staging_units() {
    let file = fs::read(pack()).unwrap();
    let config = Config {
        staging: 2,
        ..config(4)
    };
    let mut rt = Runtime::open(pack(), Policy::Lru, &[1, 1, 1], config).unwrap();
    let index = rt.pack().clone();
    let unit = rt.slots(0).stride as u64;
    let slots = 3 * unit;
    assert_eq!(rt.resident_bytes(), slots);
    assert_eq!(rt.kept_bytes(), slots + 3 * 2 * unit);
    rt.request(0, &[5]).unwrap();
    // Two of three guesses fit the kept units; 9 is resident in no layer 1
    // slot yet.
    rt.prefetch(1, &[9, 4, 2]).unwrap();
    assert_eq!(rt.resident_bytes(), slots + 2 * unit);
    let got = rt.request(1, &[4]).unwrap();
    assert!(got[0] == expert(&file, &index, 1, 4));
    let s = rt.stats()[1];
    assert_eq!((s.misses, s.read_ahead, s.read_ahead_used), (1, 2, 1));
    // 4 took the slot; the slot's old unit and 9's unit stay kept, so
    // decode steps neither commit nor release memory.
    rt.request(2, &[0]).unwrap();
    assert_eq!(rt.resident_bytes(), slots + 2 * unit);
    let got = rt.request(1, &[4, 9]).unwrap();
    assert!(got[0] == expert(&file, &index, 1, 4) && got[1] == expert(&file, &index, 1, 9));
    let s = rt.stats()[1];
    assert_eq!((s.hits, s.misses, s.read_ahead_used), (1, 2, 1));
}

#[test]
fn a_read_ahead_beyond_the_pack_is_lost_without_poisoning() {
    let file = fs::read(pack()).unwrap();
    let mut rt = Runtime::open(pack(), Policy::Lru, &[1, 1, 1], config(2)).unwrap();
    let index = rt.pack().clone();
    assert!(matches!(
        rt.prefetch(0, &[EXPERTS]),
        Err(Error::Expert { .. })
    ));
    assert!(matches!(rt.prefetch(3, &[0]), Err(Error::Layer { .. })));
    rt.prefetch(0, &[3]).unwrap();
    let got = rt.request(0, &[3]).unwrap();
    assert!(got[0] == expert(&file, &index, 0, 3));
}
