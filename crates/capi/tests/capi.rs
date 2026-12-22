//! Drives the C ABI on a synthetic model the way an engine would: map the
//! expert tensors, route, compute on the slots, write the trace.

use std::ffi::{CStr, CString};
use std::fs;
use std::path::{Path, PathBuf};
use std::ptr;

use hotset_capi::{
    Session, Stats, Tensor, hotset_check, hotset_close, hotset_find_tensor, hotset_last_error,
    hotset_open, hotset_prefetch, hotset_read_stats, hotset_route, hotset_trace_write,
    hotset_warning,
};
use hotset_hw::{Profile, Source, System, Tier};
use hotset_model::ModelLayout;
use hotset_pack::{ALIGNMENT, Pack};
use hotset_plan::{Baseline, Cache, Fitness, Plan, Planner, Score, Traces};
use hotset_sim::Semantics;
use hotset_synth::Moe;
use hotset_trace::{Phase, hst};

const TOP_K: usize = 2;

struct Files {
    model: PathBuf,
    pack: PathBuf,
    dir: PathBuf,
}

/// A model whose first block is dense, so blocks and MoE layers differ.
fn files(name: &str) -> Files {
    // Under target/, so direct reads hit a disk filesystem, not tmpfs.
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("hotset-capi-{}-{name}", std::process::id()));
    // A container reuses process ids, and the pack write refuses the empty
    // pack an earlier run of the poisoned test left.
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let model = dir.join("m.gguf");
    Moe {
        blocks: 3,
        dense_leading: 1,
        experts: 16,
        top_k: 2,
        embd: 128,
        ..Moe::default()
    }
    .gguf()
    .write(&model)
    .unwrap();
    let pack = dir.join("m.hspack");
    hotset_pack::write(&model, &pack, ALIGNMENT).unwrap();
    Files { model, pack, dir }
}

fn score() -> Score {
    Score {
        tokens_per_second: 1.0,
        hit_rate: 0.0,
        of_bound: 0.0,
        band: None,
    }
}

/// A plan file: a decayed-LFU cache with `slots` per layer, or pins.
fn plan(f: &Files, cache: Option<Vec<u32>>, pinned: Vec<(u32, u16)>) -> PathBuf {
    let model = ModelLayout::open(&f.model).unwrap();
    let plan = Plan {
        format: 1,
        generation: 0,
        parent: None,
        planner: Planner::Greedy,
        model: model.fingerprint.to_string(),
        hardware: "test".into(),
        fast: "vram".into(),
        slow: "ram".into(),
        budget: u64::MAX,
        semantics: Semantics::Fetch,
        traces: Traces {
            train: "test".into(),
            holdout: None,
        },
        pinned,
        cache: cache.map(|slots| Cache {
            half_life: 4.0,
            admit: 1.0,
            slots,
        }),
        fitness: Fitness {
            train: score(),
            holdout: None,
            baseline: Baseline {
                n_cpu_moe: 0,
                train: score(),
                holdout: None,
            },
        },
    };
    let path = f.dir.join("plan.json");
    fs::write(&path, serde_json::to_string(&plan).unwrap()).unwrap();
    path
}

fn c(p: &Path) -> CString {
    CString::new(p.to_str().unwrap()).unwrap()
}

fn last_error() -> String {
    // SAFETY: the library keeps the message alive until the next failure.
    unsafe { CStr::from_ptr(hotset_last_error()) }
        .to_string_lossy()
        .into_owned()
}

/// A handle, or NULL with the reason in `last_error`.
fn try_open(model: &Path, pack: &Path, plan: &Path, hw: Option<&Path>) -> *mut Session {
    let (model, pack, plan) = (c(model), c(pack), c(plan));
    let hw = hw.map(c);
    let hw = hw.as_ref().map_or(ptr::null(), |p| p.as_ptr());
    // SAFETY: NUL-terminated paths, or NULL for the profile.
    unsafe { hotset_open(model.as_ptr(), pack.as_ptr(), plan.as_ptr(), hw, 2, 0) }
}

fn open(f: &Files, plan: &Path) -> *mut Session {
    let h = try_open(&f.model, &f.pack, plan, None);
    assert!(!h.is_null(), "{}", last_error());
    h
}

fn tensor(h: *mut Session, name: &str) -> Option<Tensor> {
    let name = CString::new(name).unwrap();
    let mut out = std::mem::MaybeUninit::<Tensor>::uninit();
    // SAFETY: an open handle, a NUL-terminated name and room for the tensor.
    match unsafe { hotset_find_tensor(h, name.as_ptr(), out.as_mut_ptr()) } {
        // SAFETY: 1 means the library wrote `out`.
        1 => Some(unsafe { out.assume_init() }),
        0 => None,
        _ => panic!("{}", last_error()),
    }
}

fn route(h: *mut Session, block: u32, ids: &[i32]) -> Result<Vec<i32>, String> {
    let mut slots = vec![-1; ids.len()];
    // SAFETY: an open handle and buffers of `ids.len()` values.
    let rc = unsafe {
        hotset_route(
            h,
            block,
            ids.as_ptr(),
            TOP_K,
            ids.len() / TOP_K,
            slots.as_mut_ptr(),
        )
    };
    if rc == 0 {
        Ok(slots)
    } else {
        Err(last_error())
    }
}

fn prefetch(h: *mut Session, block: u32, ids: &[i32]) -> Result<(), String> {
    // SAFETY: an open handle and `ids.len()` readable values.
    match unsafe { hotset_prefetch(h, block, ids.as_ptr(), ids.len()) } {
        0 => Ok(()),
        _ => Err(last_error()),
    }
}

fn stats(h: *mut Session) -> Stats {
    let mut out = Stats::default();
    // SAFETY: an open handle and room for the stats.
    assert_eq!(unsafe { hotset_read_stats(h, &mut out) }, 0);
    out
}

/// Checks that each routed id's slot holds that expert's bytes of every
/// projection, as an engine computing on the slots would read them.
fn assert_slots_hold_experts(f: &Files, h: *mut Session, block: u32, ids: &[i32], slots: &[i32]) {
    let pack = Pack::open(&f.pack).unwrap();
    let file = fs::read(&f.pack).unwrap();
    let layer = pack.layers.iter().find(|l| l.block == block).unwrap();
    for part in &layer.parts {
        let name = format!("blk.{block}.ffn_{}_exps.weight", part.kind);
        let t = tensor(h, &name).unwrap();
        assert_eq!(t.bytes, part.len);
        let len = usize::try_from(part.len).unwrap();
        for (&id, &slot) in ids.iter().zip(slots) {
            let slot = usize::try_from(slot).unwrap();
            assert!(slot < t.slots);
            // SAFETY: a routed slot holds `len` bytes of this projection
            // until the next route call.
            let served = unsafe { std::slice::from_raw_parts(t.data.add(slot * t.stride), len) };
            let at =
                usize::try_from(layer.experts[usize::try_from(id).unwrap()].offset + part.offset)
                    .unwrap();
            assert!(served == &file[at..at + len], "block {block} expert {id}");
        }
    }
}

#[test]
fn routed_slots_hold_the_pack_bytes_of_their_experts() {
    let f = files("route");
    let h = open(&f, &plan(&f, Some(vec![2, 3]), Vec::new()));
    // SAFETY: an open handle. Its slots, the synthetic model's dense weights
    // and 1 GiB of engine headroom fit on any test machine.
    assert!(unsafe { hotset_warning(h) }.is_null());
    // Tokens share experts, so the distinct union is smaller than the ids.
    let batches: [(u32, &[i32]); 5] = [
        (1, &[3, 5, 5, 9, 9, 3]),
        (2, &[0, 15]),
        (1, &[5, 3]),
        (2, &[7, 8, 15, 1]),
        (1, &[12, 3, 3, 12]),
    ];
    for (block, ids) in batches {
        let slots = route(h, block, ids).unwrap();
        for (i, j) in (0..ids.len()).flat_map(|i| (0..ids.len()).map(move |j| (i, j))) {
            assert_eq!(
                ids[i] == ids[j],
                slots[i] == slots[j],
                "{ids:?} -> {slots:?}"
            );
        }
        assert_slots_hold_experts(&f, h, block, ids, &slots);
    }
    let s = stats(h);
    assert_eq!(s.requests, 3 + 2 + 2 + 4 + 2);
    assert_eq!(s.hits + s.misses, s.requests);
    assert!(s.hits > 0 && s.misses > 0);
    // SAFETY: opened above, closed once.
    unsafe { hotset_close(h) };
}

#[test]
fn experts_read_ahead_serve_the_next_route_and_keep_earlier_slots() {
    let f = files("prefetch");
    let h = open(&f, &plan(&f, Some(vec![2, 3]), Vec::new()));
    let slots = route(h, 1, &[3, 5]).unwrap();
    prefetch(h, 2, &[9, 9, 4]).unwrap();
    assert_slots_hold_experts(&f, h, 1, &[3, 5], &slots);
    let slots = route(h, 2, &[4, 9]).unwrap();
    assert_slots_hold_experts(&f, h, 2, &[4, 9], &slots);
    let s = stats(h);
    assert_eq!((s.misses, s.read_ahead, s.read_ahead_used), (4, 2, 2));

    // A read ahead for the block just routed leaves its staged experts be.
    let ids = [0, 1, 2, 3, 5, 6];
    let slots = route(h, 2, &ids).unwrap();
    prefetch(h, 2, &[10, 11, 12]).unwrap();
    assert_slots_hold_experts(&f, h, 2, &ids, &slots);
    let s = stats(h);
    assert_eq!(
        (s.misses, s.read_ahead),
        (10, 2),
        "every kept unit is staged"
    );

    assert!(
        prefetch(h, 0, &[1])
            .unwrap_err()
            .contains("no routed experts")
    );
    assert!(prefetch(h, 2, &[16]).unwrap_err().contains("no expert 16"));
    // Neither refusal poisons the handle.
    route(h, 2, &[4, 9]).unwrap();
    // SAFETY: opened above, closed once.
    unsafe { hotset_close(h) };
}

#[test]
fn a_failed_read_fails_later_routes_with_its_cause() {
    let f = files("poisoned");
    let h = open(&f, &plan(&f, Some(vec![2, 3]), Vec::new()));
    fs::OpenOptions::new()
        .write(true)
        .open(&f.pack)
        .unwrap()
        .set_len(0)
        .unwrap();

    assert!(route(h, 1, &[3, 5]).is_err());

    let later = route(h, 2, &[4, 9]).unwrap_err();
    assert!(later.contains("an earlier read failed"), "{later}");
    // SAFETY: opened above, closed once.
    unsafe { hotset_close(h) };
}

#[test]
fn pins_are_served_without_reads() {
    let f = files("pins");
    let h = open(&f, &plan(&f, None, vec![(1, 4), (1, 6), (2, 0)]));
    let slots = route(h, 1, &[6, 4]).unwrap();
    assert_slots_hold_experts(&f, h, 1, &[6, 4], &slots);
    assert_eq!(
        (stats(h).hits, stats(h).misses, stats(h).bytes_read),
        (2, 0, 0)
    );
    let slots = route(h, 2, &[0, 9]).unwrap();
    assert_slots_hold_experts(&f, h, 2, &[0, 9], &slots);
    assert_eq!((stats(h).hits, stats(h).misses), (3, 1));
    // SAFETY: opened above, closed once.
    unsafe { hotset_close(h) };
}

#[test]
fn a_plan_scored_for_another_engine_opens_with_a_warning() {
    let f = files("bypass");
    let path = plan(&f, Some(vec![2, 3]), Vec::new());
    let mut bypass: Plan = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
    bypass.semantics = Semantics::Bypass;
    fs::write(&path, serde_json::to_string(&bypass).unwrap()).unwrap();
    let checked = check(&f, &path).unwrap().expect("a bypass plan warns");
    assert!(checked.contains("--semantics fetch"), "{checked}");
    let h = open(&f, &path);
    // SAFETY: an open handle; the text lives as long as it.
    let warning = unsafe { CStr::from_ptr(hotset_warning(h)) }.to_string_lossy();
    assert_eq!(warning, checked);
    // SAFETY: the handle is open and closed once.
    unsafe { hotset_close(h) };
}

#[test]
fn a_check_finds_nothing_for_a_plan_that_fits_and_names_a_missing_plan() {
    let f = files("check");
    // The synthetic model's slots and 1 GiB of headroom fit on any test machine.
    assert_eq!(
        check(&f, &plan(&f, Some(vec![2, 3]), Vec::new())).unwrap(),
        None
    );
    let err = check(&f, &f.dir.join("missing.json")).unwrap_err();
    assert!(err.contains("missing.json"), "{err}");
}

/// What `hotset_check` reports for the plan at `plan`, or the last error.
fn check(f: &Files, plan: &Path) -> Result<Option<String>, String> {
    let c = |p: &Path| CString::new(p.to_str().unwrap()).unwrap();
    let (model, pack, plan) = (c(&f.model), c(&f.pack), c(plan));
    let mut warning = ptr::null();
    // SAFETY: NUL-terminated paths and a writable pointer for the call.
    let status = unsafe {
        hotset_check(
            model.as_ptr(),
            pack.as_ptr(),
            plan.as_ptr(),
            0,
            0,
            &raw mut warning,
        )
    };
    if status != 0 {
        return Err(last_error());
    }
    Ok((!warning.is_null()).then(|| {
        // SAFETY: non-NULL text valid until the next check on this thread.
        unsafe { CStr::from_ptr(warning) }
            .to_string_lossy()
            .into_owned()
    }))
}

#[test]
fn the_trace_keeps_batches_every_layer_routed_in_full() {
    let f = files("trace");
    let h = open(&f, &plan(&f, Some(vec![2, 2]), Vec::new()));
    // A prompt batch whose last layer saw only the output token, then two
    // decode steps.
    route(h, 1, &[0, 1, 2, 3, 4, 5]).unwrap();
    route(h, 2, &[6, 7]).unwrap();
    route(h, 1, &[1, 2]).unwrap();
    route(h, 2, &[3, 4]).unwrap();
    route(h, 1, &[5, 6]).unwrap();
    route(h, 2, &[7, 8]).unwrap();
    let out = c(&f.dir.join("run.hst"));
    // SAFETY: an open handle and a NUL-terminated path.
    let rc = unsafe { hotset_trace_write(h, out.as_ptr()) };
    assert_eq!(rc, 0, "{}", last_error());
    let s = stats(h);
    assert_eq!((s.tokens_recorded, s.ubatches_skipped), (2, 1));

    let trace = hst::read(&f.dir.join("run.hst")).unwrap();
    trace
        .check_model(&ModelLayout::open(&f.model).unwrap())
        .unwrap();
    // The skipped prompt batch still took positions 0 to 2.
    assert_eq!(trace.tokens.pos, [3, 4]);
    assert_eq!(trace.tokens.phase, [Phase::Decode, Phase::Decode]);
    assert_eq!(trace.tokens.ubatch, [1, 2]);
    assert_eq!(trace.experts(0, 0), [1, 2]);
    assert_eq!(trace.experts(1, 1), [7, 8]);
    // SAFETY: opened above, closed once.
    unsafe { hotset_close(h) };
}

#[test]
fn a_long_running_trace_keeps_only_the_newest_tokens() {
    let f = files("trace-bound");
    let h = open(&f, &plan(&f, Some(vec![2, 2]), Vec::new()));
    // The recorder drops the older half once it holds 65536 tokens.
    for _ in 0..65536 + 3 {
        route(h, 1, &[1, 2]).unwrap();
        route(h, 2, &[3, 4]).unwrap();
    }
    let out = c(&f.dir.join("run.hst"));
    // SAFETY: an open handle and a NUL-terminated path.
    let rc = unsafe { hotset_trace_write(h, out.as_ptr()) };
    assert_eq!(rc, 0, "{}", last_error());
    assert_eq!(stats(h).tokens_recorded, 32768 + 3);
    let trace = hst::read(&f.dir.join("run.hst")).unwrap();
    assert_eq!(trace.tokens.pos.first(), Some(&32768));
    assert_eq!(trace.tokens.pos.last(), Some(&(65536 + 2)));
    assert_eq!(trace.experts(1, 0), [3, 4]);
    // SAFETY: opened above, closed once.
    unsafe { hotset_close(h) };
}

#[test]
fn a_pack_of_another_model_is_refused() {
    let f = files("mismatch");
    let other = f.dir.join("other.gguf");
    Moe {
        blocks: 3,
        dense_leading: 1,
        experts: 8,
        top_k: 2,
        embd: 128,
        ..Moe::default()
    }
    .gguf()
    .write(&other)
    .unwrap();
    let other_pack = f.dir.join("other.hspack");
    hotset_pack::write(&other, &other_pack, ALIGNMENT).unwrap();
    let plan = plan(&f, None, vec![(1, 0)]);
    assert!(try_open(&f.model, &other_pack, &plan, None).is_null());
    assert!(last_error().contains("another model"), "{}", last_error());

    assert!(try_open(&other, &other_pack, &plan, None).is_null());
    let error = last_error();
    assert!(
        error.contains("was made for model") && error.contains(&*plan.to_string_lossy()),
        "{error}"
    );
}

#[test]
fn a_profile_must_describe_the_disk_the_pack_lives_on() {
    let f = files("profile");
    let plan = plan(&f, Some(vec![1, 1]), Vec::new());
    let tier = |name: &str| Tier {
        name: name.into(),
        capacity_bytes: 1 << 40,
        read_gbps: Some(5.0),
        compute_gbps: None,
        curve: Vec::new(),
        latency_us: None,
        source: Source::User,
    };
    let hw = f.dir.join("hw.toml");
    let write = |tiers| {
        Profile {
            tiers,
            links: Vec::new(),
            system: System {
                unified_memory: false,
                cpu_isa: Vec::new(),
                cores: 1,
            },
            calibrations: Vec::new(),
        }
        .save(&hw)
        .unwrap();
    };

    // The plan's tiers are vram and ram; reads come from the ssd tier.
    write(vec![tier("vram"), tier("ram")]);
    assert!(try_open(&f.model, &f.pack, &plan, Some(&hw)).is_null());
    assert!(last_error().contains("`ssd`"), "{}", last_error());

    write(vec![tier("ram"), tier("ssd")]);
    let h = try_open(&f.model, &f.pack, &plan, Some(&hw));
    assert!(!h.is_null(), "{}", last_error());
    let slots = route(h, 1, &[2, 5]).unwrap();
    assert_slots_hold_experts(&f, h, 1, &[2, 5], &slots);
    // SAFETY: opened above, closed once.
    unsafe { hotset_close(h) };
}

#[test]
fn bad_input_fails_with_a_message_instead_of_unwinding() {
    let f = files("errors");
    let missing = c(&f.dir.join("missing.json"));
    let (model, pack) = (c(&f.model), c(&f.pack));
    // SAFETY: NUL-terminated paths.
    let h = unsafe {
        hotset_open(
            model.as_ptr(),
            pack.as_ptr(),
            missing.as_ptr(),
            ptr::null(),
            0,
            0,
        )
    };
    assert!(h.is_null());
    assert!(last_error().contains("missing.json"), "{}", last_error());

    let h = open(&f, &plan(&f, Some(vec![1, 1]), Vec::new()));
    assert!(tensor(h, "blk.0.ffn_gate_exps.weight").is_none());
    assert!(tensor(h, "blk.1.attn_q.weight").is_none());
    assert!(route(h, 0, &[0, 1]).unwrap_err().contains("block 0"));
    assert!(route(h, 1, &[0, 16]).unwrap_err().contains("expert 16"));
    assert!(route(h, 1, &[0, -1]).unwrap_err().contains("expert -1"));
    // SAFETY: opened above, closed once; NULL is ignored.
    unsafe {
        assert!(hotset_warning(ptr::null()).is_null());
        hotset_close(h);
        hotset_close(ptr::null_mut());
    }
}
