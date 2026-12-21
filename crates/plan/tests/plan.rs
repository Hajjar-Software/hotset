//! Planners against hand-picked placements and exhaustive search, and the
//! exporters against the strings llama.cpp expects.

use hotset_hw::{Backend, Calibration, CurvePoint, Profile, Source, System, Tier};
use hotset_model::{ExpertPart, Fingerprint, GgmlType, ModelLayout, MoeLayer, PartKind};
use hotset_plan::{
    Cache, Error, Evolution, Inputs, Outcome, Plan, Planner, Traces, evolve, llama_cpp, pin_list,
    plan,
};
use hotset_sim::{Policy, Pool, Replay, Scope, Semantics, Tiers};
use hotset_trace::{LayerMeta, Meta, Phase, Provenance, Tokens, Trace};
use proptest::prelude::*;

const GB: u64 = 1_000_000_000;

/// MoE layers `(block, n_experts, expert_bytes)` after one dense block.
fn model(layers: &[(u32, u32, u64)]) -> ModelLayout {
    ModelLayout {
        arch: "test".into(),
        n_blocks: layers.iter().map(|l| l.0 + 1).max().unwrap_or(1),
        moe_layers: layers
            .iter()
            .map(|&(block, n_experts, bytes)| MoeLayer {
                block,
                n_experts,
                top_k: 1,
                parts: vec![ExpertPart {
                    kind: PartKind::Gate,
                    file: 0,
                    tensor_offset: 0,
                    expert_stride: bytes,
                    dtype: GgmlType(0),
                    size_derived: false,
                }],
            })
            .collect(),
        dense_blocks: vec![0],
        mtp_blocks: Vec::new(),
        mtp_bytes: 0,
        dense_bytes: GB,
        dense_read_bytes: GB,
        kv_bytes_per_token: None,
        state_bytes: None,
        fingerprint: Fingerprint([7; 32]),
    }
}

/// One decode token per step; `steps[t][l]` are layer `l`'s experts.
fn trace(model: &ModelLayout, steps: &[Vec<Vec<u16>>]) -> Trace {
    let mut tokens = Tokens::new(model.moe_layers.len());
    for (t, ids) in (0u32..).zip(steps) {
        tokens.push(0, t, Phase::Decode, t, ids.iter().map(Vec::as_slice));
    }
    Trace {
        meta: Meta {
            fingerprint: None,
            arch: None,
            layers: model
                .moe_layers
                .iter()
                .map(|l| LayerMeta {
                    block: l.block,
                    experts: l.n_experts,
                    top_k: 1,
                })
                .collect(),
            provenance: Provenance::TeacherForced,
            source: "test".into(),
            engine: None,
            sampler: None,
            prompt_set_hash: None,
            created_unix: None,
            sequences: vec![Default::default()],
        },
        tokens,
    }
}

fn tier(name: &str, gbps: f64) -> Tier {
    Tier {
        name: name.into(),
        capacity_bytes: 1 << 50,
        read_gbps: Some(gbps),
        compute_gbps: None,
        curve: Vec::new(),
        latency_us: None,
        source: Source::User,
    }
}

fn profile(calibrations: &[(f64, f64)]) -> Profile {
    Profile {
        tiers: vec![tier("vram", 100.0), tier("ram", 10.0)],
        links: Vec::new(),
        system: System {
            unified_memory: false,
            cpu_isa: Vec::new(),
            cores: 1,
        },
        calibrations: calibrations
            .iter()
            .map(|&(predicted_tps, measured_tps)| Calibration {
                predicted_tps,
                measured_tps,
                note: "test".into(),
            })
            .collect(),
    }
}

fn inputs<'a>(
    model: &'a ModelLayout,
    profile: &'a Profile,
    budget: u64,
    train: &'a Trace,
    holdout: Option<&'a Trace>,
) -> Inputs<'a> {
    Inputs {
        model,
        profile,
        tiers: Tiers {
            fast: &profile.tiers[0],
            slow: &profile.tiers[1],
            link: None,
        },
        budget,
        semantics: Semantics::Bypass,
        train,
        holdout,
    }
}

fn traces(holdout: bool) -> Traces {
    Traces {
        train: "train".into(),
        holdout: holdout.then(|| "holdout".into()),
    }
}

fn make(
    planner: Planner,
    model: &ModelLayout,
    profile: &Profile,
    budget: u64,
    train: &Trace,
    holdout: Option<&Trace>,
) -> Result<Plan, Error> {
    let inputs = inputs(model, profile, budget, train, holdout);
    plan(planner, &inputs, traces(holdout.is_some()))
}

/// Two layers of four 1 GB experts; requests per layer: [3, 1, 0, 2] and
/// [0, 3, 3, 0].
fn two_layers() -> (ModelLayout, Trace) {
    let model = model(&[(1, 4, GB), (2, 4, GB)]);
    let steps =
        [[0, 1], [0, 2], [3, 1], [0, 2], [1, 1], [3, 2]].map(|s| s.map(|e| vec![e]).to_vec());
    let trace = trace(&model, &steps);
    (model, trace)
}

#[test]
fn greedy_pins_the_most_requested_experts_that_fit() {
    let (model, trace) = two_layers();
    let profile = profile(&[]);
    let plan = make(Planner::Greedy, &model, &profile, 3 * GB, &trace, None).unwrap();
    // Three experts tie at 3 requests; ties go to the lower layer and id.
    assert_eq!(plan.pinned, vec![(1, 0), (2, 1), (2, 2)]);
    let two = make(Planner::Greedy, &model, &profile, 2 * GB, &trace, None).unwrap();
    assert_eq!(two.pinned, vec![(1, 0), (2, 1)]);
    let all = make(Planner::Greedy, &model, &profile, 100 * GB, &trace, None).unwrap();
    // Never requested experts are not pinned even with room to spare.
    assert_eq!(all.pinned, vec![(1, 0), (1, 1), (1, 3), (2, 1), (2, 2)]);
}

#[test]
fn layers_pins_whole_layers_with_the_most_requested_bytes() {
    let (model, trace) = two_layers();
    let profile = profile(&[]);
    let plan = make(Planner::Layers, &model, &profile, 5 * GB, &trace, None).unwrap();
    assert_eq!(plan.pinned, (0..4).map(|e| (1, e)).collect::<Vec<_>>());
    let none = make(Planner::Layers, &model, &profile, 3 * GB, &trace, None).unwrap();
    assert!(none.pinned.is_empty());
}

#[test]
fn baseline_keeps_the_fewest_leading_blocks_on_the_slow_tier() {
    let (model, trace) = two_layers();
    let profile = profile(&[]);
    let n = |budget| {
        make(Planner::Layers, &model, &profile, budget, &trace, None)
            .unwrap()
            .fitness
            .baseline
            .n_cpu_moe
    };
    // Blocks 1 and 2 hold 4 GB each; block 0 is dense.
    assert_eq!(n(8 * GB), 0);
    assert_eq!(n(5 * GB), 2);
    assert_eq!(n(3 * GB), 3);
}

#[test]
fn scores_follow_the_timed_model_and_the_calibration_band() {
    let (model, trace) = two_layers();
    let profile = profile(&[(10.0, 5.0), (10.0, 8.0)]);
    let plan = make(
        Planner::Layers,
        &model,
        &profile,
        4 * GB,
        &trace,
        Some(&trace),
    )
    .unwrap();
    let train = plan.fitness.train;
    // Per token: 1 GB dense and layer 1 from vram at 100 GB/s, layer 2 from
    // ram at 10 GB/s: 0.02 + 0.1 s.
    assert!((train.tokens_per_second - 1.0 / 0.12).abs() < 1e-9);
    assert!((train.hit_rate - 0.5).abs() < 1e-12);
    assert!(train.of_bound > 0.0 && train.of_bound <= 1.0 + 1e-12);
    let [low, high] = train.band.unwrap();
    assert!((low - train.tokens_per_second * 0.5).abs() < 1e-9);
    assert!((high - train.tokens_per_second * 0.8).abs() < 1e-9);
    assert_eq!(plan.fitness.holdout, Some(train));
    let baseline = plan.fitness.baseline;
    assert_eq!(baseline.n_cpu_moe, 2);
    // Pins the other, equally requested layer.
    assert!((baseline.train.tokens_per_second - train.tokens_per_second).abs() < 1e-9);
}

#[test]
fn a_trace_without_decode_tokens_cannot_score() {
    let (model, _) = two_layers();
    let empty = trace(&model, &[]);
    let err = make(Planner::Layers, &model, &profile(&[]), GB, &empty, None).unwrap_err();
    assert!(matches!(err, Error::NoTokens("training")), "{err}");
}

#[test]
fn plans_survive_a_json_round_trip() {
    let (model, trace) = two_layers();
    let plan = make(Planner::Greedy, &model, &profile(&[]), 3 * GB, &trace, None).unwrap();
    let text = serde_json::to_string(&plan).unwrap();
    assert_eq!(serde_json::from_str::<Plan>(&text).unwrap(), plan);
}

#[test]
fn plan_and_trace_files_read_back_and_name_the_file_on_errors() {
    let (model, trace) = two_layers();
    let plan = make(Planner::Greedy, &model, &profile(&[]), 3 * GB, &trace, None).unwrap();
    let dir = std::env::temp_dir().join(format!("hotset-plan-read-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (plan_file, trace_file) = (dir.join("plan.json"), dir.join("t.hst"));
    std::fs::write(&plan_file, serde_json::to_string(&plan).unwrap()).unwrap();
    hotset_trace::hst::write(&trace_file, &trace).unwrap();

    assert_eq!(Plan::read(&plan_file).unwrap(), plan);
    let (read, hash) = Traces::read(&trace_file).unwrap();
    assert_eq!(read, trace);
    assert_eq!(hash, Traces::hash(&std::fs::read(&trace_file).unwrap()));
    let missing = dir.join("missing.json");
    assert!(
        Plan::read(&missing)
            .unwrap_err()
            .to_string()
            .contains("missing.json")
    );
    assert!(
        Traces::read(&plan_file)
            .unwrap_err()
            .to_string()
            .contains("plan.json")
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The fast tier of `profile` over an SSD that reads 5 GB/s and has no
/// compute speed, as `hotset probe` reports a disk.
fn over_ssd() -> Profile {
    let mut profile = profile(&[]);
    profile.tiers[1] = Tier {
        read_gbps: None,
        compute_gbps: None,
        curve: vec![CurvePoint {
            block: GB,
            qd: 1,
            gbps: 5.0,
            backend: Backend::Threads,
        }],
        ..tier("ssd", 0.0)
    };
    profile
}

#[test]
fn fetch_plans_score_copies_and_need_no_compute_speed_on_the_slow_tier() {
    let (model, trace) = two_layers();
    let profile = over_ssd();
    let err = make(Planner::Layers, &model, &profile, 4 * GB, &trace, None).unwrap_err();
    assert!(err.to_string().contains("use fetch"), "{err}");
    let mut fetch = inputs(&model, &profile, 4 * GB, &trace, Some(&trace));
    fetch.semantics = Semantics::Fetch;
    let plan = plan(Planner::Layers, &fetch, traces(true)).unwrap();
    assert_eq!(plan.semantics, Semantics::Fetch);
    assert_eq!(plan.pinned, (0..4).map(|e| (1, e)).collect::<Vec<_>>());
    // Per token: 1 GB dense and both layers' experts read from vram at
    // 100 GB/s, and layer 2's expert copied in at 5 GB/s: 0.03 + 0.2 s.
    let train = plan.fitness.train;
    assert!((train.tokens_per_second - 1.0 / 0.23).abs() < 1e-9);
    assert!((train.hit_rate - 0.5).abs() < 1e-12);

    let text = serde_json::to_string(&plan).unwrap();
    assert!(text.contains(r#""semantics":"fetch""#), "{text}");
    assert_eq!(serde_json::from_str::<Plan>(&text).unwrap(), plan);
    let err = llama_cpp(&plan, &model).unwrap_err();
    assert!(err.to_string().contains("--semantics bypass"), "{err}");
}

#[test]
fn bypass_plans_keep_the_file_format_of_older_versions() {
    let (model, trace) = two_layers();
    let plan = make(Planner::Layers, &model, &profile(&[]), 4 * GB, &trace, None).unwrap();
    assert_eq!(plan.semantics, Semantics::Bypass);
    let text = serde_json::to_string(&plan).unwrap();
    // Older versions refuse unknown fields, so bypass leaves it out.
    assert!(!text.contains("semantics"), "{text}");
    assert_eq!(serde_json::from_str::<Plan>(&text).unwrap(), plan);
}

#[test]
fn evolution_keeps_the_parents_semantics() {
    let (model, trace) = shifting();
    let profile = over_ssd();
    let mut fetch = inputs(&model, &profile, GB, &trace, Some(&trace));
    fetch.semantics = Semantics::Fetch;
    let parent = plan(Planner::Greedy, &fetch, traces(true)).unwrap();
    let settings = Evolution {
        generations: 2,
        seed: 0,
    };
    let child = evolve(&fetch, &parent, "p", settings, traces(true))
        .unwrap()
        .child;
    assert_eq!(child.semantics, Semantics::Fetch);
    // Fetch admits every miss, so the child says so instead of an evolved
    // ratio that has no effect.
    assert_eq!(child.cache.as_ref().unwrap().admit, 0.0);
    let err = grow(&model, &profile, &parent, &trace, Some(&trace), 0).unwrap_err();
    assert!(err.to_string().contains("semantics"), "{err}");
}

#[test]
fn llama_cpp_keeps_unpinned_moe_blocks_on_the_cpu() {
    let model = model(&[(1, 4, GB), (2, 4, GB), (3, 4, GB)]);
    let steps = vec![vec![vec![0], vec![0], vec![0]]; 2];
    let trace = trace(&model, &steps);
    let profile = profile(&[]);
    let mut plan = make(Planner::Layers, &model, &profile, 4 * GB, &trace, None).unwrap();
    assert_eq!(
        llama_cpp(&plan, &model).unwrap(),
        [
            "-ngl",
            "all",
            "-ot",
            r"blk\.(2|3)\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU"
        ]
    );
    plan.pinned = (1..=3).flat_map(|b| (0..4).map(move |e| (b, e))).collect();
    assert_eq!(llama_cpp(&plan, &model).unwrap(), ["-ngl", "all"]);

    plan.pinned = vec![(1, 0)];
    let err = llama_cpp(&plan, &model).unwrap_err();
    assert!(matches!(err, Error::Export(_)), "{err}");
    plan.pinned = vec![(1, 4)];
    assert!(matches!(llama_cpp(&plan, &model), Err(Error::Invalid(_))));
    plan.pinned = vec![(0, 0)];
    assert!(matches!(llama_cpp(&plan, &model), Err(Error::Invalid(_))));
    plan.pinned = vec![(1, 0), (1, 0)];
    assert!(matches!(llama_cpp(&plan, &model), Err(Error::Invalid(_))));
    plan.model = "other".into();
    assert!(matches!(llama_cpp(&plan, &model), Err(Error::Model { .. })));
    plan.format += 1;
    let err = llama_cpp(&plan, &model).unwrap_err();
    assert!(err.to_string().contains("format"), "{err}");
}

#[test]
fn pin_list_names_the_tier_of_every_expert() {
    let (model, trace) = two_layers();
    let plan = make(Planner::Greedy, &model, &profile(&[]), GB, &trace, None).unwrap();
    let list = pin_list(&plan, &model).unwrap();
    assert_eq!(list.len(), 8);
    let fast: Vec<_> = list
        .iter()
        .filter(|p| p.tier == "vram")
        .map(|p| (p.block, p.expert))
        .collect();
    assert_eq!(fast, [(1, 0)]);
    assert!(list.iter().all(|p| p.tier == "vram" || p.tier == "ram"));
}

/// One layer of four 1 GB experts; expert 0 for 32 tokens, then expert 1.
fn shifting() -> (ModelLayout, Trace) {
    let model = model(&[(1, 4, GB)]);
    let steps: Vec<_> = (0..64).map(|t| vec![vec![u16::from(t >= 32)]]).collect();
    let trace = trace(&model, &steps);
    (model, trace)
}

fn grow(
    model: &ModelLayout,
    profile: &Profile,
    parent: &Plan,
    train: &Trace,
    holdout: Option<&Trace>,
    seed: u64,
) -> Result<Outcome, Error> {
    let inputs = inputs(model, profile, parent.budget, train, holdout);
    let settings = Evolution {
        generations: 3,
        seed,
    };
    evolve(&inputs, parent, "parent.json", settings, traces(true))
}

#[test]
fn a_cache_beats_static_pins_on_a_shifting_trace() {
    let (model, trace) = shifting();
    let profile = profile(&[]);
    let parent = make(Planner::Greedy, &model, &profile, GB, &trace, Some(&trace)).unwrap();
    let out = grow(&model, &profile, &parent, &trace, Some(&trace), 0).unwrap();
    let child = &out.child;
    assert!(out.promoted);
    assert_eq!(child.planner, Planner::Evolved);
    assert_eq!(child.generation, 1);
    assert_eq!(child.parent.as_deref(), Some("parent.json"));
    assert!(child.pinned.is_empty());
    assert_eq!(child.cache.as_ref().unwrap().slots, [1]);
    assert_eq!(out.parent, parent.fitness);
    let (c, p) = (child.fitness.holdout.unwrap(), out.parent.holdout.unwrap());
    assert!(c.tokens_per_second > p.tokens_per_second);
    assert!(c.hit_rate > 0.9 && (p.hit_rate - 0.5).abs() < 1e-12);
}

#[test]
fn evolution_is_reproducible_for_a_seed() {
    let model = model(&[(1, 4, GB), (2, 4, GB)]);
    let steps: Vec<_> = (0..48u16)
        .map(|t| vec![vec![t / 16], vec![(t / 8) % 4]])
        .collect();
    let trace = trace(&model, &steps);
    let profile = profile(&[]);
    let parent = make(
        Planner::Greedy,
        &model,
        &profile,
        3 * GB,
        &trace,
        Some(&trace),
    )
    .unwrap();
    let a = grow(&model, &profile, &parent, &trace, Some(&trace), 7).unwrap();
    let b = grow(&model, &profile, &parent, &trace, Some(&trace), 7).unwrap();
    assert_eq!(a.child, b.child);
    let used: u32 = a.child.cache.as_ref().unwrap().slots.iter().sum();
    // Rounding leftovers go to the largest remainders: the budget is used up.
    assert_eq!(used, 3);
}

#[test]
fn promotion_needs_a_gain_beyond_the_calibration_band() {
    let (model, trace) = shifting();
    let wide = profile(&[(10.0, 1.0), (10.0, 10.0)]);
    let parent = make(Planner::Greedy, &model, &wide, GB, &trace, Some(&trace)).unwrap();
    let out = grow(&model, &wide, &parent, &trace, Some(&trace), 0).unwrap();
    assert!(!out.promoted, "{:?}", out.child.fitness.holdout);
    let narrow = profile(&[(10.0, 9.0), (10.0, 10.0)]);
    let parent = make(Planner::Greedy, &model, &narrow, GB, &trace, Some(&trace)).unwrap();
    assert!(
        grow(&model, &narrow, &parent, &trace, Some(&trace), 0)
            .unwrap()
            .promoted
    );
}

#[test]
fn evolution_refuses_a_parent_planned_for_other_inputs() {
    let (model, trace) = shifting();
    let profile = profile(&[]);
    let parent = make(Planner::Greedy, &model, &profile, GB, &trace, Some(&trace)).unwrap();
    let err = grow(&model, &profile, &parent, &trace, None, 0).unwrap_err();
    assert!(matches!(err, Error::NoHoldout), "{err}");
    let mut other = parent.clone();
    other.fast = "ram".into();
    let err = grow(&model, &profile, &other, &trace, Some(&trace), 0).unwrap_err();
    assert!(err.to_string().contains("fast tier"), "{err}");
    let mut other_hw = profile.clone();
    other_hw.tiers[0].read_gbps = Some(50.0);
    let err = grow(&model, &other_hw, &parent, &trace, Some(&trace), 0).unwrap_err();
    assert!(err.to_string().contains("hardware profile"), "{err}");
    let inputs = inputs(&model, &profile, 2 * GB, &trace, Some(&trace));
    let settings = Evolution {
        generations: 0,
        seed: 0,
    };
    let err = evolve(&inputs, &parent, "p", settings, traces(true)).unwrap_err();
    assert!(err.to_string().contains("budget"), "{err}");
    let err = make(Planner::Evolved, &model, &profile, GB, &trace, None).unwrap_err();
    assert!(matches!(err, Error::Invalid(_)), "{err}");
}

#[test]
fn evolution_from_a_cache_parent_starts_at_its_slot_split() {
    // Layer 1 cycles through three experts, layer 2 asks for one, so only a
    // 3:1 split of four slots hits every request; an even split misses.
    let model = model(&[(1, 4, GB), (2, 4, GB)]);
    let steps: Vec<_> = (0..60u16).map(|t| vec![vec![t % 3], vec![0]]).collect();
    let trace = trace(&model, &steps);
    let profile = profile(&[]);
    let mut parent = make(
        Planner::Greedy,
        &model,
        &profile,
        4 * GB,
        &trace,
        Some(&trace),
    )
    .unwrap();
    parent.pinned.clear();
    parent.cache = Some(Cache {
        half_life: 16.0,
        admit: 1.0,
        slots: vec![3, 1],
    });
    let inputs = inputs(&model, &profile, parent.budget, &trace, Some(&trace));
    let settings = Evolution {
        generations: 0,
        seed: 0,
    };
    let child = evolve(&inputs, &parent, "p", settings, traces(true))
        .unwrap()
        .child;
    assert_eq!(child.cache.unwrap().slots, [3, 1]);
}

#[test]
fn bytes_a_capped_layer_cannot_use_go_to_the_other_layers() {
    // Ten slots fit the budget and the model has ten experts, so the slots
    // the first layer cannot take must go to the second.
    let model = model(&[(1, 2, GB), (2, 8, GB)]);
    let steps: Vec<_> = (0..64u16).map(|t| vec![vec![t % 2], vec![t % 8]]).collect();
    let trace = trace(&model, &steps);
    let profile = profile(&[]);
    let parent = make(
        Planner::Greedy,
        &model,
        &profile,
        10 * GB,
        &trace,
        Some(&trace),
    )
    .unwrap();
    let inputs = inputs(&model, &profile, parent.budget, &trace, Some(&trace));
    // No generations: only the seeds' equal weights, which ask for 5 and 5.
    let settings = Evolution {
        generations: 0,
        seed: 0,
    };
    let child = evolve(&inputs, &parent, "p", settings, traces(true))
        .unwrap()
        .child;
    assert_eq!(child.cache.unwrap().slots, [2, 8]);
}

#[test]
fn cache_plans_are_checked_and_not_exported() {
    let (model, trace) = shifting();
    let profile = profile(&[]);
    let parent = make(Planner::Greedy, &model, &profile, GB, &trace, Some(&trace)).unwrap();
    let child = grow(&model, &profile, &parent, &trace, Some(&trace), 0)
        .unwrap()
        .child;
    let text = serde_json::to_string(&child).unwrap();
    assert!(text.contains("\"cache\""));
    assert_eq!(serde_json::from_str::<Plan>(&text).unwrap(), child);
    assert!(!serde_json::to_string(&parent).unwrap().contains("cache"));
    assert_eq!(child.cache(&model).unwrap(), child.cache.as_ref());
    assert_eq!(parent.cache(&model).unwrap(), None);
    for err in [
        child.pins(&model).unwrap_err(),
        llama_cpp(&child, &model).unwrap_err(),
        pin_list(&child, &model).unwrap_err(),
    ] {
        assert!(err.to_string().contains("moves experts"), "{err}");
    }

    let broken = |edit: fn(&mut Plan)| {
        let mut plan = child.clone();
        edit(&mut plan);
        plan.cache(&model).unwrap_err().to_string()
    };
    assert!(broken(|p| p.pinned = vec![(1, 0)]).contains("pins nothing"));
    assert!(broken(|p| p.cache.as_mut().unwrap().slots = vec![1, 1]).contains("1 MoE layers"));
    assert!(broken(|p| p.cache.as_mut().unwrap().slots = vec![5]).contains("5 of 4"));
    assert!(broken(|p| p.cache.as_mut().unwrap().slots = vec![2]).contains("budget"));
}

/// Predicted tokens per second with the experts of `chosen` layers pinned.
fn whole_layers_tps(model: &ModelLayout, trace: &Trace, profile: &Profile, chosen: u32) -> f64 {
    let pins: Vec<Vec<u16>> = model
        .moe_layers
        .iter()
        .enumerate()
        .map(|(l, layer)| {
            if chosen >> l & 1 == 1 {
                (0..u16::try_from(layer.n_experts).unwrap()).collect()
            } else {
                Vec::new()
            }
        })
        .collect();
    let pools = pins
        .iter()
        .enumerate()
        .map(|(l, set)| Pool {
            layers: vec![l],
            slots: set.len(),
        })
        .collect();
    let tiers = Tiers {
        fast: &profile.tiers[0],
        slow: &profile.tiers[1],
        link: None,
    };
    Replay::new(trace, pools)
        .unwrap()
        .timed(Policy::Static(&pins), Semantics::Bypass, model, &tiers)
        .unwrap()
        .tokens_per_second()
}

proptest! {
    #[test]
    fn layers_planner_matches_the_best_whole_layer_placement(
        shape in proptest::collection::vec((2u32..=4, 1u64..=3), 1..=4),
        budget in 0u64..=30,
        picks in proptest::collection::vec(proptest::collection::vec(0u16..4, 4), 1..=6),
    ) {
        let layers: Vec<_> = (1u32..)
            .zip(&shape)
            .map(|(block, &(n, bytes))| (block, n, bytes * GB))
            .collect();
        let model = model(&layers);
        let steps: Vec<Vec<Vec<u16>>> = picks
            .iter()
            .map(|p| {
                shape
                    .iter()
                    .zip(p)
                    .map(|(&(n, _), &e)| vec![e % u16::try_from(n).unwrap()])
                    .collect()
            })
            .collect();
        let trace = trace(&model, &steps);
        let profile = profile(&[]);
        let budget = budget * GB;
        let plan = make(Planner::Layers, &model, &profile, budget, &trace, None).unwrap();
        let bank = |l: usize| u64::from(layers[l].1) * layers[l].2;
        let best = (0u32..1 << layers.len())
            .filter(|&c| (0..layers.len()).filter(|&l| c >> l & 1 == 1).map(bank).sum::<u64>() <= budget)
            .map(|c| whole_layers_tps(&model, &trace, &profile, c))
            .fold(0.0, f64::max);
        let got = plan.fitness.train.tokens_per_second;
        prop_assert!((got - best).abs() <= 1e-9 * best, "plan {got}, best {best}");
        let pinned: u64 = plan.pinned.iter().map(|&(b, _)| layers[b as usize - 1].2).sum();
        prop_assert!(pinned <= budget);
    }
}

#[test]
fn names_match_the_serialized_form_and_parse_back() {
    for p in [Planner::Greedy, Planner::Layers, Planner::Evolved] {
        assert_eq!(p.name().parse::<Planner>().unwrap(), p);
        assert_eq!(
            serde_json::to_string(&p).unwrap(),
            format!("\"{}\"", p.name())
        );
    }
    for s in [Semantics::Fetch, Semantics::Bypass] {
        assert_eq!(
            serde_json::to_string(&s).unwrap(),
            format!("\"{}\"", s.name())
        );
    }
    for s in [Scope::Layer, Scope::Global] {
        assert_eq!(
            serde_json::to_string(&s).unwrap(),
            format!("\"{}\"", s.name())
        );
    }
}
