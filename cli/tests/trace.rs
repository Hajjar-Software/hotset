//! `hotset import`, `analyze`, `split` and `export-jsonl` end to end.

use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use hotset_model::ModelLayout;
use hotset_synth::Moe;
use hotset_trace::{Meta, Phase, Provenance, Sequence, Tokens, Trace, hst, jsonl};

fn hotset(args: &[&OsStr]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_hotset"))
        .args(args)
        .output()
        .unwrap()
}

fn ok(out: &Output) -> String {
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout.clone()).unwrap()
}

/// The line of `report` that starts with `prefix`.
fn line<'a>(report: &'a str, prefix: &str) -> &'a str {
    report
        .lines()
        .find(|l| l.starts_with(prefix))
        .unwrap_or_else(|| panic!("no {prefix:?} line in {report}"))
}

/// A model with two MoE blocks and a JSONL trace of four sequences on it.
fn fixture(test: &str) -> (PathBuf, PathBuf, Trace) {
    fixture_mtp(test, 0)
}

/// [`fixture`] with `mtp` trailing multi-token prediction blocks; with any,
/// the model is hybrid like Qwen4, with recurrent blocks of a fixed state.
fn fixture_mtp(test: &str, mtp: u32) -> (PathBuf, PathBuf, Trace) {
    let dir = std::env::temp_dir().join(format!("hotset-cli-{}-{test}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let model_path = dir.join("model.gguf");
    let gguf = Moe {
        blocks: 3 + mtp,
        dense_leading: 1,
        ..Moe::default()
    }
    .gguf()
    .kv("qwen3moe.attention.head_count", 4u32)
    .kv("qwen3moe.nextn_predict_layers", mtp);
    let gguf = if mtp > 0 {
        gguf.kv("qwen3moe.full_attention_interval", 2u32)
            .kv("qwen3moe.ssm.conv_kernel", 4u32)
            .kv("qwen3moe.ssm.inner_size", 64u32)
            .kv("qwen3moe.ssm.state_size", 16u32)
    } else {
        gguf
    };
    gguf.write(&model_path).unwrap();
    let model = ModelLayout::open(&model_path).unwrap();

    let mut meta = Meta::for_model(&model, Provenance::SelfGreedy, "test".into());
    meta.sequences = ["code", "chat", "code", "chat"]
        .map(|d| Sequence {
            domain: Some(d.into()),
        })
        .into();
    let mut tokens = Tokens::new(2);
    let mut ubatch = 0;
    for seq in 0..4u32 {
        for pos in 0..3u32 {
            let phase = if pos == 0 {
                Phase::Prefill
            } else {
                Phase::Decode
            };
            let a = u16::try_from((seq + pos) % 8).unwrap();
            tokens.push(seq, pos, phase, ubatch, [&[a, (a + 1) % 8][..], &[7, a]]);
            ubatch += 1;
        }
    }
    let trace = Trace { meta, tokens };
    let mut text = Vec::new();
    jsonl::write(&mut text, &trace).unwrap();
    fs::write(dir.join("trace.jsonl"), text).unwrap();
    (dir, model_path, trace)
}

fn import_jsonl(dir: &Path, model: &Path) -> Output {
    hotset(&[
        "import".as_ref(),
        "--from".as_ref(),
        "jsonl".as_ref(),
        dir.join("trace.jsonl").as_os_str(),
        "--model".as_ref(),
        model.as_os_str(),
        "--out".as_ref(),
        dir.join("trace.hst").as_os_str(),
    ])
}

#[test]
fn import_analyze_split_and_export_agree_on_one_trace() {
    let (dir, model, trace) = fixture("pipeline");
    let summary = ok(&import_jsonl(&dir, &model));
    assert!(summary.starts_with("12 tokens in 4 sequences over 2 MoE layers written to "));
    let hst_path = dir.join("trace.hst");
    assert_eq!(hst::read(&hst_path).unwrap(), trace);

    let report = ok(&hotset(&["analyze".as_ref(), hst_path.as_os_str()]));
    assert!(report.starts_with("12 tokens (8 decode) in 4 sequences, provenance self_greedy\n"));
    let json: serde_json::Value = serde_json::from_str(&ok(&hotset(&[
        "analyze".as_ref(),
        hst_path.as_os_str(),
        "--json".as_ref(),
    ])))
    .unwrap();
    assert_eq!(json["layers"][1]["block"], 2);

    let (train, holdout) = (dir.join("train.hst"), dir.join("holdout.hst"));
    let line = ok(&hotset(&[
        "split".as_ref(),
        hst_path.as_os_str(),
        "--every".as_ref(),
        "2".as_ref(),
        "--train".as_ref(),
        train.as_os_str(),
        "--holdout".as_ref(),
        holdout.as_os_str(),
    ]));
    assert_eq!(
        line,
        "train 2 sequences, 6 tokens; holdout 2 sequences, 6 tokens\n"
    );
    assert_eq!(hst::read(&holdout).unwrap().tokens.seq, [0, 0, 0, 1, 1, 1]);

    // Splitting the train file into itself would truncate it to half.
    let before = fs::read(&train).unwrap();
    let out = hotset(&[
        "split".as_ref(),
        train.as_os_str(),
        "--train".as_ref(),
        train.as_os_str(),
        "--holdout".as_ref(),
        dir.join("other.hst").as_os_str(),
    ]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("both the trace to split"));
    assert_eq!(fs::read(&train).unwrap(), before);
    // One file for both halves would keep only the holdout half.
    let same = dir.join("same.hst");
    let out = hotset(&[
        "split".as_ref(),
        hst_path.as_os_str(),
        "--train".as_ref(),
        same.as_os_str(),
        "--holdout".as_ref(),
        same.as_os_str(),
    ]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("both the train and the holdout output"));
    assert!(!same.exists());

    let exported = ok(&hotset(&["export-jsonl".as_ref(), hst_path.as_os_str()]));
    assert_eq!(
        exported,
        fs::read_to_string(dir.join("trace.jsonl")).unwrap()
    );
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn import_rejects_a_trace_recorded_on_another_model() {
    let (dir, _, _) = fixture("mismatch");
    let other = dir.join("other.gguf");
    Moe {
        blocks: 3,
        dense_leading: 1,
        experts: 16,
        ..Moe::default()
    }
    .gguf()
    .write(&other)
    .unwrap();
    let out = import_jsonl(&dir, &other);
    assert!(!out.status.success());
    let err = String::from_utf8(out.stderr).unwrap();
    assert!(err.contains("trace does not fit the model"), "{err}");
    assert!(err.contains("hotset capture"), "{err}");
    assert!(!dir.join("trace.hst").exists());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn mosl_import_without_a_token_corpus_names_the_missing_flag() {
    let (dir, model, _) = fixture("mosl");
    let out = hotset(&[
        "import".as_ref(),
        "--from".as_ref(),
        "mosl".as_ref(),
        dir.as_os_str(),
        "--model".as_ref(),
        model.as_os_str(),
        "--out".as_ref(),
        dir.join("t.hst").as_os_str(),
    ]);
    assert!(
        String::from_utf8(out.stderr)
            .unwrap()
            .contains("need --tokens")
    );
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn simulate_reports_every_policy_against_min() {
    let (dir, model, _) = fixture("simulate");
    ok(&import_jsonl(&dir, &model));
    let hst_path = dir.join("trace.hst");
    let expert = ModelLayout::open(&model).unwrap().moe_layers[0].expert_bytes();
    // Three experts per layer.
    let budget = (6 * expert).to_string();
    let simulate = |budget: &str, extra: &[&str]| {
        let mut args: Vec<&OsStr> = vec![
            "simulate".as_ref(),
            hst_path.as_os_str(),
            "--model".as_ref(),
            model.as_os_str(),
            "--budget".as_ref(),
            budget.as_ref(),
        ];
        args.extend(extra.iter().map(OsStr::new));
        hotset(&args)
    };
    let table = ok(&simulate(&budget, &[]));
    assert!(
        table.starts_with("budget 38.25 KiB, layer scope, fetch: 2 pools, 6 expert slots;"),
        "{table}"
    );
    let rows: Vec<_> = table
        .lines()
        .skip(2)
        .map(|l| l.split_whitespace().next().unwrap())
        .collect();
    assert_eq!(rows, ["static", "lru", "lfu", "decayed-lfu", "min"]);
    assert!(table.lines().last().unwrap().ends_with("100.0%"));

    let json: serde_json::Value = serde_json::from_str(&ok(&simulate(
        &budget,
        &["--scope", "global", "--semantics", "bypass", "--json"],
    )))
    .unwrap();
    assert_eq!(json["pools"][0]["layers"], serde_json::json!([0, 1]));
    assert_eq!(json["pools"][0]["slots"], 6);
    let policies = json["policies"].as_array().unwrap();
    let min_hits = policies[4]["hits"].as_u64().unwrap();
    for row in policies {
        // 8 decode tokens, 2 layers, top 2; every token is its own step.
        assert_eq!(row["requests"], 32);
        assert!(row["hits"].as_u64().unwrap() <= min_hits + 6, "{row}");
    }
    assert_eq!(
        policies[4]["bytes_moved"].as_u64().unwrap(),
        policies[4]["admissions"].as_u64().unwrap() * expert
    );

    let out = simulate("1.5G", &[]);
    assert!(!out.status.success());
    let out = simulate(&budget, &["--half-life", "0"]);
    assert!(!out.status.success());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn simulate_with_a_profile_reports_speed_against_the_bound_until_calibrated() {
    let (dir, model, _) = fixture("simulate-hw");
    ok(&import_jsonl(&dir, &model));
    let hst_path = dir.join("trace.hst");
    let hw = dir.join("hw.toml");
    fs::write(
        &hw,
        "[[tier]]\nname = \"ram\"\ncapacity_bytes = 1000000\nread_gbps = 10.0\nsource = \"user\"\n\n\
         [[tier]]\nname = \"ssd\"\ncapacity_bytes = 1000000\nread_gbps = 1.0\nlatency_us = 50.0\nsource = \"user\"\n\n\
         [system]\nunified_memory = false\ncpu_isa = []\ncores = 1\n",
    )
    .unwrap();
    let simulate = |extra: &[&str]| {
        let mut args: Vec<&OsStr> = vec![
            "simulate".as_ref(),
            hst_path.as_os_str(),
            "--model".as_ref(),
            model.as_os_str(),
            "--budget".as_ref(),
            "16K".as_ref(),
            "--hw".as_ref(),
            hw.as_os_str(),
        ];
        args.extend(extra.iter().map(OsStr::new));
        hotset(&args)
    };
    let table = ok(&simulate(&[]));
    let lines: Vec<_> = table.lines().collect();
    assert!(lines[1].ends_with("tok/s of bound"), "{table}");
    for row in &lines[2..7] {
        let of_bound: f64 = row
            .trim_end_matches('%')
            .rsplit(' ')
            .next()
            .unwrap()
            .parse()
            .unwrap();
        assert!(of_bound > 0.0 && of_bound <= 100.0, "{row}");
    }
    assert!(lines[7].starts_with("speed of light ") && lines[7].contains("`ram`"));
    assert!(lines[8].starts_with("uncalibrated"), "{table}");

    let calibrate = |measured: &str| {
        hotset(&[
            "calibrate".as_ref(),
            hw.as_os_str(),
            "--predicted".as_ref(),
            "10".as_ref(),
            "--measured".as_ref(),
            measured.as_ref(),
            "--note".as_ref(),
            "test".as_ref(),
        ])
    };
    assert!(!calibrate("0").status.success());
    assert!(ok(&calibrate("8")).starts_with("1 run: measured 0.80x"));
    let table = ok(&simulate(&[]));
    assert!(table.contains("expected tok/s"), "{table}");
    assert!(table.ends_with("calibrated on 1 run: measured 0.80x to 0.80x of predicted\n"));

    let json: serde_json::Value =
        serde_json::from_str(&ok(&simulate(&["--slow", "ssd", "--json"]))).unwrap();
    let bound = json["hardware"]["bound_seconds"].as_f64().unwrap();
    for row in json["policies"].as_array().unwrap() {
        let seconds = row["timing"]["seconds"].as_f64().unwrap();
        assert!(bound > 0.0 && bound <= seconds, "{row}");
        let tps = row["timing"]["tokens"].as_f64().unwrap() / seconds;
        assert!((row["expected_tps"][0].as_f64().unwrap() - 0.8 * tps).abs() < 1e-9);
    }
    assert!(!simulate(&["--fast", "vram"]).status.success());

    // A run that kept the model in memory sets the fast tier's compute
    // speed; dense reads then take read_gbps / compute_gbps times longer.
    let dense = |json: &serde_json::Value| json["policies"][0]["timing"]["dense"].as_f64().unwrap();
    let before = dense(&json);
    let out = ok(&hotset(&[
        "calibrate-compute".as_ref(),
        hw.as_os_str(),
        "--model".as_ref(),
        model.as_os_str(),
        "--measured".as_ref(),
        "1000".as_ref(),
    ]));
    assert!(out.starts_with("tier `ram` computes "), "{out}");
    assert!(out.contains("dropped 1 calibration run "), "{out}");
    let profile = fs::read_to_string(&hw).unwrap();
    let gbps: f64 = profile
        .lines()
        .find_map(|l| l.strip_prefix("compute_gbps = "))
        .unwrap()
        .parse()
        .unwrap();
    assert!(!profile.contains("[[calibration]]"), "{profile}");
    let json: serde_json::Value =
        serde_json::from_str(&ok(&simulate(&["--slow", "ssd", "--json"]))).unwrap();
    assert!((dense(&json) / before - 10.0 / gbps).abs() < 1e-9, "{gbps}");
    let unknown = hotset(&[
        "calibrate-compute".as_ref(),
        hw.as_os_str(),
        "--model".as_ref(),
        model.as_os_str(),
        "--measured".as_ref(),
        "1".as_ref(),
        "--tier".as_ref(),
        "vram".as_ref(),
    ]);
    assert!(!unknown.status.success());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn auto_plans_and_packs_into_one_directory_and_reuses_the_profile() {
    let (dir, model, _) = fixture("auto");
    ok(&import_jsonl(&dir, &model));
    let out = dir.join("out");
    fs::create_dir_all(&out).unwrap();
    // A profile already in the directory spares the 1 GiB probe.
    fs::write(
        out.join("hw.toml"),
        "[[tier]]\nname = \"ram\"\ncapacity_bytes = 10000000\nread_gbps = 10.0\nsource = \"user\"\n\n\
         [[tier]]\nname = \"ssd\"\ncapacity_bytes = 10000000\nread_gbps = 1.0\nlatency_us = 50.0\nsource = \"user\"\n\n\
         [system]\nunified_memory = false\ncpu_isa = []\ncores = 1\n",
    )
    .unwrap();
    let bank = 8 * ModelLayout::open(&model).unwrap().moe_layers[0].expert_bytes();
    let budget = (bank / 2).to_string();
    let trace = dir.join("trace.hst");
    let auto = |extra: &[&OsStr]| {
        let mut args: Vec<&OsStr> = vec![
            "auto".as_ref(),
            "--model".as_ref(),
            model.as_os_str(),
            "--trace".as_ref(),
            trace.as_os_str(),
            "--every".as_ref(),
            "2".as_ref(),
            "--dir".as_ref(),
            out.as_os_str(),
        ];
        args.extend_from_slice(extra);
        ok(&hotset(&args))
    };
    let plan_budget = |report: &str| {
        let run = line(report, "run: hotset-speculate -m ");
        let plan = run.split(" --plan ").nth(1).unwrap();
        let plan = plan.split(" --hw ").next().unwrap();
        let plan: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(plan).unwrap()).unwrap();
        assert_eq!(plan["semantics"], "fetch");
        plan["budget"].as_u64().unwrap()
    };

    let report = auto(&["--budget".as_ref(), budget.as_ref()]);
    assert!(report.contains("using "), "{report}");
    assert_eq!(plan_budget(&report).to_string(), budget);
    assert!(report.contains(" -c 4096 "), "{report}");
    assert!(report.contains(" -t "), "{report}");
    // Without MTP blocks the command drafts with n-grams only.
    assert!(
        report.contains(" --spec-type ngram-mod --pack ") && !report.contains("draft-mtp"),
        "{report}"
    );
    // The budget leaves the server's prompt cache nothing.
    assert!(
        line(&report, "serve: hotset-server -m ").contains(" --cache-ram 0 --pack "),
        "{report}"
    );
    let pack = out.join("model.hspack");
    ok(&hotset(&[
        "verify-pack".as_ref(),
        "--model".as_ref(),
        model.as_os_str(),
        "--pack".as_ref(),
        pack.as_os_str(),
    ]));
    // A second run keeps the pack it wrote.
    let written = fs::metadata(&pack).unwrap().modified().unwrap();
    let report = auto(&["--budget".as_ref(), budget.as_ref()]);
    assert!(
        report.contains(&format!("using {}", pack.display())),
        "{report}"
    );
    assert_eq!(fs::metadata(&pack).unwrap().modified().unwrap(), written);
    // A pack of another model under the same name is replaced.
    let other = dir.join("other.gguf");
    Moe::default().gguf().write(&other).unwrap();
    ok(&hotset(&[
        "pack".as_ref(),
        "--model".as_ref(),
        other.as_os_str(),
        "--out".as_ref(),
        pack.as_os_str(),
    ]));
    let report = auto(&["--budget".as_ref(), budget.as_ref()]);
    assert!(
        !report.contains(&format!("using {}", pack.display())),
        "{report}"
    );
    ok(&hotset(&[
        "verify-pack".as_ref(),
        "--model".as_ref(),
        model.as_os_str(),
        "--pack".as_ref(),
        pack.as_os_str(),
    ]));
    // Without --budget this small model fits in memory and needs no plan.
    let report = auto(&[
        "--memory".as_ref(),
        "2G".as_ref(),
        "--context".as_ref(),
        "8192".as_ref(),
    ]);
    assert!(report.contains("no plan needed"), "{report}");
    assert!(report.contains(" -c 8192 "), "{report}");
    assert!(
        line(&report, "run: ").ends_with("--temp 0 --fit-target 256 --spec-type ngram-mod"),
        "{report}"
    );
    // The server's prompt cache gets the memory the model and its KV cache leave.
    let layout = ModelLayout::open(&model).unwrap();
    let kv = layout.kv_bytes_per_token.unwrap_or(0) * 8192;
    let needed =
        hotset_runtime::reserve(0, layout.resident_bytes(false) + layout.expert_bytes(), kv);
    assert!(
        line(&report, "serve: ").ends_with(&format!(
            "--spec-type ngram-mod --cache-ram {}",
            ((2 << 30) - needed) >> 20
        )),
        "{report}"
    );
    // Memory short of the model leaves the experts what dense weights,
    // staging, KV cache and the 1 GiB headroom do not take, less the page
    // padding the runtime adds to each slot and staging unit.
    let staging = hotset_runtime::staging_bytes(&layout);
    let kv = layout.kv_bytes_per_token.unwrap_or(0) * 8192;
    let spare = (layout.expert_bytes() - staging) / 2;
    assert!(spare > 0);
    let memory = ((1 << 30) + layout.dense_bytes + staging + kv + spare).to_string();
    let report = auto(&[
        "--memory".as_ref(),
        memory.as_ref(),
        "--context".as_ref(),
        "8192".as_ref(),
    ]);
    let budget_fit = hotset_runtime::slot_budget(&layout, spare);
    assert!(0 < budget_fit && budget_fit < spare);
    assert_eq!(plan_budget(&report), budget_fit, "{report}");
    // llama.cpp pads a context of 8000 tokens to 8192, so the budget is the same.
    let padded = auto(&[
        "--memory".as_ref(),
        memory.as_ref(),
        "--context".as_ref(),
        "8000".as_ref(),
    ]);
    assert_eq!(plan_budget(&padded), budget_fit, "{padded}");
    // Too little memory for the dense weights and headroom leaves no budget.
    let short = hotset(&[
        "auto".as_ref(),
        "--model".as_ref(),
        model.as_os_str(),
        "--trace".as_ref(),
        trace.as_os_str(),
        "--dir".as_ref(),
        out.as_os_str(),
        "--memory".as_ref(),
        "1M".as_ref(),
    ]);
    let err = String::from_utf8_lossy(&short.stderr);
    assert!(
        !short.status.success()
            && err.contains(
                "KV cache for 4096 tokens; pass --budget, a smaller --context or a larger --memory"
            ),
        "{err}"
    );
    // A trace of another model fails before the probe and the split.
    let fresh = dir.join("fresh");
    let wrong = hotset(&[
        "auto".as_ref(),
        "--model".as_ref(),
        other.as_os_str(),
        "--trace".as_ref(),
        trace.as_os_str(),
        "--dir".as_ref(),
        fresh.as_os_str(),
        "--budget".as_ref(),
        budget.as_ref(),
    ]);
    let err = String::from_utf8_lossy(&wrong.stderr);
    assert!(
        !wrong.status.success() && err.contains("record one for this model"),
        "{err}"
    );
    assert!(!fresh.exists());
    // hotset-generate refuses `-c 0`, so auto must not print it.
    let zero = hotset(&[
        "auto".as_ref(),
        "--model".as_ref(),
        model.as_os_str(),
        "--trace".as_ref(),
        trace.as_os_str(),
        "--dir".as_ref(),
        out.as_os_str(),
        "--context".as_ref(),
        "0".as_ref(),
    ]);
    let err = String::from_utf8_lossy(&zero.stderr);
    assert!(!zero.status.success() && err.contains("--context"), "{err}");
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn auto_keeps_mtp_blocks_resident_and_drafts_with_them() {
    let (dir, model, _) = fixture_mtp("auto-mtp", 1);
    ok(&import_jsonl(&dir, &model));
    let out = dir.join("out");
    fs::create_dir_all(&out).unwrap();
    fs::write(
        out.join("hw.toml"),
        "[[tier]]
name = \"ram\"
capacity_bytes = 10000000
read_gbps = 10.0
source = \"user\"

         [[tier]]
name = \"ssd\"
capacity_bytes = 10000000
read_gbps = 1.0
latency_us = 50.0
source = \"user\"

         [system]
unified_memory = false
cpu_isa = []
cores = 1
",
    )
    .unwrap();
    let layout = ModelLayout::open(&model).unwrap();
    assert_eq!(layout.mtp_blocks, [3]);
    assert!(layout.mtp_bytes > 0);
    // Memory that leaves half the experts once the MTP block is resident and
    // the server's live, drafting and 4 checkpointed recurrent states are.
    let staging = hotset_runtime::staging_bytes(&layout);
    let kv = layout.kv_bytes(4096) + 6 * layout.state_bytes.unwrap();
    let spare = (layout.expert_bytes() - staging) / 2;
    let memory = ((1 << 30) + layout.resident_bytes(true) + staging + kv + spare).to_string();
    let trace = dir.join("trace.hst");
    let report = ok(&hotset(&[
        "auto".as_ref(),
        "--model".as_ref(),
        model.as_os_str(),
        "--trace".as_ref(),
        trace.as_os_str(),
        "--every".as_ref(),
        "2".as_ref(),
        "--dir".as_ref(),
        out.as_os_str(),
        "--memory".as_ref(),
        memory.as_ref(),
    ]));
    assert!(report.contains("keeping them resident"), "{report}");
    let run = line(&report, "run: ");
    assert!(
        run.contains(" --spec-type ngram-mod,draft-mtp --spec-draft-n-max 1 --pack "),
        "{report}"
    );
    let serve = line(&report, "serve: ");
    assert!(
        serve.contains(" -np 1 --ctx-checkpoints 4 --fit-target 256 "),
        "{report}"
    );
    let plan = run.split(" --plan ").nth(1).unwrap();
    let plan = plan.split(" --hw ").next().unwrap();
    let plan: serde_json::Value = serde_json::from_str(&fs::read_to_string(plan).unwrap()).unwrap();
    assert_eq!(
        plan["budget"].as_u64().unwrap(),
        hotset_runtime::slot_budget(&layout, spare),
        "{report}"
    );
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn auto_without_a_trace_plans_for_uniform_routing_and_writes_its_commands() {
    let (dir, model, _) = fixture("auto-uniform");
    let out = dir.join("out");
    fs::create_dir_all(&out).unwrap();
    fs::write(
        out.join("hw.toml"),
        "[[tier]]\nname = \"ram\"\ncapacity_bytes = 10000000\nread_gbps = 10.0\nsource = \"user\"\n\n\
         [[tier]]\nname = \"ssd\"\ncapacity_bytes = 10000000\nread_gbps = 1.0\nlatency_us = 50.0\nsource = \"user\"\n\n\
         [system]\nunified_memory = false\ncpu_isa = []\ncores = 1\n",
    )
    .unwrap();
    let bank = 8 * ModelLayout::open(&model).unwrap().moe_layers[0].expert_bytes();
    let budget = (bank / 2).to_string();
    let auto = |extra: &[&OsStr]| {
        let mut args: Vec<&OsStr> = vec![
            "auto".as_ref(),
            "--model".as_ref(),
            model.as_os_str(),
            "--dir".as_ref(),
            out.as_os_str(),
        ];
        args.extend_from_slice(extra);
        let report = ok(&hotset(&args));
        let outcome: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(out.join("auto.json")).unwrap()).unwrap();
        (report, outcome)
    };
    let words = |v: &serde_json::Value| -> Vec<String> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|w| w.as_str().unwrap().to_owned())
            .collect()
    };

    let (report, outcome) = auto(&["--budget".as_ref(), budget.as_ref()]);
    assert!(
        report.contains("no --trace: planning for uniform routing"),
        "{report}"
    );
    assert!(out.join("uniform.hst").exists());
    assert_eq!(outcome["uniform"], true, "{outcome}");
    let plan = outcome["plan"].as_str().unwrap();
    let saved: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(plan).unwrap()).unwrap();
    assert_eq!(saved["budget"].as_u64().unwrap().to_string(), budget);
    assert!(outcome["predicted_tokens_per_second"].as_f64().unwrap() > 0.0);
    let serve = words(&outcome["serve"]);
    assert_eq!(serve[0], "hotset-server");
    assert_eq!(serve.join(" "), line(&report, "serve: ")["serve: ".len()..]);
    assert!(
        serve.windows(2).any(|w| w[0] == "--plan" && w[1] == plan),
        "{serve:?}"
    );
    assert_eq!(words(&outcome["run"])[0], "hotset-speculate");

    // A model that fits needs neither a trace nor a plan.
    let (_, outcome) = auto(&["--memory".as_ref(), "1000G".as_ref()]);
    assert!(outcome["plan"].is_null(), "{outcome}");
    assert_eq!(outcome["uniform"], false);
    assert!(!words(&outcome["serve"]).contains(&"--pack".to_owned()));

    // A failed run leaves no commands of the last one behind.
    let missing = dir.join("missing.hst");
    let failed = hotset(&[
        "auto".as_ref(),
        "--model".as_ref(),
        model.as_os_str(),
        "--dir".as_ref(),
        out.as_os_str(),
        "--trace".as_ref(),
        missing.as_os_str(),
    ]);
    assert!(!failed.status.success());
    assert!(!out.join("auto.json").exists());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn plan_writes_a_plan_that_exports_to_llama_cpp_arguments() {
    let (dir, model, _) = fixture("plan");
    ok(&import_jsonl(&dir, &model));
    let hst_path = dir.join("trace.hst");
    let hw = dir.join("hw.toml");
    fs::write(
        &hw,
        "[[tier]]\nname = \"vram\"\ncapacity_bytes = 10000000\nread_gbps = 100.0\nsource = \"user\"\n\n\
         [[tier]]\nname = \"ram\"\ncapacity_bytes = 10000000\nread_gbps = 10.0\nsource = \"user\"\n\n\
         [system]\nunified_memory = false\ncpu_isa = []\ncores = 1\n",
    )
    .unwrap();
    let bank = 8 * ModelLayout::open(&model).unwrap().moe_layers[0].expert_bytes();
    let budget = (bank + bank / 2).to_string();
    let out = dir.join("plan.json");
    let plan = |planner: &str| {
        hotset(&[
            "plan".as_ref(),
            "--model".as_ref(),
            model.as_os_str(),
            "--hw".as_ref(),
            hw.as_os_str(),
            "--train".as_ref(),
            hst_path.as_os_str(),
            "--holdout".as_ref(),
            hst_path.as_os_str(),
            "--budget".as_ref(),
            budget.as_ref(),
            "--planner".as_ref(),
            planner.as_ref(),
            "--semantics".as_ref(),
            "bypass".as_ref(),
            "--out".as_ref(),
            out.as_os_str(),
        ])
    };
    let export = |target: &str| {
        hotset(&[
            "export".as_ref(),
            out.as_os_str(),
            "--model".as_ref(),
            model.as_os_str(),
            "--target".as_ref(),
            target.as_ref(),
        ])
    };

    let table = ok(&plan("layers"));
    let lines: Vec<_> = table.lines().collect();
    assert!(lines[0].starts_with("layers plan: 8 experts"), "{table}");
    let rows: Vec<_> = lines[2..6]
        .iter()
        .map(|l| l.split("  ").next().unwrap().trim())
        .collect();
    assert_eq!(rows, ["plan", "plan", "--n-cpu-moe 2", "--n-cpu-moe 2"]);
    assert!(lines[6].starts_with("uncalibrated"), "{table}");

    let written: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&out).unwrap()).unwrap();
    let block = written["pinned"][0][0].as_u64().unwrap();
    let cpu = 3 - block;
    let args = ok(&export("llama-cpp"));
    let args: Vec<_> = args.lines().collect();
    assert!(
        args[0].starts_with("# hotset plan for vram: predicted "),
        "{args:?}"
    );
    assert_eq!(
        args[1],
        format!(r"-ngl all -ot 'blk\.({cpu})\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU'")
    );
    let pins: serde_json::Value = serde_json::from_str(&ok(&export("pin-list"))).unwrap();
    assert_eq!(pins.as_array().unwrap().len(), 16);

    ok(&plan("greedy"));
    let refused = export("llama-cpp");
    assert!(!refused.status.success());
    assert!(String::from_utf8_lossy(&refused.stderr).contains("layers planner"));

    let child = dir.join("child.json");
    let table = ok(&hotset(&[
        "evolve".as_ref(),
        "--model".as_ref(),
        model.as_os_str(),
        "--hw".as_ref(),
        hw.as_os_str(),
        "--parent".as_ref(),
        out.as_os_str(),
        "--train".as_ref(),
        hst_path.as_os_str(),
        "--holdout".as_ref(),
        hst_path.as_os_str(),
        "--generations".as_ref(),
        "2".as_ref(),
        "--out".as_ref(),
        child.as_os_str(),
    ]));
    assert!(table.starts_with("evolved plan: cache of "), "{table}");
    assert!(table.contains("\nslots per block: 1:"), "{table}");
    assert!(table.contains("\nparent "), "{table}");
    let promoted = table.contains("\npromoted: wrote ");
    assert!(promoted || table.contains("\nno improvement"), "{table}");
    assert_eq!(child.exists(), promoted);

    fs::write(dir.join("broken.json"), "{").unwrap();
    let lineage = hotset(&["lineage".as_ref(), dir.as_os_str()]);
    let listed = ok(&lineage);
    assert!(String::from_utf8_lossy(&lineage.stderr).contains("skipping"));
    let rows: Vec<Vec<&str>> = listed
        .lines()
        .skip(1)
        .map(|l| l.split_whitespace().take(4).collect())
        .collect();
    let mut expected = vec![vec!["0", "plan.json", "-", "greedy"]];
    if promoted {
        expected.push(vec!["1", "child.json", "plan.json", "evolved"]);
    }
    assert_eq!(rows, expected, "{listed}");
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn replay_io_reads_the_misses_of_a_plan_from_the_pack() {
    let (dir, model, _) = fixture("replay-io");
    ok(&import_jsonl(&dir, &model));
    let hst_path = dir.join("trace.hst");
    let hw = dir.join("hw.toml");
    fs::write(
        &hw,
        "[[tier]]\nname = \"ram\"\ncapacity_bytes = 10000000\nread_gbps = 10.0\nsource = \"user\"\n\n\
         [[tier]]\nname = \"ssd\"\ncapacity_bytes = 10000000\nread_gbps = 1.0\nlatency_us = 50.0\nsource = \"user\"\n\n\
         [system]\nunified_memory = false\ncpu_isa = []\ncores = 1\n",
    )
    .unwrap();
    let expert = ModelLayout::open(&model).unwrap().moe_layers[0].expert_bytes();
    let budget = (5 * expert).to_string();
    let plan = dir.join("plan.json");
    ok(&hotset(&[
        "plan".as_ref(),
        "--model".as_ref(),
        model.as_os_str(),
        "--hw".as_ref(),
        hw.as_os_str(),
        "--train".as_ref(),
        hst_path.as_os_str(),
        "--budget".as_ref(),
        budget.as_ref(),
        "--planner".as_ref(),
        "greedy".as_ref(),
        "--semantics".as_ref(),
        "bypass".as_ref(),
        "--out".as_ref(),
        plan.as_os_str(),
    ]));
    // Under target/, so direct reads hit a disk filesystem, not tmpfs.
    let pack = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "hotset-cli-{}-replay-io.hspack",
        std::process::id()
    ));
    ok(&hotset(&[
        "pack".as_ref(),
        "--model".as_ref(),
        model.as_os_str(),
        "--out".as_ref(),
        pack.as_os_str(),
    ]));
    let replay = |model: &Path, extra: &[&str]| {
        let mut args: Vec<&OsStr> = vec![
            "replay-io".as_ref(),
            "--model".as_ref(),
            model.as_os_str(),
            "--pack".as_ref(),
            pack.as_os_str(),
            "--plan".as_ref(),
            plan.as_os_str(),
            "--trace".as_ref(),
            hst_path.as_os_str(),
            "--hw".as_ref(),
            hw.as_os_str(),
        ];
        args.extend(extra.iter().map(OsStr::new));
        hotset(&args)
    };

    let table = ok(&replay(&model, &[]));
    assert!(
        table.starts_with(
            "8 decode tokens, 8 micro-batches, pins\nbackend threads at depth 16 (predicted: "
        ),
        "{table}"
    );
    // The profile has only a threads curve; every backend is predicted with it.
    for backend in hotset_hw::Backend::AVAILABLE {
        let name = backend.to_string();
        let json: serde_json::Value = serde_json::from_str(&ok(&replay(
            &model,
            &["--json", "--backend", &name, "--depth", "2"],
        )))
        .unwrap();
        assert_eq!(json["backend"], name.as_str());
        assert_eq!(json["depth"], 2);
        assert_eq!(json["hits"], json["simulated_hits"]);
    }
    assert!(
        !replay(&model, &["--backend", "carrier-pigeon"])
            .status
            .success()
    );
    let json: serde_json::Value =
        serde_json::from_str(&ok(&replay(&model, &["--json", "--depth", "2"]))).unwrap();
    assert_eq!(json["requests"], 32);
    assert_eq!(json["hits"], json["simulated_hits"]);
    assert_eq!(json["misses"], json["simulated_misses"]);
    let misses = json["misses"].as_u64().unwrap();
    assert!(misses > 0 && json["hits"].as_u64().unwrap() > 0, "{json}");
    assert_eq!(
        json["bytes_read"].as_u64().unwrap(),
        misses * expert.next_multiple_of(4096)
    );
    assert!(json["measured_seconds"].as_f64().unwrap() > 0.0);
    assert!(json["predicted_seconds"].as_f64().unwrap() > 0.0);

    let other = dir.join("other.gguf");
    Moe {
        blocks: 3,
        dense_leading: 1,
        experts: 4,
        ..Moe::default()
    }
    .gguf()
    .write(&other)
    .unwrap();
    assert!(!replay(&other, &[]).status.success());
    fs::remove_file(pack).unwrap();
    fs::remove_dir_all(dir).unwrap();
}
