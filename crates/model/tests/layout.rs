//! Reads synthetic GGUF files from `hotset-synth` and checks the layout against
//! the writer's own offsets and bytes.

use std::fs;
use std::path::PathBuf;

use hotset_model::{Error, ModelLayout, PartKind};
use hotset_synth::{Gguf, Moe, TensorType, Value, expected_byte};

fn read(gguf: &Gguf) -> Result<ModelLayout, Error> {
    ModelLayout::from_bytes(&[&gguf.to_bytes()])
}

fn tensor_name(block: u32, kind: PartKind) -> String {
    format!("blk.{block}.ffn_{kind}_exps.weight")
}

fn scratch_dir(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("hotset-model-{}-{test}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn stacked_experts_are_found_at_the_writer_offsets() {
    let moe = Moe {
        blocks: 3,
        down: TensorType::Q6_K,
        embd: 256,
        ff: 256,
        ..Moe::default()
    };
    let gguf = moe.gguf();
    let bytes = gguf.to_bytes();
    let written = gguf.layout();

    let layout = read(&gguf).unwrap();

    assert_eq!(layout.arch, "qwen3moe");
    assert_eq!(layout.n_blocks, 3);
    assert_eq!(layout.moe_layers.len(), 3);
    assert!(layout.dense_blocks.is_empty());
    for layer in &layout.moe_layers {
        assert_eq!((layer.n_experts, layer.top_k), (8, 2));
        let kinds: Vec<_> = layer.parts.iter().map(|p| p.kind).collect();
        assert_eq!(kinds, [PartKind::Gate, PartKind::Up, PartKind::Down]);
        for part in &layer.parts {
            let name = tensor_name(layer.block, part.kind);
            let placed = written.tensors.iter().find(|p| p.name == name).unwrap();
            assert_eq!(part.tensor_offset, written.data_start + placed.offset);
            assert_eq!(part.expert_stride * 8, placed.size, "{name}");
            assert!(!part.size_derived);
            // The first byte of every expert slice is where the writer put it.
            for e in 0..8 {
                let at = usize::try_from(part.tensor_offset + e * part.expert_stride).unwrap();
                assert_eq!(bytes[at], expected_byte(&name, e * part.expert_stride));
            }
        }
    }
    assert_eq!(layout.moe_layers[0].parts[2].dtype.name(), Some("q6_K"));
}

#[test]
fn dense_and_expert_bytes_add_up_to_all_tensors() {
    let gguf = Moe {
        shared_expert: true,
        ..Moe::default()
    }
    .gguf();
    let total: u64 = gguf.layout().tensors.iter().map(|p| p.size).sum();

    let layout = read(&gguf).unwrap();

    assert_eq!(layout.dense_bytes + layout.expert_bytes(), total);
    // A decode token reads the dense weights and 2 of every block's 8 experts.
    assert_eq!(
        layout.decode_bytes(),
        layout.dense_read_bytes + layout.expert_bytes() / 4
    );
}

#[test]
fn kv_cache_bytes_follow_the_attention_metadata() {
    // Two blocks of f16 keys and values, so 2 * 2 bytes per element.
    let kv = |gguf: Gguf| read(&gguf).unwrap().kv_bytes_per_token;
    let moe = Moe::default().gguf();
    assert_eq!(kv(moe.clone()), None);
    // 4 heads of 64 / 4 = 16, 2 of them for keys and values.
    let gqa = moe
        .clone()
        .kv("qwen3moe.attention.head_count", 4u32)
        .kv("qwen3moe.attention.head_count_kv", 2u32);
    assert_eq!(kv(gqa.clone()), Some(4 * 2 * (16 + 16)));
    // Hybrid models keep a KV cache only in every n-th block; the others are
    // recurrent with a fixed state. Of two blocks, block 1 attends.
    let hybrid = gqa.clone().kv("qwen3moe.full_attention_interval", 2u32);
    assert_eq!(kv(hybrid), Some(2 * 2 * (16 + 16)));
    // An MTP block attends in full in the draft context: of two model
    // blocks block 1 attends, and the MTP block 2 too.
    let hybrid_mtp = Moe {
        blocks: 3,
        ..Moe::default()
    }
    .gguf()
    .kv("qwen3moe.attention.head_count", 4u32)
    .kv("qwen3moe.attention.head_count_kv", 2u32)
    .kv("qwen3moe.full_attention_interval", 2u32)
    .kv("qwen3moe.nextn_predict_layers", 1u32);
    assert_eq!(kv(hybrid_mtp), Some(2 * 2 * 2 * (16 + 16)));
    let no_interval = gqa.clone().kv("qwen3moe.full_attention_interval", 0u32);
    assert_eq!(kv(no_interval), None);
    let sized = gqa
        .kv("qwen3moe.attention.key_length", 192u32)
        .kv("qwen3moe.attention.value_length", 128u32);
    assert_eq!(kv(sized), Some(4 * 2 * (192 + 128)));
    // MLA as llama.cpp converts it: one latent head of the compressed KV and
    // its rope part as key, no values.
    let mla = moe
        .clone()
        .kv("qwen3moe.attention.head_count", 4u32)
        .kv("qwen3moe.attention.head_count_kv", 1u32)
        .kv("qwen3moe.attention.key_length", 576u32)
        .kv("qwen3moe.attention.value_length", 512u32)
        .kv("qwen3moe.attention.key_length_mla", 192u32);
    assert_eq!(kv(mla), Some(4 * 576));
    let per_layer = moe.clone().kv("qwen3moe.attention.head_count", 4u32).kv(
        "qwen3moe.attention.head_count_kv",
        Value::Array(vec![Value::U32(2), Value::U32(0)]),
    );
    assert_eq!(kv(per_layer), None);
    let huge = moe
        .kv("qwen3moe.attention.head_count", 4u32)
        .kv("qwen3moe.attention.key_length", Value::U64(u64::MAX / 2));
    assert_eq!(kv(huge), None);
}

#[test]
fn kv_cache_bytes_cover_the_context_llama_cpp_pads_to_256_tokens() {
    let gqa = Moe::default()
        .gguf()
        .kv("qwen3moe.attention.head_count", 4u32)
        .kv("qwen3moe.attention.head_count_kv", 2u32);
    let layout = read(&gqa).unwrap();
    let per = layout.kv_bytes_per_token.unwrap();
    assert_eq!(layout.kv_bytes(0), 0);
    assert_eq!(layout.kv_bytes(1), 256 * per);
    assert_eq!(layout.kv_bytes(256), 256 * per);
    // llama.cpp sizes `-c 800` as 1024 tokens.
    assert_eq!(layout.kv_bytes(800), 1024 * per);
    assert_eq!(layout.kv_bytes(u64::MAX), u64::MAX);
    assert_eq!(read(&Moe::default().gguf()).unwrap().kv_bytes(800), 0);
}

#[test]
fn recurrent_state_bytes_follow_the_ssm_metadata_of_hybrid_models() {
    let state = |gguf: Gguf| read(&gguf).unwrap().state_bytes;
    let ssm = Moe::default()
        .gguf()
        .kv("qwen3moe.ssm.conv_kernel", 4u32)
        .kv("qwen3moe.ssm.inner_size", 64u32)
        .kv("qwen3moe.ssm.state_size", 16u32)
        .kv("qwen3moe.ssm.group_count", 2u32);
    // Without recurrent blocks the SSM sizes do not apply.
    assert_eq!(state(ssm.clone()), None);
    // Of two blocks, block 0 is recurrent: f32 conv state of 3 columns of
    // 64 + 2 * 2 * 16 channels and an SSM state of 16 * 64.
    let hybrid = ssm.kv("qwen3moe.full_attention_interval", 2u32);
    assert_eq!(state(hybrid.clone()), Some(4 * (3 * 128 + 16 * 64)));
    // MTP blocks attend: of three model blocks and one MTP block, blocks 0
    // and 1 are recurrent.
    let mtp = Moe {
        blocks: 4,
        ..Moe::default()
    }
    .gguf()
    .kv("qwen3moe.nextn_predict_layers", 1u32)
    .kv("qwen3moe.full_attention_interval", 3u32)
    .kv("qwen3moe.ssm.conv_kernel", 4u32)
    .kv("qwen3moe.ssm.inner_size", 64u32)
    .kv("qwen3moe.ssm.state_size", 16u32)
    .kv("qwen3moe.ssm.group_count", 2u32);
    assert_eq!(state(mtp), Some(2 * 4 * (3 * 128 + 16 * 64)));
    let no_sizes = Moe::default()
        .gguf()
        .kv("qwen3moe.full_attention_interval", 2u32);
    assert_eq!(state(no_sizes), None);
}

#[test]
fn fused_gate_up_is_one_part() {
    let layout = read(
        &Moe {
            fused_gate_up: true,
            ..Moe::default()
        }
        .gguf(),
    )
    .unwrap();

    let kinds: Vec<_> = layout.moe_layers[0].parts.iter().map(|p| p.kind).collect();
    assert_eq!(kinds, [PartKind::GateUp, PartKind::Down]);
    // gate_up holds two 64x32 q8_0 matrices per expert: 2 * 32 rows * 2 blocks * 34 bytes.
    assert_eq!(layout.moe_layers[0].parts[0].expert_stride, 2 * 32 * 2 * 34);
}

#[test]
fn leading_dense_blocks_are_recorded_but_not_routed() {
    let layout = read(
        &Moe {
            blocks: 4,
            dense_leading: 2,
            ..Moe::default()
        }
        .gguf(),
    )
    .unwrap();

    assert_eq!(layout.dense_blocks, [0, 1]);
    let blocks: Vec<u32> = layout.moe_layers.iter().map(|l| l.block).collect();
    assert_eq!(blocks, [2, 3]);
}

#[test]
fn size_classes_group_blocks_by_expert_bytes() {
    // Block 1 stores down in a larger type, as community quants often do.
    let (embd, ff, n) = (256, 256, 4u32);
    let mut gguf = Gguf::new()
        .kv("general.architecture", "m")
        .kv("m.block_count", 3u32)
        .kv("m.expert_count", n)
        .kv("m.expert_used_count", 2u32);
    let n = u64::from(n);
    for (b, down) in [TensorType::Q4_K, TensorType::Q6_K, TensorType::Q4_K]
        .into_iter()
        .enumerate()
    {
        gguf = gguf
            .tensor(
                &format!("blk.{b}.ffn_up_exps.weight"),
                &[embd, ff, n],
                TensorType::Q4_K,
            )
            .tensor(
                &format!("blk.{b}.ffn_down_exps.weight"),
                &[ff, embd, n],
                down,
            );
    }

    let classes = read(&gguf).unwrap().size_classes();

    let blocks: Vec<&[u32]> = classes.iter().map(|c| c.blocks.as_slice()).collect();
    assert_eq!(blocks, [&[0, 2][..], &[1]]);
    assert_eq!(classes[0].expert_bytes, 2 * 256 * 144);
    assert_eq!(classes[1].expert_bytes, 256 * 144 + 256 * 210);
}

#[test]
fn version_two_and_custom_alignment_read_the_same_layout() {
    let base = read(&Moe::default().gguf()).unwrap();

    for gguf in [
        Moe::default().gguf().version(2),
        Moe::default().gguf().alignment(64),
        Moe::default().gguf().alignment(4096),
    ] {
        let layout = read(&gguf).unwrap();
        let written = gguf.layout();
        assert_eq!(layout.moe_layers.len(), base.moe_layers.len());
        assert_eq!(layout.expert_bytes(), base.expert_bytes());
        let part = &layout.moe_layers[1].parts[0];
        let placed = written
            .tensors
            .iter()
            .find(|p| p.name == "blk.1.ffn_gate_exps.weight")
            .unwrap();
        assert_eq!(part.tensor_offset, written.data_start + placed.offset);
    }
}

#[test]
fn unknown_type_size_is_derived_from_the_offset_gap() {
    // 99 rows of 42 bytes = 4158 bytes, so the writer pads 2 bytes before the next tensor.
    let unknown = TensorType::custom(200, 32, 21);
    let gguf = Moe {
        gate_up: unknown,
        down: TensorType::F32,
        ff: 33,
        experts: 3,
        ..Moe::default()
    }
    .gguf();
    let written = gguf.layout();

    let layout = read(&gguf).unwrap();

    let gate = &layout.moe_layers[0].parts[0];
    let placed = written
        .tensors
        .iter()
        .find(|p| p.name == "blk.0.ffn_gate_exps.weight")
        .unwrap();
    assert_eq!(placed.size, 4158);
    assert!(gate.size_derived);
    assert_eq!(gate.dtype.to_string(), "type200");
    assert_eq!(gate.expert_stride * 3, placed.size);
}

#[test]
fn split_files_give_the_same_experts_with_file_indices() {
    let dir = scratch_dir("split");
    let gguf = Moe::default().gguf();
    let paths = gguf.write_split(&dir, "model", 3).unwrap();
    let single = read(&gguf).unwrap();

    let split = ModelLayout::open(&paths[0]).unwrap();

    assert_eq!(split.expert_bytes(), single.expert_bytes());
    assert_eq!(split.dense_bytes, single.dense_bytes);
    let files: Vec<u16> = split
        .moe_layers
        .iter()
        .flat_map(|l| l.parts.iter().map(|p| p.file))
        .collect();
    assert_eq!(files.first(), Some(&0));
    assert_eq!(files.last(), Some(&2));
    for layer in &split.moe_layers {
        for part in &layer.parts {
            let file = fs::read(&paths[usize::from(part.file)]).unwrap();
            let at = usize::try_from(part.tensor_offset + part.expert_stride).unwrap();
            let name = tensor_name(layer.block, part.kind);
            assert_eq!(file[at], expected_byte(&name, part.expert_stride), "{name}");
        }
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_later_split_is_rejected_with_a_hint() {
    let dir = scratch_dir("later");
    let paths = Moe::default().gguf().write_split(&dir, "m", 2).unwrap();

    let err = ModelLayout::open(&paths[1]).unwrap_err();

    assert!(matches!(err, Error::Split { .. }), "{err}");
    assert!(err.to_string().contains("00001"), "{err}");
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_missing_split_names_the_file() {
    let dir = scratch_dir("missing");
    let paths = Moe::default().gguf().write_split(&dir, "m", 3).unwrap();
    fs::remove_file(&paths[2]).unwrap();

    let err = ModelLayout::open(&paths[0]).unwrap_err();

    assert!(
        matches!(&err, Error::Io { path, .. } if *path == paths[2]),
        "{err}"
    );
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn the_fingerprint_changes_with_metadata_but_not_with_location() {
    let a = read(&Moe::default().gguf()).unwrap().fingerprint;
    let b = read(&Moe::default().gguf().kv("extra", 1u32))
        .unwrap()
        .fingerprint;
    let again = read(&Moe::default().gguf()).unwrap().fingerprint;

    assert_ne!(a, b);
    assert_eq!(a, again);
    assert_eq!(a.to_string().len(), 64);
}

#[test]
fn expert_count_must_match_the_tensor_shapes() {
    let gguf = Gguf::new()
        .kv("general.architecture", "m")
        .kv("m.block_count", 1u32)
        .kv("m.expert_count", 4u32)
        .kv("m.expert_used_count", 2u32)
        .tensor("blk.0.ffn_down_exps.weight", &[32, 8, 8], TensorType::Q8_0);

    let err = read(&gguf).unwrap_err();

    assert!(matches!(err, Error::Mismatch(_)), "{err}");
    assert!(err.to_string().contains("4 experts"), "{err}");
}

#[test]
fn a_block_count_beyond_the_tensor_count_is_rejected() {
    let gguf = Gguf::new()
        .kv("general.architecture", "m")
        .kv("m.block_count", u32::MAX)
        .tensor("blk.0.attn_norm.weight", &[32], TensorType::F32);

    let err = read(&gguf).unwrap_err();

    assert!(matches!(err, Error::Mismatch(_)), "{err}");
    assert!(err.to_string().contains("1 tensors"), "{err}");
}

#[test]
fn zero_experts_are_rejected() {
    let gguf = Gguf::new()
        .kv("general.architecture", "m")
        .kv("m.block_count", 1u32)
        .kv("m.expert_count", 0u32)
        .kv("m.expert_used_count", 0u32)
        .tensor("blk.0.ffn_down_exps.weight", &[32, 8, 0], TensorType::Q8_0);

    let err = read(&gguf).unwrap_err();

    assert!(matches!(err, Error::Mismatch(_)), "{err}");
    assert!(err.to_string().contains("m.expert_count is 0"), "{err}");
}

#[test]
fn more_experts_than_u16_ids_are_rejected() {
    let gguf = Gguf::new()
        .kv("general.architecture", "m")
        .kv("m.block_count", 1u32)
        .kv("m.expert_count", 65537u32)
        .kv("m.expert_used_count", 2u32)
        .tensor(
            "blk.0.ffn_down_exps.weight",
            &[32, 8, 65537],
            TensorType::Q8_0,
        );

    let err = read(&gguf).unwrap_err();

    assert!(matches!(err, Error::Mismatch(_)), "{err}");
    assert!(err.to_string().contains("expected 1 to 65536"), "{err}");
}

#[test]
fn expert_tensors_of_zero_bytes_are_rejected() {
    let gguf = Gguf::new()
        .kv("general.architecture", "m")
        .kv("m.block_count", 1u32)
        .kv("m.expert_count", 4u32)
        .kv("m.expert_used_count", 2u32)
        .tensor("blk.0.ffn_down_exps.weight", &[0, 8, 4], TensorType::F32);

    let err = read(&gguf).unwrap_err();

    assert!(matches!(err, Error::Mismatch(_)), "{err}");
    assert!(err.to_string().contains("hold no bytes"), "{err}");
}

#[test]
fn expert_tensors_without_expert_count_are_rejected() {
    let gguf = Gguf::new()
        .kv("general.architecture", "m")
        .kv("m.block_count", 1u32)
        .tensor("blk.0.ffn_down_exps.weight", &[32, 8, 8], TensorType::Q8_0);

    let err = read(&gguf).unwrap_err();

    assert!(
        matches!(&err, Error::MissingKey(k) if k == "m.expert_count"),
        "{err}"
    );
}

#[test]
fn an_expert_block_without_down_is_rejected() {
    let gguf = Gguf::new()
        .kv("general.architecture", "m")
        .kv("m.block_count", 1u32)
        .kv("m.expert_count", 8u32)
        .kv("m.expert_used_count", 2u32)
        .tensor("blk.0.ffn_up_exps.weight", &[32, 8, 8], TensorType::Q8_0);

    assert!(matches!(read(&gguf), Err(Error::Mismatch(_))));
}

#[test]
fn a_dense_model_has_no_moe_layers() {
    let gguf = Gguf::new()
        .kv("general.architecture", "llama")
        .kv("llama.block_count", 2u32)
        .tensor("blk.0.ffn_up.weight", &[32, 4], TensorType::Q8_0)
        .tensor("blk.1.ffn_up.weight", &[32, 4], TensorType::Q8_0);

    let layout = read(&gguf).unwrap();

    assert!(layout.moe_layers.is_empty());
    assert_eq!(layout.dense_blocks, [0, 1]);
    assert_eq!(layout.dense_bytes, 2 * 4 * 34);
}

#[test]
fn decode_reads_the_embedding_only_when_the_head_reuses_it() {
    let tied = Gguf::new()
        .kv("general.architecture", "llama")
        .kv("llama.block_count", 1u32)
        .tensor("token_embd.weight", &[32, 4], TensorType::Q8_0)
        .tensor("blk.0.ffn_up.weight", &[32, 4], TensorType::Q8_0);
    let separate = tied
        .clone()
        .tensor("output.weight", &[32, 4], TensorType::Q8_0);

    let tied = read(&tied).unwrap();
    let separate = read(&separate).unwrap();

    assert_eq!(tied.dense_read_bytes, tied.dense_bytes);
    assert_eq!(separate.dense_read_bytes, separate.dense_bytes - 4 * 34);
}

#[test]
fn decode_reads_rows_not_all_of_a_per_layer_token_table() {
    let gguf = Gguf::new()
        .kv("general.architecture", "llama")
        .kv("llama.block_count", 1u32)
        .tensor("per_layer_token_embd.weight", &[32, 8], TensorType::Q8_0)
        .tensor("blk.0.ffn_up.weight", &[32, 4], TensorType::Q8_0);

    let layout = read(&gguf).unwrap();

    assert_eq!(layout.dense_bytes, 12 * 34);
    assert_eq!(layout.dense_read_bytes, 4 * 34);
}

#[test]
fn truncated_data_is_reported() {
    let bytes = Moe::default().gguf().to_bytes();

    let err = ModelLayout::from_bytes(&[&bytes[..bytes.len() - 100]]).unwrap_err();

    assert!(matches!(err, Error::Truncated { .. }), "{err}");
}

#[test]
fn a_truncated_header_is_reported() {
    let bytes = Moe::default().gguf().to_bytes();

    for len in [0, 3, 10, 30, 200] {
        let err = ModelLayout::from_bytes(&[&bytes[..len]]).unwrap_err();
        assert!(matches!(err, Error::Truncated { .. }), "{len}: {err}");
    }
}

#[test]
fn other_formats_and_versions_are_rejected() {
    let mut bytes = Moe::default().gguf().to_bytes();
    bytes[4] = 1;
    assert!(matches!(
        ModelLayout::from_bytes(&[&bytes]),
        Err(Error::Version(1))
    ));
    bytes[..4].copy_from_slice(b"GGML");
    assert!(matches!(
        ModelLayout::from_bytes(&[&bytes]),
        Err(Error::NotGguf(_))
    ));
}

#[test]
fn duplicate_keys_and_bad_alignment_are_malformed() {
    let dup = Gguf::new().kv("a", 1u32).kv("a", 2u32);
    let odd = Gguf::new().alignment(48);
    let wrong_type = Gguf::new().kv("general.alignment", Value::U64(32));

    for gguf in [dup, odd, wrong_type] {
        assert!(matches!(read(&gguf), Err(Error::Malformed(_))));
    }
}

#[test]
fn incomplete_or_repeated_expert_parts_are_rejected() {
    let model = || {
        Gguf::new()
            .kv("general.architecture", "m")
            .kv("m.block_count", 1u32)
            .kv("m.expert_count", 8u32)
            .kv("m.expert_used_count", 2u32)
            .tensor("blk.0.ffn_down_exps.weight", &[32, 8, 8], TensorType::Q8_0)
    };
    let no_up = model().tensor("blk.0.ffn_gate_exps.weight", &[32, 8, 8], TensorType::Q8_0);
    // `00` parses as block 0, so this is a second down part of the same block.
    let two_downs = model()
        .tensor(
            "blk.0.ffn_gate_up_exps.weight",
            &[32, 8, 8],
            TensorType::Q8_0,
        )
        .tensor("blk.00.ffn_down_exps.weight", &[32, 8, 8], TensorType::Q8_0);

    for gguf in [no_up, two_downs] {
        let err = read(&gguf).unwrap_err();
        assert!(matches!(err, Error::Mismatch(_)), "{err}");
    }
}

#[test]
fn split_files_must_arrive_in_their_numbered_order() {
    let dir = scratch_dir("order");
    let paths = Moe::default().gguf().write_split(&dir, "m", 2).unwrap();
    let files: Vec<Vec<u8>> = paths.iter().map(|p| fs::read(p).unwrap()).collect();
    fs::remove_dir_all(dir).unwrap();

    let swapped = ModelLayout::from_bytes(&[&files[1], &files[0]]).unwrap_err();
    let first_only = ModelLayout::from_bytes(&[&files[0]]).unwrap_err();

    for err in [swapped, first_only] {
        assert!(matches!(err, Error::Mismatch(_)), "{err}");
        assert!(err.to_string().contains("split"), "{err}");
    }
}

#[test]
fn names_and_keys_beyond_the_spec_limits_are_malformed() {
    let long_name = Gguf::new().tensor(&"x".repeat(65), &[32], TensorType::Q8_0);
    let long_key = Gguf::new().kv(&"k".repeat(65_536), 1u32);

    for gguf in [long_name, long_key] {
        let err = read(&gguf).unwrap_err();
        assert!(err.to_string().contains("at most"), "{err}");
    }
    let at_limit = Gguf::new()
        .kv("general.architecture", "m")
        .kv("m.block_count", 1u32)
        .tensor(&"x".repeat(64), &[32], TensorType::Q8_0);
    read(&at_limit).unwrap();
}

#[test]
fn an_unaligned_tensor_offset_is_malformed() {
    let gguf =
        Gguf::new()
            .tensor("a", &[32], TensorType::Q8_0)
            .tensor("b", &[32], TensorType::Q8_0);
    let mut bytes = gguf.to_bytes();
    // Tensor info of `b`: name length 1, name, n_dims u32, one dim u64, type u32, offset u64.
    let name = bytes
        .windows(9)
        .position(|w| w == b"\x01\0\0\0\0\0\0\0b")
        .unwrap();
    let offset = name + 9 + 4 + 8 + 4;
    bytes[offset] += 1;

    let err = ModelLayout::from_bytes(&[&bytes]).unwrap_err();

    assert!(matches!(err, Error::Malformed(_)), "{err}");
    assert!(err.to_string().contains("alignment"), "{err}");
}

#[test]
fn trailing_mtp_blocks_are_neither_moe_nor_read() {
    let gguf = Gguf::new()
        .kv("general.architecture", "m")
        .kv("m.block_count", 2u32)
        .kv("m.nextn_predict_layers", 1u32)
        .kv("m.expert_count", 8u32)
        .kv("m.expert_used_count", 2u32)
        .tensor("blk.0.ffn_up_exps.weight", &[32, 8, 8], TensorType::Q8_0)
        .tensor("blk.0.ffn_down_exps.weight", &[32, 8, 8], TensorType::Q8_0)
        .tensor("blk.1.ffn_up_exps.weight", &[32, 8, 8], TensorType::Q8_0)
        .tensor("blk.1.ffn_down_exps.weight", &[32, 8, 8], TensorType::Q8_0)
        .tensor("blk.1.attn_q.weight", &[32, 4], TensorType::Q8_0);

    let layout = read(&gguf).unwrap();

    assert_eq!(
        layout
            .moe_layers
            .iter()
            .map(|l| l.block)
            .collect::<Vec<_>>(),
        [0]
    );
    assert!(layout.dense_blocks.is_empty());
    assert_eq!(layout.mtp_blocks, [1]);
    assert_eq!(layout.mtp_bytes, (2 * 64 + 4) * 34);
    assert_eq!(layout.resident_bytes(false), layout.dense_read_bytes);
    assert_eq!(
        layout.resident_bytes(true),
        layout.dense_read_bytes + layout.mtp_bytes
    );
    assert_eq!(layout.dense_bytes, (2 * 64 + 4) * 34);
    assert_eq!(layout.dense_read_bytes, 0);
}

#[test]
fn more_mtp_blocks_than_blocks_is_rejected() {
    let gguf = Gguf::new()
        .kv("general.architecture", "m")
        .kv("m.block_count", 1u32)
        .kv("m.nextn_predict_layers", 2u32)
        .tensor("blk.0.ffn_up.weight", &[32, 4], TensorType::Q8_0);

    assert!(matches!(read(&gguf), Err(Error::Mismatch(_))));
}
