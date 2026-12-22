//! Writes packs from synthetic GGUF files and checks every block against the
//! synthetic writer's own bytes.

use std::fs;
use std::path::{Path, PathBuf};

use hotset_model::{ModelLayout, PartKind};
use hotset_pack::{ALIGNMENT, Error, Pack, verify, write};
use hotset_synth::{Moe, TensorType, expected_byte};

fn scratch_dir(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("hotset-pack-{}-{test}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn model(dir: &Path, moe: &Moe) -> PathBuf {
    let path = dir.join("m.gguf");
    moe.gguf().write(&path).unwrap();
    path
}

/// Checks every expert's bytes in the pack file against `expected_byte`.
fn assert_blocks_hold_model_bytes(pack: &Pack, file: &[u8]) {
    for layer in &pack.layers {
        for (e, block) in (0u64..).zip(&layer.experts) {
            assert_eq!(block.offset % u64::from(pack.alignment), 0);
            for part in &layer.parts {
                let name = format!("blk.{}.ffn_{}_exps.weight", layer.block, part.kind);
                let at = usize::try_from(block.offset + part.offset).unwrap();
                for (i, &got) in (0u64..).zip(&file[at..][..usize::try_from(part.len).unwrap()]) {
                    let want = expected_byte(&name, e * part.len + i);
                    assert_eq!(got, want, "{name} expert {e} byte {i}");
                }
            }
        }
    }
}

#[test]
fn every_expert_is_one_aligned_block_of_its_model_bytes() {
    let dir = scratch_dir("blocks");
    let moe = Moe {
        blocks: 3,
        dense_leading: 1,
        down: TensorType::Q6_K,
        embd: 256,
        ff: 256,
        ..Moe::default()
    };
    let path = model(&dir, &moe);
    let out = dir.join("m.hspack");

    let pack = write(&path, &out, ALIGNMENT).unwrap();

    let file = fs::read(&out).unwrap();
    assert_eq!(Pack::parse(&file).unwrap(), pack);
    assert_eq!(Pack::open(&out).unwrap(), pack);
    assert_eq!(pack.layers.len(), 2);
    for layer in &pack.layers {
        let kinds: Vec<_> = layer.parts.iter().map(|p| p.kind).collect();
        assert_eq!(kinds, [PartKind::Gate, PartKind::Up, PartKind::Down]);
        assert_eq!(layer.experts.len(), 8);
    }
    assert_blocks_hold_model_bytes(&pack, &file);
    let done = verify(&path, &out).unwrap();
    assert_eq!(done.blocks, 16);
    assert!(!dir.join("m.hspack.tmp").exists());
}

#[test]
fn fused_and_split_models_pack_across_files() {
    let dir = scratch_dir("split");
    let moe = Moe {
        blocks: 4,
        fused_gate_up: true,
        ..Moe::default()
    };
    let paths = moe.gguf().write_split(&dir, "m", 3).unwrap();
    let out = dir.join("m.hspack");

    let pack = write(&paths[0], &out, 512).unwrap();

    assert_eq!(pack.alignment, 512);
    let kinds: Vec<_> = pack.layers[0].parts.iter().map(|p| p.kind).collect();
    assert_eq!(kinds, [PartKind::GateUp, PartKind::Down]);
    assert_blocks_hold_model_bytes(&pack, &fs::read(&out).unwrap());
    assert_eq!(verify(&paths[0], &out).unwrap().blocks, 32);
}

#[test]
fn verify_names_the_expert_and_part_of_a_changed_byte() {
    let dir = scratch_dir("flip");
    let path = model(&dir, &Moe::default());
    let out = dir.join("m.hspack");
    let pack = write(&path, &out, ALIGNMENT).unwrap();
    let mut file = fs::read(&out).unwrap();
    let down = pack.layers[1].parts.last().unwrap();
    let at = pack.layers[1].experts[5].offset + down.offset + 3;
    file[usize::try_from(at).unwrap()] ^= 1;
    fs::write(&out, &file).unwrap();

    let err = verify(&path, &out).unwrap_err();

    assert!(
        matches!(
            err,
            Error::Mismatch {
                block: 1,
                expert: 5,
                ..
            }
        ),
        "{err}"
    );
    assert!(
        err.to_string()
            .contains("down differs from the model at byte 3"),
        "{err}"
    );
}

#[test]
fn verify_refuses_a_pack_of_another_model() {
    let dir = scratch_dir("other");
    let path = model(&dir, &Moe::default());
    let out = dir.join("m.hspack");
    write(&path, &out, ALIGNMENT).unwrap();
    let other = dir.join("other.gguf");
    Moe {
        experts: 4,
        ..Moe::default()
    }
    .gguf()
    .write(&other)
    .unwrap();

    assert!(matches!(
        verify(&other, &out),
        Err(Error::Fingerprint { .. })
    ));
}

#[test]
fn check_refuses_another_model_and_a_layout_with_other_moe_blocks() {
    let dir = scratch_dir("check");
    let moe = Moe {
        blocks: 3,
        ..Moe::default()
    };
    let path = model(&dir, &moe);
    let out = dir.join("m.hspack");
    write(&path, &out, ALIGNMENT).unwrap();
    let pack = Pack::open(&out).unwrap();
    let mut layout = ModelLayout::open(&path).unwrap();
    pack.check(&layout).unwrap();

    let other = ModelLayout::from_bytes(&[&Moe::default().gguf().to_bytes()]).unwrap();
    assert!(matches!(pack.check(&other), Err(Error::Fingerprint { .. })));
    // A pack written before an MTP block was left out of the MoE layers
    // holds one layer more than the layout of the same model.
    layout.moe_layers.pop();
    let err = pack.check(&layout).unwrap_err();
    assert!(
        matches!(err, Error::Malformed(_)) && err.to_string().contains("MoE blocks [0, 1, 2]"),
        "{err}"
    );
}

#[test]
fn parse_rejects_truncated_and_edited_packs() {
    let dir = scratch_dir("parse");
    let path = model(&dir, &Moe::default());
    let out = dir.join("m.hspack");
    write(&path, &out, 512).unwrap();
    let file = fs::read(&out).unwrap();

    for len in (0..file.len()).step_by(61) {
        assert!(Pack::parse(&file[..len]).is_err(), "prefix of {len} bytes");
    }
    // Any byte of header or index changes the index hash.
    for at in [0, 9, 12, 20, 60, 70, 100] {
        let mut edited = file.clone();
        edited[at] ^= 0x40;
        assert!(Pack::parse(&edited).is_err(), "byte {at}");
    }
}

#[test]
fn write_refuses_a_bad_alignment_and_replaces_an_old_pack() {
    let dir = scratch_dir("align");
    let path = model(&dir, &Moe::default());
    let out = dir.join("m.hspack");
    for alignment in [0, 256, 3000] {
        assert!(matches!(
            write(&path, &out, alignment),
            Err(Error::Alignment(_))
        ));
    }
    fs::write(&out, b"HSPACK from an older write").unwrap();

    write(&path, &out, ALIGNMENT).unwrap();

    assert!(verify(&path, &out).is_ok());
}

#[test]
fn write_refuses_to_replace_a_file_that_is_not_a_pack() {
    let dir = scratch_dir("model-out");
    let path = model(&dir, &Moe::default());
    let before = fs::read(&path).unwrap();

    let err = write(&path, &path, ALIGNMENT).unwrap_err();

    assert!(matches!(err, Error::NotAPack(_)), "{err}");
    assert_eq!(fs::read(&path).unwrap(), before);
}

#[test]
fn write_fails_without_touching_a_file_named_like_its_temp() {
    let dir = scratch_dir("tmp-exists");
    let path = model(&dir, &Moe::default());
    let out = dir.join("m.hspack");
    let tmp = dir.join("m.hspack.tmp");
    fs::write(&tmp, b"someone else's file").unwrap();

    let err = write(&path, &out, ALIGNMENT).unwrap_err();

    assert!(
        matches!(&err, Error::Io { path, .. } if *path == tmp),
        "{err}"
    );
    assert_eq!(fs::read(&tmp).unwrap(), b"someone else's file");
    assert!(!out.exists());
}

#[test]
fn write_replaces_the_temp_an_interrupted_write_left() {
    let dir = scratch_dir("tmp-stale");
    let path = model(&dir, &Moe::default());
    let out = dir.join("m.hspack");
    // An interrupted write leaves the header gap zeroed; the header comes last.
    fs::write(dir.join("m.hspack.tmp"), [0; 4096]).unwrap();

    write(&path, &out, ALIGNMENT).unwrap();

    verify(&path, &out).unwrap();
    assert!(!dir.join("m.hspack.tmp").exists());
}

/// Copies `file`, applies `edit`, and rewrites the footer hash so the edit
/// reaches the index checks instead of failing the hash.
fn edited(file: &[u8], edit: impl FnOnce(&mut [u8])) -> Vec<u8> {
    let mut out = file.to_vec();
    edit(&mut out);
    let index_end =
        64 + usize::try_from(u64::from_le_bytes(out[48..56].try_into().unwrap())).unwrap();
    let footer = out.len() - 40;
    let hash = blake3::hash(&out[..index_end]);
    out[footer..footer + 32].copy_from_slice(hash.as_bytes());
    out
}

fn put(file: &mut [u8], at: usize, value: &[u8]) {
    file[at..at + value.len()].copy_from_slice(value);
}

#[test]
fn parse_rejects_inconsistent_indexes_with_a_valid_hash() {
    let dir = scratch_dir("index");
    let path = model(&dir, &Moe::default());
    let out = dir.join("m.hspack");
    let pack = write(&path, &out, 512).unwrap();
    let file = fs::read(&out).unwrap();
    assert_eq!(Pack::parse(&edited(&file, |_| ())).unwrap(), pack);

    let layer0 = 64 + 4 + 8 * pack.classes.len() + 4;
    let parts0 = layer0 + 16;
    let entries0 = parts0 + 24 * pack.layers[0].parts.len();
    let first = pack.layers[0].experts[0].offset;
    // Each edit (bytes written at an offset) and the reason parse must give.
    let cases = [
        ("reserved header field", 10, 1u16.to_le_bytes().to_vec()),
        (
            "increasing block order",
            layer0,
            99u32.to_le_bytes().to_vec(),
        ),
        ("size class 7", layer0 + 4, 7u32.to_le_bytes().to_vec()),
        ("back to back", parts0 + 8, 8u64.to_le_bytes().to_vec()),
        ("unaligned", entries0, (first + 8).to_le_bytes().to_vec()),
        (
            "out of bounds",
            entries0,
            (1u64 << 40).to_le_bytes().to_vec(),
        ),
        ("overlap", entries0 + 40, first.to_le_bytes().to_vec()),
    ];
    for (reason, at, value) in cases {
        let err = Pack::parse(&edited(&file, |f| put(f, at, &value))).unwrap_err();
        assert!(
            matches!(err, Error::Malformed(_)) && err.to_string().contains(reason),
            "{reason}: {err}"
        );
    }
}
