//! The routing trace of one handle: what the engine routed, grouped into
//! the micro-batches it ran.

use std::path::Path;

use hotset_model::ModelLayout;
use hotset_trace::{LayerMeta, Meta, Phase, Provenance, Sequence, Tokens, Trace, hst};

/// Tokens the trace keeps at least once more were routed: a server routes
/// without end, and a plan needs a few thousand decode tokens. It holds up
/// to twice as many, 42 MiB on Qwen4-35B-A3B's 40 layers of 8 experts.
pub const KEEP: usize = 1 << 15;

/// Collects routed expert ids per micro-batch and keeps the batches whose
/// layers all routed the same tokens, the newest [`KEEP`] to `2 * KEEP`.
pub struct Recorder {
    meta: Meta,
    tokens: Tokens,
    /// Token count and ids of the current micro-batch per layer.
    step: Vec<Option<(usize, Vec<u16>)>>,
    last_layer: Option<usize>,
    ubatch: u32,
    pos: u32,
    skipped: u64,
}

impl Recorder {
    /// An empty trace of one sequence on `layout`.
    pub fn new(layout: &ModelLayout) -> Self {
        let mut meta = Meta::for_model(layout, Provenance::Runtime, "hotset-capi".into());
        meta.sequences = vec![Sequence::default()];
        let layers = meta.layers.len();
        Self {
            meta,
            tokens: Tokens::new(layers),
            step: vec![None; layers],
            last_layer: None,
            ubatch: 0,
            pos: 0,
            skipped: 0,
        }
    }

    /// Width and expert count of MoE layer `layer`.
    pub fn layer(&self, layer: usize) -> LayerMeta {
        self.meta.layers[layer]
    }

    /// Tokens kept so far, the current micro-batch left out.
    pub fn tokens(&self) -> u64 {
        self.tokens.len() as u64
    }

    /// Micro-batches left out because their layers routed different token
    /// counts.
    pub fn skipped(&self) -> u64 {
        self.skipped
    }

    /// Adds one layer's routing of `rows` tokens to the current
    /// micro-batch; a layer at or before the last one starts the next.
    pub fn record(&mut self, layer: usize, rows: usize, ids: Vec<u16>) {
        if self.last_layer.is_some_and(|last| layer <= last) {
            self.flush();
        }
        self.step[layer] = Some((rows, ids));
        self.last_layer = Some(layer);
    }

    /// Moves the current micro-batch into the trace when every layer routed
    /// the same tokens. With output pruning the last layer of a prompt
    /// batch sees fewer tokens, and which ones is unknown here.
    fn flush(&mut self) {
        let step = std::mem::replace(&mut self.step, vec![None; self.meta.layers.len()]);
        self.last_layer = None;
        if step.iter().all(Option::is_none) {
            return;
        }
        let rows = step[0].as_ref().map(|s| s.0);
        if !step.iter().all(|s| s.as_ref().map(|s| s.0) == rows) {
            // The widest layer saw every token of the batch.
            let tokens = step.iter().flatten().map(|s| s.0).max().unwrap_or(0);
            self.pos += u32::try_from(tokens).expect("batch sizes fit u32");
            self.skipped += 1;
            self.ubatch += 1;
            return;
        }
        let rows = rows.expect("every layer routed");
        let phase = if rows == 1 {
            Phase::Decode
        } else {
            Phase::Prefill
        };
        // Before the push, so a batch across the bound never grows the
        // columns past it.
        let len = self.tokens.len();
        if len + rows >= 2 * KEEP {
            self.drop_oldest((len + rows - KEEP).min(len));
        }
        for t in 0..rows {
            self.tokens.push(
                0,
                self.pos,
                phase,
                self.ubatch,
                step.iter().zip(&self.meta.layers).map(|(s, l)| {
                    let k = l.top_k as usize;
                    &s.as_ref().expect("every layer routed").1[t * k..(t + 1) * k]
                }),
            );
            self.pos += 1;
        }
        self.ubatch += 1;
    }

    /// Drops the `n` oldest tokens, a whole drained half at a time so each
    /// token moves at most once.
    fn drop_oldest(&mut self, n: usize) {
        let t = &mut self.tokens;
        t.seq.drain(..n);
        t.pos.drain(..n);
        t.phase.drain(..n);
        t.ubatch.drain(..n);
        for (column, layer) in t.experts.iter_mut().zip(&self.meta.layers) {
            column.drain(..n * layer.top_k as usize);
        }
    }

    /// Ends the current micro-batch and writes every token kept so far as
    /// an `.hst` trace.
    pub fn write(&mut self, path: &Path) -> Result<(), hotset_trace::Error> {
        self.flush();
        let trace = Trace {
            meta: self.meta.clone(),
            tokens: std::mem::take(&mut self.tokens),
        };
        let written = hst::write(path, &trace);
        self.tokens = trace.tokens;
        written
    }
}
