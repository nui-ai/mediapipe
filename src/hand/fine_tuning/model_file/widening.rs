//! Extends the bundled TFLite graph with the additional metric feature path.

use super::{FEATURE_TENSOR, FlatBuffer, INVALID_MODEL, Vector};
use half::f16;

const POOL_AXES: u32 = 1;
const METRIC_OUTPUT: u32 = 166;
const EXTRA_TENSORS: usize = 12;
const EXTRA_OPERATORS: usize = 8;
const EXTRA_BUFFERS: usize = 4;

/// Adds gather, depthwise/ReLU6, mean, and a linear contribution to the existing metric output.
pub(in super::super) fn append_metric_features(
    original: &[u8], channels: &[u32], [filters, bias, head]: [&[f32]; 3],
) -> Result<Vec<u8>, String> {
    let source = FlatBuffer(original);
    let root = source.indirect(0).ok_or(INVALID_MODEL)?;
    let subgraphs = source.vector(root, 2).ok_or(INVALID_MODEL)?;
    let subgraph = source.indirect(subgraphs.at(0).ok_or(INVALID_MODEL)?).ok_or(INVALID_MODEL)?;
    let codes = source.vector(root, 1).ok_or(INVALID_MODEL)?;
    let buffers = source.vector(root, 4).ok_or(INVALID_MODEL)?;
    let tensors = source.vector(subgraph, 0).ok_or(INVALID_MODEL)?;
    let operators = source.vector(subgraph, 3).ok_or(INVALID_MODEL)?;
    let reference = |table, field| source.field(table, field).and_then(|slot| source.indirect(slot));
    let old_metric = source.indirect(operators.at(164).ok_or(INVALID_MODEL)?).ok_or(INVALID_MODEL)?;
    let old_metric_output = source.vector(old_metric, 2).and_then(|v| v.at(0)).ok_or(INVALID_MODEL)?;

    // Offset vectors can only point forward. Put the new root and vectors before the original model
    // so they can reference existing tables in place, as well as the tables appended at the end.
    let mut output = Writer(b"\0\0\0\0TFL3".to_vec());
    let version = source.field(root, 0).and_then(|at| source.u32(at)).ok_or(INVALID_MODEL)?;
    let metadata = [3, 5, 6, 7].map(|field| reference(root, field));
    let new_root = output.table(&[
        Some(version), Some(0), Some(0), metadata[0].map(|_| 0), Some(0),
        metadata[1].map(|_| 0), metadata[2].map(|_| 0), metadata[3].map(|_| 0),
    ]);
    output.offset(0, new_root);
    let subgraph_vector = output.vector(&[0]);
    output.field_offset(new_root, 2, subgraph_vector);
    let name = reference(subgraph, 4);
    let debug_index = source.field(subgraph, 5).and_then(|at| source.u32(at));
    let new_graph = output.table(&[Some(0), Some(0), Some(0), Some(0), name.map(|_| 0), debug_index]);
    output.offset(subgraph_vector + 4, new_graph);

    let mut reserve = |old: Vector, extra, owner, field| {
        let new = output.vector(&vec![0; old.len + extra]);
        output.field_offset(owner, field, new);
        new
    };
    let new_codes = reserve(codes, 1, new_root, 1);
    let new_buffers = reserve(buffers, EXTRA_BUFFERS, new_root, 4);
    let new_tensors = reserve(tensors, EXTRA_TENSORS, new_graph, 0);
    let new_operators = reserve(operators, EXTRA_OPERATORS, new_graph, 3);

    output.align(16, 0);
    let original_start = output.0.len();
    output.0.extend_from_slice(original);
    for (old, new) in [(codes, new_codes), (buffers, new_buffers), (tensors, new_tensors), (operators, new_operators)] {
        for index in 0..old.len {
            let target = source.indirect(old.at(index).unwrap()).ok_or(INVALID_MODEL)?;
            output.vector_offset(new, index, original_start + target);
        }
    }
    for (field, target) in [3, 5, 6, 7].into_iter().zip(metadata) {
        if let Some(at) = target { output.field_offset(new_root, field, original_start + at); }
    }
    for (field, target) in [(1, reference(subgraph, 1)), (2, reference(subgraph, 2)), (4, name)] {
        if let Some(at) = target { output.field_offset(new_graph, field, original_start + at); }
    }

    // Schema enum values. The other opcode indices already exist in the bundled graph.
    let gather_code = output.table(&[Some(36), None, Some(1), Some(36)]);
    output.vector_offset(new_codes, codes.len, gather_code);
    let gather_code_index = codes.len as u32;

    let n = channels.len() as u32;
    let hwc = [1, 7, 7, n];
    let filter_shape = [1, 3, 3, n];
    let head_shape = [63, n];
    let channel_bytes: Vec<u8> = channels.iter().flat_map(|&channel| channel.to_le_bytes()).collect();
    for (index, data) in [channel_bytes, float16_bytes(filters)?, float16_bytes(bias)?, float16_bytes(head)?]
        .into_iter().enumerate()
    {
        let table = output.table(&[Some(0)]);
        let data = output.bytes(&data);
        output.field_offset(table, 0, data);
        output.vector_offset(new_buffers, buffers.len + index, table);
    }
    let buffer = |index| buffers.len as u32 + index;
    let shapes = [
        (&[n][..], 2, buffer(0)), (&hwc, 0, 0), (&filter_shape, 1, buffer(1)), (&filter_shape, 0, 0),
        (&[n], 1, buffer(2)), (&[n], 0, 0), (&hwc, 0, 0), (&[1, n], 0, 0),
        (&head_shape, 1, buffer(3)), (&head_shape, 0, 0), (&[1, 63], 0, 0), (&[1, 63], 0, 0),
    ];
    for (index, (shape, data_type, buffer)) in shapes.into_iter().enumerate() {
        let table = output.table(&[Some(0), Some(data_type), Some(buffer)]);
        let shape = output.vector(shape);
        output.field_offset(table, 0, shape);
        output.vector_offset(new_tensors, tensors.len + index, table);
    }
    let [ids, gathered, weights16, weights32, bias16, bias32, convolved, pooled, head16, head32, correction, metric] =
        std::array::from_fn(|index| (tensors.len + index) as u32);
    output.write(original_start + old_metric_output, metric);
    let ops: [(u32, &[u32], u32, u32, &[u32]); EXTRA_OPERATORS] = [
        (gather_code_index, &[FEATURE_TENSOR, ids], gathered, 23, &[3]),
        (6, &[weights16], weights32, 0, &[]),
        (6, &[bias16], bias32, 0, &[]),
        (1, &[gathered, weights32, bias32], convolved, 2, &[0, 1, 1, 1, 3]),
        (3, &[convolved, POOL_AXES], pooled, 27, &[]),
        (6, &[head16], head32, 0, &[]),
        (4, &[pooled, head32, u32::MAX], correction, 8, &[]),
        (2, &[metric, correction], METRIC_OUTPUT, 11, &[]),
    ];
    for (index, (opcode, inputs, result, kind, options)) in ops.into_iter().enumerate() {
        let has_options = (kind != 0).then_some(0);
        let table = output.table(&[Some(opcode), Some(0), Some(0), Some(kind), has_options]);
        let inputs = output.vector(inputs);
        let results = output.vector(&[result]);
        output.field_offset(table, 1, inputs);
        output.field_offset(table, 2, results);
        if has_options.is_some() {
            let options = output.table(&options.iter().copied().map(Some).collect::<Vec<_>>());
            output.field_offset(table, 4, options);
        }
        output.vector_offset(new_operators, operators.len + index, table);
    }
    Ok(output.0)
}

/// Encodes weights in the same format as the bundled parameters.
fn float16_bytes(weights: &[f32]) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::with_capacity(weights.len() * 2);
    for &value in weights {
        let half = f16::from_f32(value);
        if !half.is_finite() { return Err("widened layer parameter is outside the finite float16 range".to_owned()); }
        bytes.extend(half.to_le_bytes());
    }
    Ok(bytes)
}

/// Writes the small set of FlatBuffer fields used by the extra operations.
struct Writer(Vec<u8>);

impl Writer {
    fn align(&mut self, alignment: usize, leading: usize) {
        let padding = (alignment - (self.0.len() + leading) % alignment) % alignment;
        self.0.resize(self.0.len() + padding, 0);
    }

    fn write(&mut self, at: usize, value: u32) { self.0[at..at + 4].copy_from_slice(&value.to_le_bytes()); }

    fn offset(&mut self, from: usize, to: usize) { self.write(from, (to - from) as u32); }

    fn field_offset(&mut self, table: usize, field: usize, to: usize) { self.offset(table + 4 * (field + 1), to); }

    fn vector_offset(&mut self, vector: usize, index: usize, to: usize) { self.offset(vector + 4 * (index + 1), to); }

    /// Writes a table with four-byte slots, including little-endian scalar fields smaller than a slot.
    fn table(&mut self, fields: &[Option<u32>]) -> usize {
        self.align(2, 0);
        let vtable = self.0.len();
        self.0.extend(((fields.len() as u16 + 2) * 2).to_le_bytes());
        self.0.extend(((fields.len() as u16 + 1) * 4).to_le_bytes());
        for (index, field) in fields.iter().enumerate() {
            let slot = if field.is_some() { (index as u16 + 1) * 4 } else { 0 };
            self.0.extend(slot.to_le_bytes());
        }
        self.align(4, 0);
        let table = self.0.len();
        self.0.extend(((table - vtable) as u32).to_le_bytes());
        for value in fields { self.0.extend(value.unwrap_or(0).to_le_bytes()); }
        table
    }

    fn vector(&mut self, values: &[u32]) -> usize {
        self.align(4, 0);
        let at = self.0.len();
        self.0.extend((values.len() as u32).to_le_bytes());
        for value in values { self.0.extend(value.to_le_bytes()); }
        at
    }

    fn bytes(&mut self, data: &[u8]) -> usize {
        self.align(16, 4);
        let at = self.0.len();
        self.0.extend((data.len() as u32).to_le_bytes());
        self.0.extend(data);
        at
    }
}
