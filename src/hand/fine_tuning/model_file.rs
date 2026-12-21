//! Reads and edits the metric head and final depthwise convolution in the bundled hand model's FlatBuffer.

mod widening;
pub(super) use widening::append_metric_features;

use std::ops::Range;

use half::f16;

const INVALID_MODEL: &str = "unexpected layout in the MediaPipe Full hand landmark model";
const FEATURE_TENSOR: u32 = 158;
const FIRST_TRAINABLE_OPERATOR: u32 = 149;

/// Stores the original graph and the locations needed to cut or update it.
pub(super) struct ModelFile {
    bytes: Vec<u8>,
    operators: usize,
    outputs: usize,
    weights: [Range<usize>; 4],
}

impl ModelFile {
    /// Checks the known graph boundary and locates the float16 parameter buffers.
    pub(super) fn new(bytes: Vec<u8>) -> Result<Self, String> {
        Self::locate(bytes).ok_or_else(|| INVALID_MODEL.to_owned())
    }

    /// Borrows the exact input file used to initialize both training and inference.
    pub(super) fn original_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Returns a graph ending at the input to the final depthwise convolution.
    pub(super) fn frozen_prefix(&self) -> Vec<u8> {
        let mut bytes = self.bytes.clone();
        // Shortening a FlatBuffer vector leaves its unused bytes unreferenced.
        bytes[self.operators..self.operators + 4]
            .copy_from_slice(&FIRST_TRAINABLE_OPERATOR.to_le_bytes());
        bytes[self.outputs..self.outputs + 4].copy_from_slice(&1_u32.to_le_bytes());
        bytes[self.outputs + 4..self.outputs + 8].copy_from_slice(&FEATURE_TENSOR.to_le_bytes());
        bytes
    }

    /// Loads depthwise weights, depthwise bias, metric head weights, and metric head bias.
    pub(super) fn weights(&self) -> [Vec<f32>; 4] {
        self.weights.clone().map(|range| {
            self.bytes[range]
                .chunks_exact(2)
                .map(|bytes| f16::from_le_bytes([bytes[0], bytes[1]]).to_f32())
                .collect()
        })
    }

    /// Returns a complete inference model with the trained weights stored as float16.
    pub(super) fn with_weights(&self, weights: [Vec<f32>; 4]) -> Result<Vec<u8>, String> {
        let mut bytes = self.bytes.clone();
        for (range, values) in self.weights.clone().into_iter().zip(weights) {
            if range.len() != values.len() * 2 {
                return Err("incorrect number of trained model parameters".to_owned());
            }
            for (slot, value) in bytes[range].chunks_exact_mut(2).zip(values) {
                let value = f16::from_f32(value);
                if !value.is_finite() {
                    return Err(
                        "trained model parameter is outside the finite float16 range".to_owned(),
                    );
                }
                slot.copy_from_slice(&value.to_le_bytes());
            }
        }
        Ok(bytes)
    }

    /// Locates schema fields and verifies the tensors and operators used at the cut.
    fn locate(bytes: Vec<u8>) -> Option<Self> {
        let graph = FlatBuffer(&bytes);
        if bytes.get(4..8)? != b"TFL3" {
            return None;
        }
        // Field positions follow TensorFlow Lite's schema.fbs.
        let root = graph.indirect(0)?;
        let subgraphs = graph.vector(root, 2)?;
        if subgraphs.len != 1 {
            return None;
        }
        let subgraph = graph.indirect(subgraphs.at(0)?)?;
        let tensors = graph.vector(subgraph, 0)?;
        let outputs = graph.vector(subgraph, 2)?;
        let operators = graph.vector(subgraph, 3)?;
        let buffers = graph.vector(root, 4)?;
        let opcodes = graph.vector(root, 1)?;
        if !graph.indices_equal(outputs, &[165, 164, 162, 166]) || operators.len != 165 {
            return None;
        }
        // Builtin operator numbers and dequantized tensor indices from the bundled graph.
        for (index, opcode, inputs, output) in [
            (146, 3, &[157, 178, 255][..], 158),
            (147, 6, &[103][..], 210),
            (148, 6, &[34][..], 215),
            (149, 4, &[158, 210, 215][..], 159),
            (150, 40, &[159, 1][..], 160),
            (162, 6, &[41][..], 179),
            (163, 6, &[2][..], 216),
            (164, 9, &[160, 179, 216][..], 166),
        ] {
            let operator = graph.indirect(operators.at(index)?)?;
            let code_index = graph
                .field(operator, 0)
                .map_or(Some(0), |field| graph.u32(field))? as usize;
            let code = graph.indirect(opcodes.at(code_index)?)?;
            if graph
                .field(code, 0)
                .and_then(|field| bytes.get(field))
                .copied()?
                != opcode
                || !graph.indices_equal(graph.vector(operator, 1)?, inputs)
                || !graph.indices_equal(graph.vector(operator, 2)?, &[output])
            {
                return None;
            }
        }
        let weights = [
            (103, &[1, 3, 3, 1152][..]),
            (34, &[1152][..]),
            (41, &[63, 1152][..]),
            (2, &[63][..]),
        ]
        .map(|(index, dimensions)| {
            let tensor = graph.indirect(tensors.at(index)?)?;
            if !graph.indices_equal(graph.vector(tensor, 0)?, dimensions)
                || bytes.get(graph.field(tensor, 1)?) != Some(&1)
            // FLOAT16
            {
                return None;
            }
            let buffer_index = graph.u32(graph.field(tensor, 2)?)? as usize;
            let buffer = graph.indirect(buffers.at(buffer_index)?)?;
            let data = graph.vector(buffer, 0)?;
            let range = data.header + 4..data.header + 4 + data.len;
            bytes.get(range.clone())?;
            (data.len == dimensions.iter().product::<u32>() as usize * 2).then_some(range)
        });
        let [a, b, c, d] = weights;
        Some(Self {
            bytes,
            operators: operators.header,
            outputs: outputs.header,
            weights: [a?, b?, c?, d?],
        })
    }
}

/// Reads the few FlatBuffer field types used by the hand landmark checkpoint.
struct FlatBuffer<'a>(&'a [u8]);

/// Locates a FlatBuffer vector whose elements are indices or table offsets.
#[derive(Clone, Copy)]
struct Vector {
    header: usize,
    len: usize,
}

impl Vector {
    /// Returns the byte position of a four-byte element.
    fn at(self, index: usize) -> Option<usize> {
        (index < self.len).then(|| self.header + 4 + index * 4)
    }
}

impl FlatBuffer<'_> {
    /// Reads a little-endian scalar or relative offset.
    fn u32(&self, at: usize) -> Option<u32> {
        Some(u32::from_le_bytes(self.0.get(at..at + 4)?.try_into().ok()?))
    }

    /// Resolves a forward offset from its own address.
    fn indirect(&self, at: usize) -> Option<usize> {
        at.checked_add(self.u32(at)? as usize)
    }

    /// Reads a table's field location by following its signed vtable offset.
    fn field(&self, table: usize, index: usize) -> Option<usize> {
        let vtable = table.checked_add_signed(-(self.u32(table)? as i32 as isize))?;
        let read = |at| Some(u16::from_le_bytes(self.0.get(at..at + 2)?.try_into().ok()?));
        let entry = 4 + index * 2;
        if entry + 2 > read(vtable)? as usize {
            return None;
        }
        let offset = read(vtable + entry)? as usize;
        (offset != 0).then_some(table + offset)
    }

    /// Reads a vector's location and element count.
    fn vector(&self, table: usize, index: usize) -> Option<Vector> {
        let header = self.indirect(self.field(table, index)?)?;
        Some(Vector {
            header,
            len: self.u32(header)? as usize,
        })
    }

    /// Checks the complete order of a vector of tensor indices or dimensions.
    fn indices_equal(&self, vector: Vector, expected: &[u32]) -> bool {
        vector.len == expected.len()
            && expected.iter().enumerate().all(|(index, &value)| {
                vector.at(index).and_then(|offset| self.u32(offset)) == Some(value)
            })
    }
}
