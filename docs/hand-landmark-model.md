# MediaPipe Full hand-landmark model

[`hand_landmark_full.tflite`](../mediapipe/modules/hand_landmark/hand_landmark_full.tflite)
estimates landmarks for one hand from a prepared crop. The tracker selects the
crop using a palm detection or a tracking rectangle from the preceding frame.
The palm detector runs as a separate model.
[Hand landmark crops across frames](hand-landmark-crops.md) · [Tracker and landmark model](../src/hand.rs)

## Model inputs and outputs

The input is one `float32` tensor of shape `[1, 224, 224, 3]` with RGB values in
`[0, 1]`. The tracker samples a square from the rotated hand rectangle. The
outputs are `float32` tensors in the order shown below.
[Crop sampling and output decoding](../src/hand.rs#L224)

| Tensor | Shape | Meaning |
| --- | --- | --- |
| `Identity` | `[1, 63]` | 21 XYZ landmarks in the crop's screen coordinate system. X and Y are in crop pixels, and Z is relative depth. |
| `Identity_1` | `[1, 1]` | Sigmoid score for hand presence in the crop. |
| `Identity_2` | `[1, 1]` | Sigmoid score for left-handedness under the model's mirrored-image convention. |
| `Identity_3` | `[1, 63]` | 21 XYZ landmarks in meters relative to the hand. |

The tracker removes crop padding and projects the screen landmarks into the
source image. It rotates the metric landmarks in the image plane to undo the
crop rotation. [Coordinate projection](../src/roi.rs#L61) · [MediaPipe Hands output conventions](https://chuoling.github.io/mediapipe/solutions/hands.html#output)

## Layer topology

The model uses a convolutional stem, 15 MobileNetV2-style inverted residual
blocks, and two final convolutions. A typical block uses a 1 × 1 expansion, a
depthwise convolution, and a linear 1 × 1 projection. The first block skips the
expansion. ReLU6 follows the stem, the expansions, and the depthwise convolutions.
The first block of each stage that reduces spatial resolution uses stride 2.
Nine blocks add their input to the projected output through a skip connection.

| Stage | Output shape, height × width × channels | Layers | Weights and biases |
| --- | --- | --- | ---: |
| Stem | 112 × 112 × 24 | 3 × 3 convolution, stride 2 | 672 |
| 112-pixel stage | 112 × 112 × 16 | 1 block, 3 × 3 depthwise kernel, no channel expansion | 640 |
| 56-pixel stage | 56 × 56 × 24 | 2 blocks, 3 × 3 depthwise kernels | 11,808 |
| 28-pixel stage | 28 × 28 × 40 | 2 blocks, 5 × 5 depthwise kernels | 38,864 |
| 14-pixel stage | 14 × 14 × 80 | 3 blocks, 3 × 3 depthwise kernels | 195,840 |
| 14-pixel stage | 14 × 14 × 112 | 3 blocks, 5 × 5 depthwise kernels | 442,800 |
| 7-pixel stage | 7 × 7 × 192 | 4 blocks, 5 × 5 depthwise kernels | 1,643,616 |
| Final channel expansion | 7 × 7 × 1,152 | 1 × 1 convolution from 192 to 1,152 channels, followed by ReLU6 | 222,336 |
| Final depthwise convolution | 7 × 7 × 1,152 | One 3 × 3 filter and one bias per channel, followed by ReLU6 | 11,520 |
| Global average pool | 1,152 | Averages each channel over the 7 × 7 grid | 0 |
| Screen landmark head | 63 | Fully connected regression layer for 21 XYZ triples in crop coordinates | 72,639 |
| Hand presence head | 1 | Fully connected binary classifier followed by sigmoid | 1,153 |
| Handedness head | 1 | Fully connected binary classifier followed by sigmoid | 1,153 |
| Metric landmark head | 63 | Fully connected regression layer for 21 XYZ triples in metric hand coordinates | 72,639 |
| **Total** | | | **2,715,680** |

All four heads take the same 1,152 pooled features as input. Fine-tuning may currently
update the metric landmark head, the final shared depthwise convolution, or both.
Updating the shared convolution can change the inputs to all four heads.
[Fine-tuning implementation](../src/hand/fine_tuning.rs)

The counts come from decoding the bundled checkpoint with `flatc` and summing
the sizes of the convolution and linear weight and bias tensors, including zero
entries. The graph converts those `float16` constants to `float32`. The
convolutions and linear layers account for 330,968,800 multiply-adds (MACs) per
crop. [TensorFlow Lite schema](https://raw.githubusercontent.com/tensorflow/tensorflow/5329ec8dd396487982ef3e743f98c0195af39a6b/tensorflow/compiler/mlir/lite/schema/schema.fbs)

## Pruning unused parameters

All four heads read the same 504 of the 1,152 pooled channels. The other 648 have
zero weights into every head. Removing those channels from the final two
convolutions and the heads removes **214,488 weights and biases** from the model.
The broader variants also remove expansion channels whose weights into the
following projection are all zero.

Each pruned copy matched all four original outputs exactly on 32 inputs from
the [test fixture](../testdata/hand.jpg) and random crops. The December 11, 2026
measurements used one i7-14700 performance core and one XNNPACK thread. Each
time is the median of the per-round means for warmed inference on a prepared crop.

| Variant | Parameters removed | MACs removed | First run (ms) | Follow-up (ms) |
| --- | ---: | ---: | ---: | ---: |
| Original | 0 | 0% | 9.22 | 9.09 |
| Remove the final 648 channels | 214,488 | 2.0% | 8.99 | — |
| Also prune the last three 7 × 7 residual blocks | 809,205 | 10.7% | 7.99 | 8.10 |
| Same 7 × 7 pruning with channel counts rounded up to multiples of 16 | 797,104 | 10.6% | — | 7.97 |
| Prune eligible channels throughout the model | 827,735 | 11.9% | 8.13 | — |
