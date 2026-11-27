# Procrustes bootstrapping in Face Geometry

This document explains why MediaPipe's Face Geometry conversion invokes the
weighted Procrustes solver three times for one accepted face-landmark result.
It focuses on the dependency between relative neural-network depth, perspective
unprojection, scale estimation, and the final face pose. The broader coordinate
and model semantics are documented in
[`FACE_LANDMARK_GEOMETRY.md`](../FACE_LANDMARK_GEOMETRY.md).

## The problem being bootstrapped

The face-landmark model returns image-normalized X/Y and relative Z. X and Y
locate points in the input image. Z describes learned surface depth, uses
approximately the same scale as normalized X, and has an arbitrary common
offset. It is not an absolute distance from the camera.

A perspective reconstruction needs an absolute depth for every landmark before
it can move the landmark's near-plane X/Y position along its camera ray. That
creates a circular dependency:

```text
perspective X/Y reconstruction needs absolute depth
              ^
              |
absolute depth scale is inferred from reconstructed face size
              ^
              |
reconstructed face size depends on perspective X/Y reconstruction
```

Face Geometry breaks this cycle with two scale-estimation passes. It first
obtains a weak-perspective scale without unprojecting X/Y. That scale permits a
provisional perspective reconstruction. A second fit measures the residual
scale error in that provisional result. The product of both scales produces the
final reconstruction, after which a third fit obtains the pose delivered to the
caller.

This is a fixed two-pass bootstrap, not an iterative optimizer which repeats
until a convergence threshold is reached.

## Inputs and notation

For one face, let:

- $C_i$ be canonical face vertex $i$, in the canonical mesh's centimetre
  coordinate system;
- $S_i=(x_i,y_i,z_i)$ be normalized screen landmark $i$, where $z_i$ is
  relative depth rather than camera distance;
- $w_i$ be the configured Procrustes influence weight for vertex $i$; and
- $n$ be the virtual camera's near distance.

The configured weight vector has one entry for each of the 468 canonical
vertices. The current landmark fitting asset assigns nonzero weights to 33
vertices. All other vertices have weight zero and do not affect any of the
three Procrustes fits. The mean Z offset described below is nevertheless
calculated across all 468 landmarks.

Every Procrustes invocation solves for the similarity transform

```math
T(C_i)=sRC_i+t
```

which minimizes

```math
\sum_i w_i\left\lVert sRC_i+t-Q_i\right\rVert^2.
```

Here $Q_i$ is the target point cloud for that particular invocation, $s$ is
one uniform scale, $R$ is a proper 3D rotation without reflection, and $t$
is translation. The solver always computes all three components. When the
GeometryPipeline needs only scale, `EstimateScale` discards rotation and
translation and extracts $s$ as the norm of the transform matrix's first
linear column. Because that block is $sR$ and each rotation column has unit
length, this norm equals the uniform scale.

Solving a complete aligned similarity transform matters even for the first two
scale estimates. A direct face-width ratio would mix scale with head rotation,
translation, and the choice of two individual landmarks. The weighted fit
estimates scale after accounting for rotation and translation across the
configured fitting vertices.

## Step 1: map screen landmarks onto the near plane

The virtual camera's vertical field of view and near distance determine the
near-plane height. The input frame's aspect ratio determines its width. Let the
resulting bounds be `left`, `right`, `bottom`, and `top`.

`ProjectXY` maps normalized screen coordinates onto those bounds. For a
top-left image origin it first replaces Y with $1-Y$, because the virtual
metric coordinate system uses upward-growing Y. It then computes the equivalent
of:

```math
p_{x,i}=left+x_i(right-left)
```

```math
p_{y,i}=bottom+(1-y_i)(top-bottom)
```

```math
p_{z,i}=z_i(right-left).
```

Z receives the near plane's horizontal scale because the landmark model defines
relative Z in the same weak-perspective scale as X. At this point X/Y describe
near-plane positions, while Z still contains only relative depth.

The converter records the unweighted mean

```math
\bar p_z=\frac{1}{468}\sum_i p_{z,i}.
```

Subtracting this value later removes the network output's arbitrary common
depth offset while preserving the relative differences between landmarks.

## Procrustes fit 1: obtain the bootstrap scale

The first target cloud contains near-plane X/Y and relative Z. The converter
negates Z once to change from the screen landmark convention to the
right-handed runtime metric convention:

```math
P_i^{RH}=\left(p_{x,i},p_{y,i},-p_{z,i}\right).
```

It then solves

```math
T_1=\operatorname{Procrustes}(C,P^{RH},w).
```

The solver produces a complete similarity transform $(s_1,R_1,t_1)$, but the
converter retains only $s_1$. This scale primarily represents how small the
runtime face appears on the near plane compared with the canonical face.
Rotation and translation are solved so that their effects do not have to be
misrepresented as scale; their fitted values are not used afterward.

No perspective unprojection occurs before this fit. Unprojection would require
the absolute depths which this first scale exists to approximate.

## Construct the provisional metric cloud

Starting again from the original projected landmarks, the converter computes
a provisional estimate of camera depth for every point:

```math
d_i(s_1)=\frac{p_{z,i}-\bar p_z+n}{s_1}.
```

This operation has three distinct parts:

1. $p_{z,i}-\bar p_z$ retains the learned relative surface depth while
   removing its arbitrary common offset.
2. Adding $n$ supplies the nonzero near-plane reference needed by perspective
   geometry.
3. Dividing the complete numerator by $s_1$ converts apparent near-plane size
   into provisional runtime depth in the canonical metric scale.

For a landmark whose relative Z equals the mean, the provisional depth is

```math
d_{mean}=\frac{n}{s_1}.
```

Thus a smaller apparent face scale implies a larger provisional camera
distance. This relationship depends on the canonical face size and virtual
camera field of view; it is not an independently measured physical distance.

The converter then perspective-unprojects near-plane X/Y with similar triangles:

```math
m_{x,i}=p_{x,i}\frac{d_i}{n},\qquad
m_{y,i}=p_{y,i}\frac{d_i}{n}.
```

It negates depth when crossing into the right-handed runtime convention, giving
the provisional target point

```math
M_i(s_1)=\left(m_{x,i},m_{y,i},-d_i(s_1)\right).
```

## Procrustes fit 2: measure the residual scale error

The second invocation fits the same canonical vertices with the same weights to
the provisional metric cloud:

```math
T_2=\operatorname{Procrustes}(C,M(s_1),w).
```

It again computes scale, rotation, and translation, while the converter retains
only the scale $s_2$. If the first bootstrap reconstructed the face at exactly
the canonical scale, $s_2$ should be near one. Perspective effects, relative
depth, and the approximate first fit can instead leave the provisional cloud
uniformly too large or too small. $s_2$ represents that multiplicative
residual.

The total conversion scale is therefore

```math
s_{total}=s_1s_2.
```

The pipeline does not transform the provisional cloud in place for the final
result. It starts again from the original near-plane coordinates and recomputes
depth and unprojection with $s_{total}$. This avoids compounding the preceding
coordinate transformations:

```math
M_i^{final}=M_i(s_1s_2).
```

## Procrustes fit 3: retain the face pose

The third invocation fits the canonical face to the final runtime metric cloud:

```math
T_{pose}=\operatorname{Procrustes}(C,M^{final},w).
```

Unlike the first two invocations, the GeometryPipeline retains this complete
similarity transform. Its uniform scale, proper rotation, and translation map
canonical-local homogeneous column vectors into the virtual camera's runtime
metric coordinate system. The Rust API names this value `FacePoseTransform`;
the current yaw calculation uses its rotation component.

The pipeline also applies the inverse transform to every final runtime landmark:

```math
L_i=T_{pose}^{-1}M_i^{final}.
```

The resulting $L_i$ values form the face-specific mesh in the canonical
face's local coordinate frame. Applying $T_{pose}$ places that mesh back into
runtime metric space. This inverse alignment removes global scale, rotation,
and translation; it does not replace the landmarks with canonical vertices.
Expression deformation, personal face shape, inference errors, and other
per-landmark residuals therefore remain in the local mesh.

The full `FaceGeometry` result contains this mesh together with $T_{pose}$.
The graph-free `FaceGeometryEstimator` currently carries only $T_{pose}$
through the face C ABI because Core's current consumer needs pose rather than a
second 468-point mesh.

## What the three fits contribute

| Invocation | Target cloud | Complete solve performed | Value retained by the converter |
| --- | --- | --- | --- |
| First | Near-plane X/Y with relative Z | Scale, rotation, translation | Initial depth-conversion scale $s_1$ |
| Second | Provisionally unprojected metric landmarks | Scale, rotation, translation | Multiplicative correction $s_2$ |
| Third | Finally unprojected runtime metric landmarks | Scale, rotation, translation | Complete canonical-to-runtime pose $T_{pose}$ |

The first two calls are therefore not landmark smoothing and are not partial
Procrustes algorithms. They invoke the same complete weighted solver as the
third call and merely consume less of its result.

## Relationship to noise and temporal smoothing

Weighted Procrustes fitting obtains one global transform from 33 spatially
distributed landmark correspondences. Independent local errors can partly
cancel in that fit, so the resulting pose is usually less sensitive to one
landmark's jitter than an angle calculated from a small landmark pair. The
fixed weights also determine which vertices can influence pose and by how much.

This spatial consensus is not temporal smoothing:

- each frame is solved independently;
- no preceding landmark cloud or pose enters any of the three fits;
- coherent landmark errors can resemble genuine head motion and alter pose;
- weighted least squares does not reject a large outlier merely because it is
  pathological; and
- the returned screen landmarks are not modified by any Procrustes result.

Core's mean and One Euro landmark filters operate after the C ABI and combine
values across time. They affect rendered landmarks, pinned landmark sets, and
landmark-distance calculations. They do not alter the native GeometryPipeline's
input or its `FacePoseTransform`. Temporal stabilization of yaw or full pose
would therefore be an additional filter over the transform or its decomposed
rotation, scale, and translation.

## Graph-free face-tracker boundary

The liberated tracker uses the face-landmark form of this algorithm:

- geometry runs only for an accepted face when `estimate_pose` is enabled;
- Base inference supplies its 468 landmarks;
- Attention inference supplies its final refined first 468 landmarks, while
  the ten iris-only landmarks are omitted because the canonical mesh has 468
  vertices;
- an image-space landmark cloud with negligible extent is accepted without a
  pose because it cannot produce a stable fit; and
- other geometry errors fail the frame rather than silently discarding pose.

The source pipeline also contains special Z-reconstruction branches for
six-point face-detector input. Those branches do not execute for the graph-free
tracker's accepted face-landmark results and are outside this specification's
three-fit path.

## Implementation map

- [`geometry_pipeline.cc`](../mediapipe/tasks/cc/vision/face_geometry/libs/geometry_pipeline.cc)
  performs near-plane projection, the two scale-estimation fits, final
  reconstruction, the pose fit, and inverse pose removal.
- [`procrustes_solver.cc`](../mediapipe/tasks/cc/vision/face_geometry/libs/procrustes_solver.cc)
  implements the weighted similarity solve and proper-rotation correction.
- [`geometry_pipeline_metadata_landmarks.pbtxt`](../mediapipe/tasks/cc/vision/face_geometry/data/geometry_pipeline_metadata_landmarks.pbtxt)
  identifies the 33 fitting landmarks and their weights and carries the
  canonical mesh data in its text representation.
- [`face_geometry_estimator.cc`](../mediapipe/liberated/face_geometry_estimator.cc)
  adapts accepted Base or Attention results to the 468-point GeometryPipeline
  and retains its pose transform.
