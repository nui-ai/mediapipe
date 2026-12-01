# Recording hand and face tracker test clips

Use separate continuous clips of about 60–90 seconds. Record at the camera
resolution and framing the application uses, with steady lighting and enough
room to move within its normal operating distance.

In Gesture Studio, use direct camera capture with
`NUI_IMAGE_INFERENCE_PUBLISHER_MODE=0` and `--allow-cameras`. The
`--no-video-recording` option disables AVI output. After ending the take,
copy the segment's `video/video.avi` to the checkout's gitignored
`parity-videos/` directory under a descriptive name.

Note the camera settings, rough segment times, and what changed in each
segment. Gesture Studio's `frame-times.json` preserves capture timestamps.
Keep it next to the AVI as `<clip-name>.frame-times.json` when needed, since
the AVI's fixed playback rate can differ from the capture rate.

Verify that the video decodes and save a checksum for repeat runs:

```sh
video=parity-videos/your-clip.avi
ffprobe -v error -select_streams v:0 -count_frames \
  -show_entries stream=width,height,avg_frame_rate,nb_read_frames "$video"
sha256sum "$video"
```

## Faces

1. At near, usual, and far distances, hold a neutral frontal pose, turn left
   and right, look up and down, and tilt toward each shoulder.
2. At the usual distance, hold your head still for blinks, one-eye closures,
   gaze changes, a smile, pursed lips, an open mouth, and a short spoken phrase.
   Repeat a few expressions while turning your head.
3. Move from near to far and back. Leave the frame briefly and re-enter so the
   clip exercises redetection after tracking is lost.

Use the same clip for Base and Attention. Keep the face limit and confidence
settings with the results so a later run can reproduce the same tracking
configuration.

## Hands

1. Show the left and right hand separately, then both together. Pause in each
   arrangement so there are frames for checking handedness and hand count.
2. At near, usual, and far distances, show the palm and back of the hand.
   Rotate and tilt the wrist, open and close the hand, point, pinch, and spread
   the fingers. Hold some poses and move between others at normal speed.
3. Cross or briefly overlap the hands, then separate them. Let one hand leave
   and re-enter while the other remains visible. Take both hands out of view
   and bring them back to exercise palm redetection.

Keep the maximum hand count used by the application with the results.
