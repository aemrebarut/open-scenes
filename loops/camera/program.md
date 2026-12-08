# Loop: camera

**Question.** Does a frame of the stream have the statistics of a picture from a real camera at night?

**Target.** `web/stream.js`, the part of the shader marked "The camera", and the noise uniforms. Nothing about the
scene itself (fog, lamps, snow) is changed here.

**Metric.** Camera judge score (mean distance from the middle of the real photographs' spread, over all measured
properties) plus a penalty when noise repeats between frames.

**Do not.** Tune a property to the real median when the real spread is wide: inside the spread is enough. Do not
hide noise entirely: a noiseless night frame is its own tell and the judge's dark-noise property will say so.

**Ideas not yet tried.**
- Colour noise far too strong: real cameras suppress chroma noise. Reduce the colour share of the grain.
- Noise correlated between neighbouring pixels (real pipelines demosaic and resample): generate grain at a slightly
  lower resolution or filter it.
- White level and highlight roll-off: a soft shoulder instead of a hard clip.
- Edge sharpness against the real spread: a small lens blur before the noise.
- Fit the noise curve to real footage (noisy minus denoised in flat areas) instead of hand constants.
