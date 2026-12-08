# The air: snow and fog as things in the street's space

Started 2026-11-22 after the person's review ("some particles too big", "fog changes direction too visibly",
"is the drift based on a real pattern? if not we should", "volumetrics of snow particles, transparency").

## What was wrong before
- Fog and snow were patterns sliding across the screen: no depth, no parallax, nothing passed behind a building.
- Their position was `time x wind speed`. When the speed changes, that jumps. Position must be speed summed over
  time (`windPath` in `web/stream.js`, exact integral of the wind noise). Every still-frame judge missed this.

## What the scene measures (`harness/stages/air.py` -> `bundle.json["air"]`)
- The camera (focal lengths from the depth read) and where each lamp is in metres.
- Each lamp's strength in the plate's own units: over surfaces near the lamp, `layer radiance x distance^2 / cos`.
  A flake is scaled from a lit wall by 1.25 (brighter albedo, but a rough ball, not a facing surface).
- A flake under the sky alone: 0.6 x the snow lying on roofs and ground away from the lamps.
- The fog's scattering strength, fitted so single scattering along each ray reproduces the lamp glow the plate
  already has in the air (scene 01c: correlation 0.77 between predicted and measured glow).

## The wind (`harness/stages/wind.py` -> `bundle/wind.png`, `bundle.json["wind"]`)
The street is voxelised at 0.5 m from the depth read (a cell is solid when it lies behind the surface the camera
sees, to 10 m thickness; the picture's edges are extended outward) and a fluid solver blows the open-air wind through
it until the flow settles. Stored per cell: mean wind as a multiple of the open-air wind, and gustiness. Check
`proxy/wind_plan.jpg` (seen from above at 1.5 m). Limits: everything the camera cannot see is guessed, and the
edge extension squeezes the flow into jets, so speeds are eased toward 1.7x. The velocity is spread 8 cells into
the walls so a lookup that straddles a wall sees no jump.

## Snow (`web/render_webgpu.js`, FLY and SNOW)
Each flake is a simulated particle in a 36 x 17 x 40 m box of air in front of the lens.
- Flight (compute pass, once per frame): velocity = mean wind where the flake is x wind speed now + its own
  turbulent velocity (a random walk in velocity with a 1.5 s memory, stronger where the wind field is gusty: the
  standard Lagrangian model for particles in turbulent air) + its fall (0.6 to 1.6 m/s, large flakes faster).
  Out of a side: back in on the opposite side. Landed on a surface, the ground, or out of the top: put back
  somewhere in the air, fading in over 1.5 s.
- Repeatable: flakes start from a seeded layout; after any jump in time the snowfall restarts from the seed and is
  flown 15 s. The same sequence of capture times gives the same flakes. (Two viewers do not see the same flakes;
  they do see the same lamps, wind and events.)
- Light: sky + each lamp by `strength / r^2`, the forward peak of ice (Henyey-Greenstein, g 0.62), the fog on the way.
- Lens: hidden where the depth map says a surface is nearer. Drawn as a capsule: blur disc that grows away from the
  focus distance (aperture 11 mm, focus 20 m), smeared along its screen velocity over a 1/60 s exposure. Opacity =
  flake area / footprint area. This is where "transparency" comes from: a near flake is large, faint and soft because
  its light is spread out, not because an opacity was chosen.
- Numbers to remember: this scene is wide. The wall lamp is 21 m away, so a 3 mm flake beside it is 0.25 px. Physically
  derived snow at 10 flakes/m3 is nearly invisible here; density and size have to come from real footage.

## Fog (`web/render_webgpu.js`, scene pass, `fogAir`)
The plate holds the average fog; the shader adds the difference from it, in the street's space:
- Visibility: large banks (32 m noise, carried by the wind) along each pixel's ray to its surface, 6 fixed samples.
  More or less of the background gets through. Only large banks: a ray sampled every 10 m cannot see fine scales,
  and trying made roof edges and cables shimmer (fine noise x coarse jittered samples x high contrast).
- Lamp light scattered toward the lens: fine wisps (8, 4, 2 m noise, each scale at its own pace), 12 samples per
  lamp spread evenly in angle seen from the lamp so most fall near it, jittered per pixel per frame; forward peak
  g 0.75; strength fitted to the plate's glow. The pattern is bent by the wind field (looked up 5 m upstream of
  where the local flow differs from the open-air wind).
- Sampling flicker with the scene frozen: 0.56 levels rms (max 5.7), against 3.1 for the sensor noise.

## Volumetric car headlights in 3D fog (2026-11-23)
- `headAir()` inside `fogAir()` integrates the passing car's Ackermann beam (`s.head`, `s.headDir`, `s.kH`) along 6 equi-angular steps per pixel (skipped completely when `s.head.w <= 0.001` or `dn.y > 0.12`).
- Unlike static lamps (whose mean fog glow is baked into the plate), `headAir()` integrates `1.0 + 0.75 * fD` (mean scattering cone + drifting 3D fog banks) using the exact shared `beamShape()` dipped-beam cutoff and a dual-lobe Mie phase function (`0.78 * HG(0.72) + 0.22 * HG(-0.35)` so backscatter down the snowy corridor stays visible alongside sideways crossings), stopped at the depth buffer (`tmax`) so beams never leak behind walls. Locked at **60.0 fps** at native 4K during active sweeps.

## Not done
- No lamp shadows in the fog (light shafts from the watertight modelled proxy).
- WebGL2 fallback keeps the old screen-space fog and snow.

## Flakes are clumps, not discs (2026-11-23)
The person saw semi-transparent discs. Cause: one blur disc per flake, and an 11 mm aperture that blurred every near
flake into a flat circle. Now a flake big enough on screen (blur radius over 1.3 px) is 6 lumps around its centre, the
clump longer one way, tumbling at 0.2 to 2 turns a second; each lump is lit from the lamp's side (0.5 to 2 times),
glints briefly, and is blurred and smeared on its own. Aperture 6 mm, shutter 1/50 s. Measured effect: streak
alignment went from 0.04 to 0.33 (real median 0.26), because lumpy streaks have a direction and discs do not.
