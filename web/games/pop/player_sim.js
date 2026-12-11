// web/games/pop/player_sim.js — Prince of Persia character controller.
//
// Pure ES module (no DOM / WebGPU), deterministic at a fixed 120 Hz step, zero per-tick allocation.
// Consumes web/engine/priors.js queries, an input manager (web/engine/input.js) and the
// room_sim.js dynamicState overrides; emits the shared PlayerPose contract (wiki/game_engine.md §6).
// Knows nothing about room_sim.js and holds no room coordinates: all geometry comes from priors.
//
//   const player = createPlayerSim(priors);
//   const dyn = roomSim.getDynamicSolidOverrides();
//   const pose = player.step(dt, input, dyn, simTime);
//   roomSim.step(dt, player.getBox(box));
//   player.resolveContacts(dyn);   // settle against solids room_sim just moved, before publishing

import { createCoyoteTimer } from '../../engine/input.js';

export const PLAYER_STATES = Object.freeze({
  IDLE: 'IDLE', STEP: 'STEP',
  RUN_START: 'RUN_START', RUN_LOOP: 'RUN_LOOP', RUN_TURN: 'RUN_TURN', RUN_STOP: 'RUN_STOP',
  CROUCH: 'CROUCH', CROUCH_WALK: 'CROUCH_WALK',
  JUMP_STANDING: 'JUMP_STANDING', JUMP_RUNNING: 'JUMP_RUNNING',
  FALL: 'FALL', LAND_SOFT: 'LAND_SOFT', LAND_HARD: 'LAND_HARD',
  LEDGE_GRAB: 'LEDGE_GRAB', LEDGE_HANG: 'LEDGE_HANG',
  LEDGE_CLIMB_UP: 'LEDGE_CLIMB_UP', LEDGE_DROP: 'LEDGE_DROP', CLIMB_DOWN: 'CLIMB_DOWN',
  DEAD: 'DEAD',
});
const S = PLAYER_STATES;

// Meters, seconds, m/s, m/s². Tuned against scenes/04-pop-dungeon/scene_priors.json (T6 plan §2.2;
// V3 plan §1.1 for the responsiveness timings). Geometry-coupled values (sizes, gravity, run / jump
// speeds, hard-land drop, hang / mantle offsets) are what keep the 3 rooms solvable: change with care.
export const PLAYER_CONFIG = Object.freeze({
  width: 0.50,
  standHeight: 1.75,
  crouchHeight: 0.95,
  gravity: 18.0,
  maxFallSpeed: 20.0,
  runSpeed: 4.6,
  crouchWalkSpeed: 2.2,
  stepDistance: 0.45,
  stepDuration: 0.25,
  runStartDuration: 0.08,      // 0 → runSpeed ramp time (the ramp starts at runStartMinVx)
  runStartMinVx: 1.6,          // a run moves on its very first tick
  runTurnDuration: 0.12,      // RUN_TURN brake-skid; jump / crouch cancel it on the next tick
  runStopDuration: 0.09,
  jumpStandVz: 6.4,
  jumpStandVx: 3.1,
  jumpRunVz: 6.7,
  jumpRunVx: 5.4,
  jumpCutMultiplier: 0.70,     // releasing jump while a standing jump still rises scales vz once (short hop)
  airAccel: 14.0,              // mid-air steering toward the held direction (never drags when released)
  airMaxSpeedStand: 3.4,       // steering speed cap for standing jumps / falls; running jumps cap at jumpRunVx
  runJumpMinSpeedFrac: 0.75,   // |vx| >= frac * runSpeed makes a coyote / landing jump a running jump
  coyoteTime: 0.12,
  jumpBufferTime: 0.14,
  hardLandDrop: 2.5,
  landSoftDuration: 0.08,
  landSoftCancelTime: 0.0,     // LAND_SOFT takes run / jump / crouch input from the tick after touchdown
  landHardDuration: 0.22,
  ledgeReach: Object.freeze({ minForward: 0.05, maxForward: 0.65, minZ: 0.70, maxZ: 2.15 }),
  ledgeGrabMinAirTime: 0.04,
  hangWallOffset: 0.27,        // body center off the wall face while hanging (half width + 0.02)
  hangFeetOffset: 1.75,        // feet below the lip while hanging
  mantleInset: 0.45,           // climb-up lands this far onto the platform
  ledgeGrabDuration: 0.08,
  ledgeClimbDuration: 0.36,
  ledgeDropDuration: 0.08,
  regrabCooldown: 0.30,
  climbDownDuration: 0.30,
  climbDownReach: 0.60,        // CLIMB_DOWN finds an edge within ± this of the feet
  stepFootstepTime: 0.20,
  runFootstepInterval: 0.24,   // RUN_LOOP half-cycle
  crouchFootstepInterval: 0.26, // CROUCH_WALK half-cycle (0.56 m stride / 0.26 s ≈ crouchWalkSpeed)
  blendDuration: 0.07,
});

const GROUNDED = new Set([S.IDLE, S.STEP, S.RUN_START, S.RUN_LOOP, S.RUN_TURN, S.RUN_STOP,
  S.CROUCH, S.CROUCH_WALK, S.LAND_SOFT, S.LAND_HARD]);
const AIRBORNE = new Set([S.JUMP_STANDING, S.JUMP_RUNNING, S.FALL, S.LEDGE_DROP]);
// Ledge states are scripted (kinematic) moves between collision-free poses priors already validated.
const ON_LEDGE = new Set([S.LEDGE_GRAB, S.LEDGE_HANG, S.LEDGE_CLIMB_UP, S.CLIMB_DOWN]);
const FEET_PINNED = new Set([S.IDLE, S.CROUCH, S.LAND_SOFT, S.LAND_HARD]);
const BUMP_TO_IDLE = new Set([S.STEP, S.RUN_START, S.RUN_LOOP, S.RUN_STOP]);

const TIME_EPS = 1e-9;
const DIST_EPS = 1e-9;
const OVERLAP_SKIN = 1e-4;          // same shrink priors.hasHeadroom uses
const BLOCK_PROBE = 0.01;           // "wall right in front" look-ahead
const EDGE_RAY_UP = 0.05, EDGE_RAY_DEPTH = 0.15; // careful-step ground ray
const HANG_SWEEP_START = 1.20;      // hang sweep starts this far below the lip (priors' hang-box bottom)
const CLIMB_UP_SPLIT = 0.55;        // climb-up: vertical pull for u < 0.55, then horizontal mantle
const CLIMB_DOWN_SPLIT = 0.45;      // climb-down: slide over the edge for u < 0.45, then lower
const EJECT_GAP = 1e-3;
const LAND_SNAP = 1e-3;             // > priors GROUND_EPS: snap distance onto the landed surface
const HAND_SPREAD = 0.18, FOOT_FORWARD = 0.08, FOOT_SPREAD = 0.10;
// A held ledge is re-resolved through priors every tick with a ±0.05 m window around the lip:
// feet probe at (lip.x - facing * 0.30, lip.z - 1.00) + this reach box.
const HOLD_BACK = 0.30, HOLD_DOWN = 1.00;
const HOLD_REACH = Object.freeze({ minForward: 0.25, maxForward: 0.35, minZ: 0.95, maxZ: 1.05 });

const lerp = (a, b, t) => a + (b - a) * t;
const smooth = (t) => t * t * (3 - 2 * t);
const ramp = (u, a, b) => Math.min(1, Math.max(0, (u - a) / (b - a)));
const approach = (v, target, maxDelta) => (v < target ? Math.min(target, v + maxDelta) : Math.max(target, v - maxDelta));

function setIk(t, x, y, z, weight) {
  t.x = x; t.y = y; t.z = z; t.weight = weight;
}

export function createPlayerSim(priors, configOverrides = {}) {
  const cfg = Object.freeze({ ...PLAYER_CONFIG, ...configOverrides });
  const hw = cfg.width * 0.5;
  const stepSpeed = cfg.stepDistance / cfg.stepDuration;
  const runAccel = cfg.runSpeed / cfg.runStartDuration;
  const turnDecel = cfg.runSpeed / cfg.runTurnDuration;
  const stopDecel = cfg.runSpeed / cfg.runStopDuration;
  const runJumpMinSpeed = cfg.runJumpMinSpeedFrac * cfg.runSpeed;
  const climbDownReach = Object.freeze({ minForward: -cfg.climbDownReach, maxForward: cfg.climbDownReach, minZ: -0.05, maxZ: 0.05 });
  const coyote = createCoyoteTimer(cfg.coyoteTime);

  // Scratch records reused every tick.
  const box = { x: 0, z: 0, width: cfg.width, height: cfg.standHeight };
  const sweep = {}, ray = {}, ledgeHitA = {}, ledgeHitB = {}, solidHits = [];

  // Simulation state.
  let x = 0, z = 0, facing = 1, vx = 0, vz = 0;
  let state = S.IDLE, prevState = S.IDLE, stateTime = 0;
  let grounded = true, crouching = false;
  let fallStartZ = 0, regrabTimer = 0, stepLeft = 0, footTimer = 0;
  let jumpCutDone = false;                    // the current standing jump was already trimmed
  let footPin = 1, footPinFrom = 1;           // shown FEET_PINNED IK weight; its value when the state began
  let ledge = null, ledgeX = 0, ledgeZ = 0;   // held ledge + effective lip point
  let hangX = 0, hangZ = 0, topX = 0, topZ = 0, fromX = 0, fromZ = 0;
  // Per-step context (set at the top of step()).
  let dt = 0, input = null, dyn = null, simTime = 0, moveDir = 0, down = false, careful = false;

  const ik = () => ({ x: 0, y: 0, z: 0, weight: 0 });
  const pose = {
    x: 0, y: priors.gameplayPlaneY, z: 0, facing: 1, vx: 0, vz: 0,
    state: S.IDLE, stateTime: 0, prevState: S.IDLE, blendAlpha: 1,
    grounded: true, crouching: false, ledgeId: null, roomId: '',
    ikTargets: { lHand: ik(), rHand: ik(), lFoot: ik(), rFoot: ik() },
    events: [],
  };
  const events = pose.events;

  // ─────────────────────────── helpers ───────────────────────────

  const height = () => (crouching ? cfg.crouchHeight : cfg.standHeight);
  const done = (duration) => stateTime >= duration - TIME_EPS;
  const canStand = () => priors.hasHeadroom(x, z, cfg.width, cfg.standHeight, dyn);
  const blocked = (dir) => !priors.hasHeadroom(x + dir * BLOCK_PROBE, z, cfg.width, height(), dyn);
  const groundUnder = (px) => priors.raycast2D(px, z + EDGE_RAY_UP, 0, -1, EDGE_RAY_DEPTH, dyn, ray) !== null;

  function boxAt(px, pz, h) {
    box.x = px; box.z = pz; box.height = h;
    return box;
  }

  function setState(next) {
    footPinFrom = footPin;
    prevState = state;
    state = next;
    stateTime = 0;
    footTimer = 0;
  }

  function footsteps(interval) {
    footTimer += dt;
    if (footTimer >= interval - TIME_EPS) { footTimer -= interval; events.push('footstep'); }
  }

  // Jump and up share the PoP jump; consume both so one press never fires twice.
  function consumeJump() {
    const a = input.consumeBuffered('jump', cfg.jumpBufferTime, simTime);
    const b = input.consumeBuffered('up', cfg.jumpBufferTime, simTime);
    return a || b;
  }

  // ─────────────────────────── transitions ───────────────────────────

  function startJump(running) {
    coyote.consume();
    if (running) {
      vx = facing * cfg.jumpRunVx; vz = cfg.jumpRunVz;
      setState(S.JUMP_RUNNING);
    } else {
      vx = moveDir === facing ? facing * cfg.jumpStandVx : 0; vz = cfg.jumpStandVz;
      setState(S.JUMP_STANDING);
    }
    fallStartZ = z;
    grounded = false;
    jumpCutDone = false;
    events.push('jump');
  }

  // Jump out of carried momentum (landing, coyote): fast enough and not steered against, it is a running
  // jump along the signed velocity, so air steering that reversed vx never launches back the stale way;
  // otherwise a standing jump toward the held direction.
  function jumpFromMomentum() {
    const dir = Math.sign(vx);
    if (Math.abs(vx) >= runJumpMinSpeed && moveDir !== -dir) { facing = dir; startJump(true); return; }
    if (moveDir) facing = moveDir;
    startJump(false);
  }

  function startFall() {
    if (crouching && canStand()) crouching = false;
    fallStartZ = z; vz = 0; grounded = false;
    setState(S.FALL);
  }

  function enterCrouch(next) {
    crouching = true;
    vx = next === S.CROUCH_WALK ? facing * cfg.crouchWalkSpeed : 0;
    setState(next);
    events.push('crouch');
  }

  // down from a grounded move: crouch-walk on in the held direction, or settle into CROUCH.
  function duck() {
    if (moveDir) facing = moveDir;
    enterCrouch(moveDir ? S.CROUCH_WALK : S.CROUCH);
  }

  // A run in `dir` that already moves on this tick, keeping any speed it carries that way.
  function startRun(dir) {
    facing = dir;
    vx = dir * Math.max(cfg.runStartMinVx, dir * vx);
    setState(S.RUN_START);
  }

  // Direction held while braking (RUN_STOP, LAND_SOFT): carry a fast run on at full speed, skid-turn
  // out of one, or start a fresh run from low speed.
  function steerRun(dir) {
    const along = dir * vx;
    if (along >= runJumpMinSpeed) {
      facing = dir; vx = dir * cfg.runSpeed;
      setState(S.RUN_LOOP);
    } else if (-along >= runJumpMinSpeed && dir === -facing) {
      setState(S.RUN_TURN);
      events.push('turn_skid');
    } else {
      startRun(dir);
    }
  }

  function land() {
    // The flush ground probe reports landings up to GROUND_EPS above the surface: settle onto it exactly.
    const snap = priors.sweepAABB2D(boxAt(x, z, height()), 0, -LAND_SNAP, dyn, sweep);
    if (snap.hitZ) z = snap.z;
    const drop = fallStartZ - z;
    vz = 0; grounded = true;
    if (crouching && !canStand()) { vx = 0; setState(S.CROUCH); return; }
    crouching = false;
    if (drop > cfg.hardLandDrop) {
      vx = 0;
      setState(S.LAND_HARD);
      events.push('land_hard');
    } else {
      setState(S.LAND_SOFT);
      events.push('land_soft');
    }
  }

  // Latches onto a findLedgeGrab hit: hang spot off the wall, feet swept down so they never clip a floor.
  // vx / vz are left alone: this tick's motion was the approach; moveLedge publishes Δp / dt from the next tick.
  function takeLedge(hit) {
    ledge = hit.ledge; ledgeX = hit.x; ledgeZ = hit.z;
    const n = ledge.normalX;
    facing = -n;
    hangX = ledgeX + n * cfg.hangWallOffset;
    const top = ledgeZ - HANG_SWEEP_START;
    hangZ = priors.sweepAABB2D(boxAt(hangX, top, cfg.standHeight), 0, ledgeZ - cfg.hangFeetOffset - top, dyn, sweep).z;
    topX = ledgeX - n * cfg.mantleInset; topZ = ledgeZ;
    fromX = x; fromZ = z;
    grounded = false; crouching = false;
  }

  // The exact LEDGE_CLIMB_UP path at box height h: vertical pull at hangX, then the slide over the lip at topZ.
  function mantleClear(h) {
    return priors.hasHeadroom(hangX, hangZ, cfg.width, topZ + h - hangZ, dyn) &&
      priors.hasHeadroom(0.5 * (hangX + topX), topZ, Math.abs(topX - hangX) + cfg.width, h, dyn);
  }

  function releaseLedge(next) {
    ledge = null;
    regrabTimer = cfg.regrabCooldown;
    fallStartZ = z; vx = 0; vz = 0;
    setState(next);
  }

  // Re-validates the held ledge through priors (same dynamicState rules as collision) every tick;
  // if its solid stops being collidable or moves out of reach, the Prince lets go.
  function holdLedge() {
    const hit = priors.findLedgeGrab(ledgeX - facing * HOLD_BACK, ledgeZ - HOLD_DOWN, facing, HOLD_REACH, dyn, ledgeHitA);
    if (hit && hit.ledge === ledge) return true;
    releaseLedge(S.FALL);
    return false;
  }

  function tryClimbDown() {
    const right = priors.findLedgeGrab(x, z, 1, climbDownReach, dyn, ledgeHitA);
    const left = priors.findLedgeGrab(x, z, -1, climbDownReach, dyn, ledgeHitB);
    const hit = right && (!left || right.dist <= left.dist) ? right : left;
    if (!hit) return false;
    takeLedge(hit);
    setState(S.CLIMB_DOWN);
    return true;
  }

  // Anti-crush: a solid that moved into the Prince (a closing gate) first forces a crouch, then
  // ejects him sideways to the nearer face that has crouch headroom.
  function resolveCrush() {
    if (priors.hasHeadroom(x, z, cfg.width, height(), dyn)) return;
    if (!crouching) {
      crouching = true;
      if (GROUNDED.has(state)) { vx = 0; setState(S.CROUCH); events.push('crouch'); }
      if (priors.hasHeadroom(x, z, cfg.width, cfg.crouchHeight, dyn)) return;
    }
    const h = cfg.crouchHeight;
    const hits = priors.querySolids(x - hw + OVERLAP_SKIN, z + OVERLAP_SKIN, x + hw - OVERLAP_SKIN, z + h - OVERLAP_SKIN, dyn, solidHits);
    for (let i = 0; i < hits.length; i++) {
      const left = hits[i].minX - hw - EJECT_GAP;
      const right = hits[i].maxX + hw + EJECT_GAP;
      const near = x - left <= right - x ? left : right;
      const far = near === left ? right : left;
      if (priors.hasHeadroom(near, z, cfg.width, h, dyn)) { x = near; vx = 0; return; }
      if (priors.hasHeadroom(far, z, cfg.width, h, dyn)) { x = far; vx = 0; return; }
    }
  }

  // ─────────────────────────── per-state decisions ───────────────────────────

  function thinkIdle() {
    vx = 0;
    if (consumeJump()) {
      if (moveDir) facing = moveDir;
      startJump(false);
      return;
    }
    if (down) {
      if (!(careful && tryClimbDown())) enterCrouch(S.CROUCH);
      return;
    }
    if (!moveDir) return;
    facing = moveDir;
    if (blocked(facing)) return;
    if (!careful) {
      startRun(facing);
    } else if (groundUnder(x + facing * (stepSpeed * dt + hw))) {
      stepLeft = cfg.stepDistance;
      setState(S.STEP);
    }
  }

  function thinkRunStart() {
    if (consumeJump()) { startJump(Math.abs(vx) >= runJumpMinSpeed); return; }
    if (down) { duck(); return; }
    if (!moveDir) { setState(S.RUN_STOP); return; }
    if (moveDir === -facing) { startRun(moveDir); return; }
    vx = approach(vx, facing * cfg.runSpeed, runAccel * dt);
    if (vx === facing * cfg.runSpeed) setState(S.RUN_LOOP);
  }

  function thinkRunLoop() {
    if (consumeJump()) { startJump(true); return; }
    if (down) { duck(); return; }
    if (moveDir === -facing) { setState(S.RUN_TURN); events.push('turn_skid'); return; }
    if (!moveDir || careful) { setState(S.RUN_STOP); return; }
    vx = facing * cfg.runSpeed;
    footsteps(cfg.runFootstepInterval);
  }

  // The skid keeps facing until vx reaches 0; a jump or crouch cancels it in the held direction.
  function thinkRunTurn() {
    if (consumeJump()) { if (moveDir) facing = moveDir; startJump(false); return; }
    if (down) { duck(); return; }
    vx = approach(vx, 0, turnDecel * dt);
    if (vx !== 0) return;
    facing = -facing;
    if (moveDir === facing && !careful && !blocked(facing)) startRun(facing);
    else setState(S.IDLE);
  }

  function thinkRunStop() {
    if (consumeJump()) { startJump(Math.abs(vx) >= runJumpMinSpeed); return; }
    if (down) { duck(); return; }
    if (moveDir && !careful && !blocked(moveDir)) { steerRun(moveDir); return; }
    vx = approach(vx, 0, stopDecel * dt);
    if (vx === 0) setState(S.IDLE);
  }

  function thinkCrouch() {
    // Standing up (to jump, or because down was released) only happens where the standing box fits.
    const roomToStand = canStand();
    if (roomToStand && consumeJump()) {
      crouching = false;
      if (moveDir) facing = moveDir;
      startJump(false);
      return;
    }
    if (roomToStand && !down) {
      crouching = false;
      if (moveDir && !careful && !blocked(moveDir)) startRun(moveDir);
      else { vx = 0; setState(S.IDLE); }
      return;
    }
    if (moveDir) facing = moveDir;
    if (state === S.CROUCH) {
      vx = 0;
      if (moveDir && !blocked(facing)) { vx = facing * cfg.crouchWalkSpeed; setState(S.CROUCH_WALK); }
    } else if (!moveDir) {
      vx = 0;
      setState(S.CROUCH);
    } else {
      vx = facing * cfg.crouchWalkSpeed;
      footsteps(cfg.crouchFootstepInterval);
    }
  }

  function thinkLandSoft() {
    if (stateTime >= cfg.landSoftCancelTime - TIME_EPS) {
      if (consumeJump()) { jumpFromMomentum(); return; }
      if (down) { duck(); return; }
      if (moveDir && !careful && !blocked(moveDir)) { steerRun(moveDir); return; }
    }
    vx = approach(vx, 0, stopDecel * dt);
    if (done(cfg.landSoftDuration)) { vx = 0; setState(S.IDLE); }
  }

  // Airborne decisions (JUMP_*, FALL, LEDGE_DROP). Runs before moveAir, so a take-off tick keeps the
  // exact take-off velocity startJump set.
  function thinkAir() {
    if (state === S.FALL && coyote.isAvailable() && consumeJump()) {
      jumpFromMomentum();
      return;
    }
    if (state === S.LEDGE_DROP && done(cfg.ledgeDropDuration)) setState(S.FALL);
    if (state === S.JUMP_STANDING && !jumpCutDone && vz > 0 && !input.isDown('jump') && !input.isDown('up')) {
      vz *= cfg.jumpCutMultiplier;
      jumpCutDone = true;
    }
    // Steering only accelerates toward the held direction (up to the cap), never drags a faster arc,
    // and leaves facing alone so the forward ledge probe and the pose stay put.
    if (moveDir) {
      const maxSpeed = state === S.JUMP_RUNNING ? cfg.jumpRunVx : cfg.airMaxSpeedStand;
      if (moveDir * vx < maxSpeed) vx = approach(vx, moveDir * maxSpeed, cfg.airAccel * dt);
    }
  }

  function thinkHang() {
    if (!holdLedge()) return;
    // Buffered so a down held through CLIMB_DOWN does not instantly let go again.
    if (input.consumeBuffered('down', cfg.jumpBufferTime, simTime)) { releaseLedge(S.LEDGE_DROP); return; }
    const wantsUp = input.isDown('up') || input.isDown('jump') || moveDir === facing;
    if (!wantsUp) return;
    // Height is chosen before moving, so the box never sweeps through a low ceiling over the lip.
    const stand = mantleClear(cfg.standHeight);
    if (!stand && !mantleClear(cfg.crouchHeight)) return;
    crouching = !stand;
    consumeJump();
    setState(S.LEDGE_CLIMB_UP);
    events.push('ledge_climb');
  }

  // Lands on the platform flowing straight into what is held: crouch(-walk) under a low ceiling or with
  // down, a full-speed run with forward, otherwise IDLE (up alone never chains into a jump).
  function finishClimbUp() {
    x = topX; z = topZ; vx = 0; vz = 0;
    ledge = null;
    grounded = true;
    if (down || !canStand()) { duck(); return; }
    crouching = false;
    if (moveDir === facing && !careful && !blocked(facing)) {
      vx = facing * cfg.runSpeed;
      setState(S.RUN_LOOP);
    } else {
      setState(S.IDLE);
    }
  }

  function think() {
    switch (state) {
      case S.IDLE: thinkIdle(); break;
      case S.STEP:
        if (consumeJump()) startJump(false);
        else footsteps(cfg.stepFootstepTime);
        break;
      case S.RUN_START: thinkRunStart(); break;
      case S.RUN_LOOP: thinkRunLoop(); break;
      case S.RUN_TURN: thinkRunTurn(); break;
      case S.RUN_STOP: thinkRunStop(); break;
      case S.CROUCH:
      case S.CROUCH_WALK: thinkCrouch(); break;
      case S.LAND_SOFT: thinkLandSoft(); break;
      case S.LAND_HARD:
        vx = 0;
        if (done(cfg.landHardDuration)) setState(S.IDLE);
        break;
      case S.JUMP_STANDING:
      case S.JUMP_RUNNING:
      case S.FALL:
      case S.LEDGE_DROP: thinkAir(); break;
      case S.LEDGE_GRAB:
        if (holdLedge() && done(cfg.ledgeGrabDuration)) setState(S.LEDGE_HANG);
        break;
      case S.LEDGE_HANG: thinkHang(); break;
      case S.LEDGE_CLIMB_UP:
        if (done(cfg.ledgeClimbDuration)) finishClimbUp();
        break;
      case S.CLIMB_DOWN:
        if (done(cfg.climbDownDuration)) setState(S.LEDGE_HANG);
        break;
      default: break;
    }
  }

  // ─────────────────────────── movement ───────────────────────────

  function moveGround() {
    let dx = vx * dt;
    if (state === S.STEP) {
      const d = Math.min(stepSpeed * dt, stepLeft);
      if (groundUnder(x + facing * (d + hw))) {
        dx = facing * d; stepLeft -= d; vx = facing * stepSpeed;
      } else {
        dx = 0; vx = 0;   // careful steps never walk off an edge (or onto a fallen tile)
        setState(S.IDLE);
      }
    }
    const r = priors.sweepAABB2D(boxAt(x, z, height()), dx, 0, dyn, sweep);
    x = r.x; z = r.z;
    if (r.hitX) {
      vx = 0;
      if (BUMP_TO_IDLE.has(state)) setState(S.IDLE);
      else if (state === S.CROUCH_WALK) setState(S.CROUCH);
    }
    if (state === S.STEP && stepLeft <= DIST_EPS) { vx = 0; setState(S.IDLE); }
    grounded = r.grounded;
    if (!grounded) startFall();
  }

  // Exact ballistic integration (trapezoidal z), so arcs match the tuned apex / air-time figures.
  function integrateAir() {
    const vz0 = vz;
    vz = Math.max(-cfg.maxFallSpeed, vz - cfg.gravity * dt);
    const r = priors.sweepAABB2D(boxAt(x, z, height()), vx * dt, 0.5 * (vz0 + vz) * dt, dyn, sweep);
    x = r.x; z = r.z;
    if (r.hitX) vx = 0;
    if (r.hitCeiling) vz = Math.min(0, vz);
    return r;
  }

  function moveAir() {
    const r = integrateAir();
    grounded = false;
    if (z > fallStartZ) fallStartZ = z;
    if (r.grounded && vz <= 0) { land(); return; }
    if (crouching && canStand()) crouching = false;
    const canGrab = state === S.FALL ||
      ((state === S.JUMP_STANDING || state === S.JUMP_RUNNING) && stateTime >= cfg.ledgeGrabMinAirTime - TIME_EPS);
    if (!canGrab || regrabTimer > 0 || down) return;
    let hit = priors.findLedgeGrab(x, z, facing, cfg.ledgeReach, dyn, ledgeHitA);
    // Falling past an edge while holding back toward it catches its lip (takeLedge turns to face it).
    if (!hit && state === S.FALL && moveDir === -facing) hit = priors.findLedgeGrab(x, z, moveDir, cfg.ledgeReach, dyn, ledgeHitA);
    if (hit) {
      takeLedge(hit);
      setState(S.LEDGE_GRAB);
      events.push('ledge_grab');
    }
  }

  function climbProgress() {
    if (state === S.LEDGE_CLIMB_UP) return Math.min(1, stateTime / cfg.ledgeClimbDuration);
    if (state === S.CLIMB_DOWN) return Math.min(1, stateTime / cfg.climbDownDuration);
    return 0;
  }

  // Scripted (kinematic) move; velocity is the real per-tick displacement.
  function moveLedge() {
    const x0 = x, z0 = z;
    const u = climbProgress();
    if (state === S.LEDGE_GRAB) {
      const t = smooth(Math.min(1, stateTime / cfg.ledgeGrabDuration));
      x = lerp(fromX, hangX, t); z = lerp(fromZ, hangZ, t);
    } else if (state === S.LEDGE_CLIMB_UP) {
      x = lerp(hangX, topX, smooth(ramp(u, CLIMB_UP_SPLIT, 1)));
      z = lerp(hangZ, topZ, smooth(ramp(u, 0, CLIMB_UP_SPLIT)));
    } else if (state === S.CLIMB_DOWN) {
      x = lerp(fromX, hangX, smooth(ramp(u, 0, CLIMB_DOWN_SPLIT)));
      z = lerp(fromZ, hangZ, smooth(ramp(u, CLIMB_DOWN_SPLIT, 1)));
    } else {
      x = hangX; z = hangZ;
    }
    vx = (x - x0) / dt; vz = (z - z0) / dt;
    grounded = false;
  }

  // ─────────────────────────── output ───────────────────────────

  function handWeight() {
    switch (state) {
      case S.LEDGE_GRAB:
      case S.LEDGE_HANG: return 1;
      case S.LEDGE_CLIMB_UP: return 1 - ramp(climbProgress(), CLIMB_UP_SPLIT, 1);
      case S.CLIMB_DOWN: return ramp(climbProgress(), 0.25, 0.55);
      default: return 0;
    }
  }

  // Foot pins are continuous: each state eases the shown weight from its value when the state began
  // toward the state's goal (1 pinned, 0 free) with the pose cross-fade, so nothing snaps on tick 1. A
  // partial-weight IK slerp between far-apart leg poses sweeps the boots through the floor, so the weight
  // spends little of the fade in between: pins ease in quadratically (the cross-fade first carries a
  // stride's feet near their marks) and release cubically (the legs leave the marks within a few ticks).
  // A landing pins at once: the soles touch down where they are.
  function updateFootPin(blendAlpha) {
    const goal = FEET_PINNED.has(state) ? 1 : 0;
    if (goal && AIRBORNE.has(prevState)) return (footPin = 1);
    const r = 1 - blendAlpha;
    const s = goal > footPinFrom ? blendAlpha * blendAlpha : 1 - r * r * r;
    return (footPin = footPinFrom + (goal - footPinFrom) * s);
  }

  function writePose() {
    pose.x = x; pose.z = z; pose.facing = facing; pose.vx = vx; pose.vz = vz;
    pose.state = state; pose.stateTime = stateTime; pose.prevState = prevState;
    pose.blendAlpha = Math.min(1, stateTime / cfg.blendDuration);
    pose.grounded = grounded; pose.crouching = crouching;
    pose.ledgeId = ledge ? ledge.id : null;
    pose.roomId = priors.getRoomAt(x, z).id;
    const y = pose.y, t = pose.ikTargets;
    const hand = handWeight();
    const hx = ledge ? ledgeX : x, hz = ledge ? ledgeZ : z;
    setIk(t.lHand, hx, y + HAND_SPREAD * facing, hz, hand);
    setIk(t.rHand, hx, y - HAND_SPREAD * facing, hz, hand);
    const foot = updateFootPin(pose.blendAlpha);
    setIk(t.lFoot, x + FOOT_FORWARD * facing, y + FOOT_SPREAD * facing, z, foot);
    setIk(t.rFoot, x - FOOT_FORWARD * facing, y - FOOT_SPREAD * facing, z, foot);
    return pose;
  }

  // ─────────────────────────── public API ───────────────────────────

  function step(stepDt, inputManager, dynamicState, time) {
    dt = stepDt; input = inputManager; dyn = dynamicState; simTime = time;
    events.length = 0;
    stateTime += dt;
    regrabTimer = Math.max(0, regrabTimer - dt);

    if (state === S.DEAD) {
      grounded = integrateAir().grounded;
      if (grounded) vz = 0;
      return writePose();
    }

    moveDir = (input.isDown('right') ? 1 : 0) - (input.isDown('left') ? 1 : 0);
    down = input.isDown('down');
    careful = input.isDown('careful');

    if (!ON_LEDGE.has(state)) resolveCrush();
    think();
    if (GROUNDED.has(state)) moveGround();
    else if (AIRBORNE.has(state)) moveAir();
    else moveLedge();
    coyote.update(grounded, dt);
    return writePose();
  }

  // Post-room pass of the canonical tick: room_sim.step() may have moved a solid (a closing gate)
  // into the Prince, so re-run the anti-crush guard before the tick is published.
  function resolveContacts(dynamicState) {
    dyn = dynamicState;
    if (state === S.DEAD || ON_LEDGE.has(state)) return pose;
    resolveCrush();
    return writePose();
  }

  function kill() {
    if (state === S.DEAD) return;
    if (ON_LEDGE.has(state)) vz = 0;   // a scripted climb's rise is not carried into the fall
    ledge = null; vx = 0; crouching = false;
    setState(S.DEAD);
    writePose();
  }

  function reset(spawn = priors.spawn) {
    x = spawn.x; z = spawn.z; facing = spawn.facing === -1 ? -1 : 1;
    vx = 0; vz = 0;
    state = S.IDLE; prevState = S.IDLE; stateTime = 0; footPin = 1; footPinFrom = 1;
    grounded = true; crouching = false;
    fallStartZ = z; regrabTimer = 0; stepLeft = 0; footTimer = 0;
    jumpCutDone = false;
    ledge = null; ledgeX = 0; ledgeZ = 0;
    hangX = 0; hangZ = 0; topX = 0; topZ = 0; fromX = 0; fromZ = 0;
    coyote.consume();
    events.length = 0;
    return writePose();
  }

  function getBox(out = {}) {
    out.x = x; out.z = z; out.width = cfg.width; out.height = height();
    return out;
  }

  reset();
  return { step, resolveContacts, getPose: () => pose, getBox, kill, reset };
}
