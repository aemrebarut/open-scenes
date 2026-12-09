// tests/engine/priors.test.mjs — node --test tests/engine/priors.test.mjs
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { validatePriors, createWorldPriors } from '../../web/engine/priors.js';

const PRIORS_PATH = fileURLToPath(new URL('../../scenes/04-pop-dungeon/scene_priors.json', import.meta.url));
const loadRaw = () => JSON.parse(readFileSync(PRIORS_PATH, 'utf8'));
const world = createWorldPriors(loadRaw());

const W = 0.5;          // Prince width
const STAND = 1.75;     // standing height
const CROUCH = 0.95;    // crouch height
const box = (x, z, height = STAND, width = W) => ({ x, z, width, height });
const close = (a, b, eps = 1e-9) => assert.ok(Math.abs(a - b) <= eps, `expected ${a} ≈ ${b}`);

const GATE_OPEN = { r1_gate_door: { dz: 2.4 } };
const GATE_HALF = { r1_gate_door: { dz: 1.2 } };
const TILE1_FALLEN = { r2_loose_tile_1: { collidable: false } };
const REACH = { minForward: 0.0, maxForward: 0.8, minZ: 1.2, maxZ: 2.4 };

describe('1. real dungeon load & structural integrity', () => {
  test('validates and instantiates', () => {
    assert.equal(validatePriors(loadRaw()).id, '04-pop-dungeon');
    assert.equal(world.id, '04-pop-dungeon');
    assert.equal(world.gameplayPlaneY, 0);
  });

  test('counts: 3 rooms, 6 torches (2 per room), 4 ledges, 6 interactables', () => {
    assert.equal(world.rooms.length, 3);
    assert.equal(world.torches.length, 6);
    assert.equal(world.ledges.length, 4);
    assert.equal(world.interactables.length, 6);
    for (const r of world.rooms) {
      assert.equal(world.torches.filter((t) => t.roomId === r.id).length, 2, r.id);
    }
  });

  test('spawn lies inside room_01_entry', () => {
    const { x, z, facing, roomId } = world.spawn;
    assert.equal(roomId, 'room_01_entry');
    assert.equal(facing, 1);
    assert.equal(world.getRoomAt(x, z).id, 'room_01_entry');
    assert.equal(world.sweepAABB2D(box(x, z), 0, 0).grounded, true);
  });

  for (const seam of [12.0, 24.0]) {
    test(`seamless archway traversal across X = ${seam}`, () => {
      for (let x = seam - 1; x <= seam + 1; x += 0.25) {
        assert.equal(world.hasHeadroom(x, 0, W, STAND), true, `headroom at x=${x}`);
      }
      const r = world.sweepAABB2D(box(seam - 1, 0), 2, 0);
      assert.equal(r.hitX, false);
      assert.equal(r.grounded, true);
      close(r.x, seam + 1);
      assert.equal(r.z, 0);
      const back = world.sweepAABB2D(box(seam + 1, 0), -2, 0);
      assert.equal(back.hitX, false);
      assert.equal(back.grounded, true);
    });
  }
});

describe('2. room queries', () => {
  test('interior lookup in all 3 rooms', () => {
    assert.equal(world.getRoomAt(2, 0).id, 'room_01_entry');
    assert.equal(world.getRoomAt(18, 1).id, 'room_02_gate');
    assert.equal(world.getRoomAt(30, -2).id, 'room_03_chasm');
  });

  test('exact boundary transitions', () => {
    assert.equal(world.getRoomAt(0, 0).id, 'room_01_entry');
    assert.equal(world.getRoomAt(11.999, 0).id, 'room_01_entry');
    assert.equal(world.getRoomAt(12.0, 0).id, 'room_02_gate');
    assert.equal(world.getRoomAt(24.0, 0).id, 'room_03_chasm');
    assert.equal(world.getRoomAt(36.0, 0).id, 'room_03_chasm');
  });

  test('out-of-bounds falls back to nearest room', () => {
    assert.equal(world.getRoomAt(-5, 0).id, 'room_01_entry');
    assert.equal(world.getRoomAt(50, 0).id, 'room_03_chasm');
    assert.equal(world.getRoomAt(18, 40).id, 'room_02_gate');
    assert.equal(world.getRoomAt(6, -3.0).id, 'room_01_entry');
  });

  test('id lookups', () => {
    assert.equal(world.getRoomById('room_02_gate').name, 'Pressure Plate & Portcullis');
    assert.equal(world.getRoomById('nope'), null);
    assert.equal(world.getSolidById('r1_gate_door').material, 'iron_gate');
    assert.equal(world.getSolidById('nope'), null);
    assert.equal(world.getInteractableById('gate_01').kind, 'gate');
    assert.equal(world.getInteractableById('nope'), null);
  });
});

describe('querySolids', () => {
  test('flush contact at Z = 0 is not an overlap; dynamic overrides respected', () => {
    assert.equal(world.querySolids(1.75, 0, 2.25, STAND).length, 0);
    const hits = world.querySolids(21.25, 0, 21.75, STAND);
    assert.deepEqual(hits.map((h) => h.id), ['r1_gate_door']);
    assert.equal(world.querySolids(21.25, 0, 21.75, STAND, GATE_OPEN).length, 0);
    const out = [];
    assert.equal(world.querySolids(21.25, 0, 21.75, STAND, null, out), out);
    assert.equal(out.length, 1);
    close(out[0].maxZ, 2.5);
  });

  test('non-collidable decorative solids are never returned', () => {
    // r1_plate_slab (non-collidable) and back-wall pillars.
    assert.equal(world.querySolids(14.6, 0, 15.8, 0.05).length, 0);
    assert.equal(world.querySolids(3.6, 0, 4.2, 5).length, 0);
  });
});

describe('3. sweepAABB2D physics & dynamic overrides', () => {
  test('floor landing from air without tunneling (Z = 0 slab)', () => {
    const r = world.sweepAABB2D(box(2, 0.6), 0, -1.5);
    assert.equal(r.z, 0);
    assert.equal(r.hitZ, true);
    assert.equal(r.hitNormalZ, 1);
    assert.equal(r.grounded, true);
    assert.equal(r.hitSolidId, 'r0_floor');
  });

  test('thin 0.35 m loose tile catches a fast fall (dz = -1.5)', () => {
    const r = world.sweepAABB2D(box(27.6, 1.0), 0, -1.5);
    assert.equal(r.z, 0);
    assert.equal(r.grounded, true);
    assert.equal(r.hitSolidId, 'r2_loose_tile_1');
  });

  test('zero displacement flush standing', () => {
    const r = world.sweepAABB2D(box(2, 0), 0, 0);
    assert.equal(r.x, 2);
    assert.equal(r.z, 0);
    assert.equal(r.grounded, true);
    assert.equal(r.hitX, false);
    assert.equal(r.hitZ, false);
    assert.equal(r.hitSolidId, null);
  });

  test('horizontal walk on Z = 0 does not snag the floor', () => {
    const r = world.sweepAABB2D(box(1, 0), 3, 0);
    close(r.x, 4);
    assert.equal(r.z, 0);
    assert.equal(r.hitX, false);
    assert.equal(r.grounded, true);
  });

  test('wall stop against r0_wall_left (X = 0)', () => {
    const r = world.sweepAABB2D(box(0.5, 0), -1, 0);
    close(r.x, 0.25);
    assert.equal(r.hitX, true);
    assert.equal(r.hitNormalX, 1);
    assert.equal(r.hitSolidId, 'r0_wall_left');
    assert.equal(r.grounded, true);
  });

  test('wall stop against r0_terrace face (X = 6.0)', () => {
    const r = world.sweepAABB2D(box(5.0, 0), 1.5, 0);
    close(r.x, 5.75);
    assert.equal(r.hitX, true);
    assert.equal(r.hitNormalX, -1);
    assert.equal(r.hitSolidIdX, 'r0_terrace');
  });

  test('ceiling hit against r1_crouch_lintel (Z = 1.25) while crouched', () => {
    const r = world.sweepAABB2D(box(18.3, 0.1, CROUCH), 0, 0.5);
    close(r.z, 1.25 - CROUCH);
    assert.equal(r.hitCeiling, true);
    assert.equal(r.hitNormalZ, -1);
    assert.equal(r.grounded, false);
    assert.equal(r.hitSolidId, 'r1_crouch_lintel');
  });

  test('ceiling hit against room ceiling (Z = 5.5)', () => {
    const r = world.sweepAABB2D(box(2, 3.5), 0, 1);
    close(r.z, 5.5 - STAND);
    assert.equal(r.hitCeiling, true);
    assert.equal(r.hitSolidId, 'r0_ceiling');
  });

  test('corner slide onto terrace top lands at z = 2.0', () => {
    const r = world.sweepAABB2D(box(5.9, 2.3), 1, -0.5);
    assert.equal(r.hitX, false);
    close(r.x, 6.9);
    assert.equal(r.z, 2);
    assert.equal(r.grounded, true);
    assert.equal(r.hitSolidId, 'r0_terrace');
  });

  test('slide down terrace side: clamps X, keeps falling in Z', () => {
    const r = world.sweepAABB2D(box(5.75, 1.0), 0.5, -0.5);
    close(r.x, 5.75);
    assert.equal(r.hitX, true);
    close(r.z, 0.5);
    assert.equal(r.hitZ, false);
    assert.equal(r.grounded, false);
  });

  test('portcullis: closed blocks, lifted 2.4 passes standing', () => {
    const closed = world.sweepAABB2D(box(21.0, 0), 1, 0);
    close(closed.x, 21.35 - W / 2);
    assert.equal(closed.hitSolidIdX, 'r1_gate_door');
    const open = world.sweepAABB2D(box(21.0, 0), 1, 0, GATE_OPEN);
    assert.equal(open.hitX, false);
    close(open.x, 22.0);
    assert.equal(open.grounded, true);
  });

  test('portcullis half-lifted 1.2: blocks standing, passes crouching', () => {
    const stand = world.sweepAABB2D(box(21.0, 0), 1, 0, GATE_HALF);
    assert.equal(stand.hitX, true);
    const crouch = world.sweepAABB2D(box(21.0, 0, CROUCH), 1, 0, GATE_HALF);
    assert.equal(crouch.hitX, false);
    close(crouch.x, 22.0);
  });

  test('loose tile: intact catches player, fallen lets player drop into the pit', () => {
    const intact = world.sweepAABB2D(box(27.6, 0.2), 0, -0.5);
    assert.equal(intact.z, 0);
    assert.equal(intact.grounded, true);
    const fallen = world.sweepAABB2D(box(27.6, 0.2), 0, -0.5, TILE1_FALLEN);
    close(fallen.z, -0.3);
    assert.equal(fallen.grounded, false);
    assert.equal(fallen.hitZ, false);
    const pit = world.sweepAABB2D(box(27.6, -2.0), 0, -2.0, TILE1_FALLEN);
    assert.equal(pit.z, -3);
    assert.equal(pit.hitSolidId, 'r2_pit_floor');
  });

  test('reusable out parameter returns the same reference', () => {
    const out = {};
    const a = world.sweepAABB2D(box(2, 0), 0.1, 0, null, out);
    const b = world.sweepAABB2D(box(5.0, 0), 1.5, 0, null, out);
    assert.equal(a, out);
    assert.equal(b, out);
    assert.equal(out.hitSolidIdX, 'r0_terrace');
  });
});

describe('4. hasHeadroom', () => {
  test('under the crouch lintel', () => {
    assert.equal(world.hasHeadroom(18.3, 0, W, STAND), false);
    assert.equal(world.hasHeadroom(18.3, 0, W, CROUCH), true);
  });

  test('open corridor', () => {
    assert.equal(world.hasHeadroom(2, 0, W, STAND), true);
  });

  test('dynamic gate', () => {
    assert.equal(world.hasHeadroom(21.5, 0, W, STAND), false);
    assert.equal(world.hasHeadroom(21.5, 0, W, STAND, GATE_OPEN), true);
  });
});

describe('5. findLedgeGrab', () => {
  test('matching facing grabs ledge_r0_terrace_left', () => {
    const g = world.findLedgeGrab(5.6, 0, 1, REACH);
    assert.ok(g);
    assert.equal(g.ledge.id, 'ledge_r0_terrace_left');
    close(g.dist, Math.hypot(6.0 - 6.0, 2.0 - 1.8));
  });

  test('wrong facing is rejected even with the ledge inside the reach box', () => {
    // facing -1 at x = 6.4 → reach X [5.6, 6.4] contains x = 6.0, but normalX -1 needs facing +1.
    assert.equal(world.findLedgeGrab(6.4, 0, -1, REACH), null);
  });

  test('out of reach is rejected', () => {
    assert.equal(world.findLedgeGrab(4.0, 0, 1, REACH), null);   // too far in X
    assert.equal(world.findLedgeGrab(5.6, -1.0, 1, REACH), null); // too low
  });

  test('ledge_r0_terrace_right grabbed facing -1', () => {
    const g = world.findLedgeGrab(10.0, 0, -1, REACH);
    assert.equal(g?.ledge.id, 'ledge_r0_terrace_right');
  });

  test('ledge_r2_chasm_far grabbed facing +1 after a short jump', () => {
    const g = world.findLedgeGrab(30.3, -1.5, 1, REACH);
    assert.equal(g?.ledge.id, 'ledge_r2_chasm_far');
  });

  test('hang-space occlusion: ledge_r2_chasm_near blocked by intact tile, free when fallen', () => {
    assert.equal(world.findLedgeGrab(27.5, -1.8, -1, REACH), null);
    const g = world.findLedgeGrab(27.5, -1.8, -1, REACH, TILE1_FALLEN);
    assert.equal(g?.ledge.id, 'ledge_r2_chasm_near');
  });
});

describe('6. queryTriggers', () => {
  test('pressure plate triggers on the floor, not airborne', () => {
    assert.deepEqual(world.queryTriggers(box(15.2, 0)).map((i) => i.id), ['plate_01']);
    assert.equal(world.queryTriggers(box(15.2, 0.4)).length, 0);
  });

  test('loose tiles, spikes and exit door', () => {
    assert.deepEqual(world.queryTriggers(box(27.6, 0)).map((i) => i.id), ['loose_tile_01']);
    assert.deepEqual(world.queryTriggers(box(28.8, 0)).map((i) => i.id), ['loose_tile_02']);
    assert.deepEqual(world.queryTriggers(box(29.0, -3.0)).map((i) => i.id), ['spikes_01']);
    assert.deepEqual(world.queryTriggers(box(34.0, 0)).map((i) => i.id), ['exit_01']);
    assert.equal(world.queryTriggers(box(2, 0)).length, 0);
  });

  test('reusable out array is cleared across calls', () => {
    const out = [];
    assert.equal(world.queryTriggers(box(15.2, 0), out), out);
    assert.equal(out.length, 1);
    world.queryTriggers(box(2, 0), out);
    assert.equal(out.length, 0);
    world.queryTriggers(box(34.0, 0), out);
    assert.deepEqual(out.map((i) => i.id), ['exit_01']);
  });
});

describe('7. raycast2D', () => {
  test('downward ground probe hits Z = 0', () => {
    const h = world.raycast2D(2, 1, 0, -1, 5);
    assert.ok(h);
    close(h.t, 1);
    close(h.z, 0);
    assert.equal(h.normalZ, 1);
    assert.equal(h.normalX, 0);
    assert.equal(h.solidId, 'r0_floor');
  });

  test('ground probe on the room seam at x = 12 still hits the floor', () => {
    const h = world.raycast2D(12, 1, 0, -1, 5);
    close(h.t, 1);
  });

  test('horizontal ray hits closed gate, passes when lifted', () => {
    const h = world.raycast2D(20, 1, 1, 0, 5);
    close(h.t, 1.35);
    assert.equal(h.normalX, -1);
    assert.equal(h.solidId, 'r1_gate_door');
    assert.equal(world.raycast2D(20, 1, 1, 0, 5, GATE_OPEN), null);
  });

  test('upward ray from floor does not self-hit and hits the lintel / ceiling', () => {
    const lintel = world.raycast2D(18.3, 0, 0, 1, 10);
    close(lintel.t, 1.25);
    assert.equal(lintel.normalZ, -1);
    assert.equal(lintel.solidId, 'r1_crouch_lintel');
    const ceil = world.raycast2D(2, 0, 0, 1, 10);
    close(ceil.t, 5.5);
    assert.equal(ceil.solidId, 'r0_ceiling');
  });

  test('t is metric distance for non-normalized directions', () => {
    const h = world.raycast2D(2, 1, 0, -10, 5);
    close(h.t, 1);
    const diag = world.raycast2D(5, 1, 1, 1, 10);
    close(diag.t, Math.SQRT2);
    assert.equal(diag.normalX, -1);
    assert.equal(diag.solidId, 'r0_terrace');
  });

  test('maxDist limits hits; origin inside a solid hits at t = 0', () => {
    assert.equal(world.raycast2D(2, 1, 0, -1, 0.5), null);
    const inside = world.raycast2D(18.3, 2, 1, 0, 5);
    assert.equal(inside.t, 0);
    assert.equal(inside.normalX, 0);
    assert.equal(inside.normalZ, 0);
  });

  test('zero direction or maxDist <= 0 returns null', () => {
    assert.equal(world.raycast2D(2, 1, 0, 0, 5), null);
    assert.equal(world.raycast2D(2, 1, 0, -1, 0), null);
    assert.equal(world.raycast2D(2, 1, 0, -1, -1), null);
  });

  test('reusable out parameter', () => {
    const out = {};
    assert.equal(world.raycast2D(2, 1, 0, -1, 5, null, out), out);
  });
});

describe('8. validatePriors rejects malformed inputs', () => {
  const reject = (mutate, pattern) => {
    const raw = loadRaw();
    mutate(raw);
    assert.throws(() => validatePriors(raw), pattern);
    assert.throws(() => createWorldPriors(raw), pattern);
  };

  test('non-object root', () => {
    assert.throws(() => validatePriors(null), /plain object/);
    assert.throws(() => validatePriors([]), /plain object/);
  });
  test('wrong schemaVersion', () => reject((r) => { r.schemaVersion = 2; }, /schemaVersion/));
  test('empty rooms', () => reject((r) => { r.rooms = []; }, /"rooms" must not be empty/));
  test('inverted room bounds', () => reject((r) => { r.rooms[0].bounds.max[0] = -1; }, /room "room_01_entry"\.bounds/));
  test('invalid camera2d', () => reject((r) => { r.rooms[1].camera2d.fovDeg = 180; }, /fovDeg/));
  test('inverted solid', () => reject((r) => { r.solids[0].max[2] = -1; }, /solid "r0_floor"/));
  test('degenerate collidable solid', () => reject((r) => { r.solids[0].max[2] = r.solids[0].min[2]; }, /degenerate/));
  test('duplicate solid id', () => reject((r) => { r.solids[1].id = r.solids[0].id; }, /duplicate id "r0_floor"/));
  test('duplicate room id', () => reject((r) => { r.rooms[1].id = r.rooms[0].id; }, /duplicate id/));
  test('ledge with unknown solidId', () => reject((r) => { r.ledges[0].solidId = 'missing'; }, /ledge "ledge_r0_terrace_left": unknown solidId/));
  test('ledge with missing solidId', () => reject((r) => { delete r.ledges[0].solidId; }, /unknown solidId/));
  test('ledge with invalid normalX', () => reject((r) => { r.ledges[0].normalX = 0; }, /normalX/));
  test('interactable with broken targetId', () => reject((r) => { r.interactables[0].targetId = 'gate_99'; }, /unknown targetId "gate_99"/));
  test('interactable with unknown kind', () => reject((r) => { r.interactables[0].kind = 'lever'; }, /unknown kind "lever"/));
  test('gate missing liftHeight', () => reject((r) => { delete r.interactables[1].liftHeight; }, /liftHeight/));
  test('loose_tile missing triggerBounds', () => reject((r) => { delete r.interactables[2].triggerBounds; }, /triggerBounds/));
  test('unknown roomId on a solid', () => reject((r) => { r.solids[0].roomId = 'room_99'; }, /unknown roomId "room_99"/));
  test('spawn outside its room bounds', () => reject((r) => { r.spawn.x = 20; }, /spawn .* outside room/));
  test('spawn with invalid facing', () => reject((r) => { r.spawn.facing = 0; }, /facing/));
  test('torch with non-positive intensity', () => reject((r) => { r.torches[0].intensity = 0; }, /intensity/));
});

describe('9. T1R review fixes', () => {
  test('R1: exact-endpoint wall, floor and ceiling contacts are reported as hits', () => {
    const wall = world.sweepAABB2D(box(5, 0), 0.75, 0);       // max X lands exactly on terrace face X = 6
    close(wall.x, 5.75);
    assert.equal(wall.hitX, true);
    assert.equal(wall.hitNormalX, -1);
    assert.equal(wall.hitSolidIdX, 'r0_terrace');
    const leftWall = world.sweepAABB2D(box(0.75, 0), -0.5, 0); // min X lands exactly on X = 0
    assert.equal(leftWall.hitX, true);
    assert.equal(leftWall.hitSolidIdX, 'r0_wall_left');
    const floor = world.sweepAABB2D(box(2, 1), 0, -1);         // lands exactly on Z = 0
    assert.equal(floor.z, 0);
    assert.equal(floor.hitZ, true);
    assert.equal(floor.hitNormalZ, 1);
    assert.equal(floor.grounded, true);
    assert.equal(floor.hitSolidId, 'r0_floor');
    const ceil = world.sweepAABB2D(box(2, 3.25), 0, 0.5);      // head lands exactly on Z = 5.5
    close(ceil.z, 3.75);
    assert.equal(ceil.hitZ, true);
    assert.equal(ceil.hitCeiling, true);
    assert.equal(ceil.hitNormalZ, -1);
    assert.equal(ceil.hitSolidId, 'r0_ceiling');
  });

  test('R2: a moving ledge returns its effective grab point; authored priors untouched', () => {
    const g = world.findLedgeGrab(6.6, 0, 1, REACH, { r0_terrace: { dx: 1 } });
    assert.equal(g?.ledge.id, 'ledge_r0_terrace_left');
    close(g.x, 7);
    close(g.z, 2);
    assert.equal(g.ledge.x, 6);
    assert.equal(world.getSolidById('r0_terrace').min[0], 6);
    const lifted = world.findLedgeGrab(5.6, 0.5, 1, REACH, { r0_terrace: { dz: 0.5 } });
    close(lifted.x, 6);
    close(lifted.z, 2.5);
    const still = world.findLedgeGrab(5.6, 0, 1, REACH);
    close(still.x, 6);
    close(still.z, 2);
  });

  test('R3: ledges on solids outside the gameplay plane are never grabbable', () => {
    const raw = loadRaw();
    raw.solids.find((s) => s.id === 'r0_terrace').min[1] = 1.5; // background platform, Y ∈ [1.5, 2.5]
    const bg = createWorldPriors(raw);
    const walk = bg.sweepAABB2D(box(5, 0), 1.5, 0);
    assert.equal(walk.hitX, false);                              // no collision at Y = 0
    assert.equal(bg.findLedgeGrab(5.6, 0, 1, REACH), null);      // so no grab either
    assert.equal(bg.findLedgeGrab(10.0, 0, -1, REACH), null);
  });

  test('R4: querySolids keeps hit records across misses with a reused out array', () => {
    const out = [];
    world.querySolids(21.25, 0, 21.75, STAND, null, out);
    const rec = out[0];
    assert.equal(rec.id, 'r1_gate_door');
    world.querySolids(1.75, 0, 2.25, STAND, null, out);         // miss
    assert.equal(out.length, 0);
    world.querySolids(21.25, 0, 21.75, STAND, null, out);
    assert.equal(out.length, 1);
    assert.equal(out[0], rec);                                   // same record, no new allocation
    assert.equal(out[0].id, 'r1_gate_door');
  });

  test('R4: findLedgeGrab fills and returns a reusable out object', () => {
    const out = {};
    const a = world.findLedgeGrab(5.6, 0, 1, REACH, null, out);
    assert.equal(a, out);
    assert.equal(out.ledge.id, 'ledge_r0_terrace_left');
    assert.equal(world.findLedgeGrab(4.0, 0, 1, REACH, null, out), null);
    const b = world.findLedgeGrab(30.3, -1.5, 1, REACH, null, out);
    assert.equal(b, out);
    assert.equal(out.ledge.id, 'ledge_r2_chasm_far');
    close(out.x, 30.8);
  });

  test('R5: no torch origin lies inside any solid', () => {
    for (const t of world.torches) {
      const [x, y, z] = t.pos;
      for (const s of world.solids) {
        const inside = x > s.min[0] && x < s.max[0] && y > s.min[1] && y < s.max[1] && z > s.min[2] && z < s.max[2];
        assert.equal(inside, false, `${t.id} is embedded in ${s.id}`);
      }
      assert.equal(world.getRoomAt(x, z).id, t.roomId, `${t.id} outside its room`);
    }
  });
});
