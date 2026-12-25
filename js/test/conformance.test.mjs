/**
 * The JS package against the Python package: the same cases, from
 * test/fixtures.json, which test/fixtures.py writes.
 */

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

import loadMujoco from '@mujoco/mujoco';

import {
  CAR_BODY,
  CAR_PREFIX,
  CAR_XML,
  DRIVE_POS_SENSOR,
  ENCODER,
  IMU_ACCEL_SENSOR,
  IMU_GYRO_SENSOR,
  LIDAR,
  LIDAR_SITE,
  NEORACER_CAR,
  SPEED_LOOP,
  WHEEL_GEOMS,
  actuatorLimits,
  afterStep,
  applyCommand,
  attachCar,
  beforeStep,
  compose,
  driveAngle,
  findCar,
  lidarPose,
  settle,
  settleSteps,
  speedAngle,
  startCar,
  startEncoder,
  startLidar,
  startSpeedLoop,
  stepEncoder,
  stepSpeedLoop,
  spec,
  sweepLidar,
} from '../dist/index.js';

const fixtures = JSON.parse(readFileSync(new URL('./fixtures.json', import.meta.url), 'utf8'));
const trackXml = readFileSync(new URL('../../assets/tracks/loop_corridor.xml', import.meta.url), 'utf8');
const mj = await loadMujoco();
const scene = compose(mj, trackXml);
const { model, car } = scene;

const maxDiff = (a, b) => {
  assert.equal(a.length, b.length);
  return Math.max(...Array.from(a, (x, i) => Math.abs(x - b[i])));
};

test('the composed scene has the parts and the step of the Python one', () => {
  for (const [name, value] of Object.entries(fixtures.sizes)) assert.equal(model[name], value, name);
  assert.equal(model.opt.timestep, fixtures.timestep);
});

test("the contract's names, behind CAR_PREFIX, are parts of the composed car", () => {
  const O = mj.mjtObj;
  const parts = [
    [O.mjOBJ_BODY, CAR_BODY],
    [O.mjOBJ_SITE, LIDAR_SITE],
    [O.mjOBJ_SENSOR, DRIVE_POS_SENSOR],
    [O.mjOBJ_SENSOR, IMU_ACCEL_SENSOR],
    [O.mjOBJ_SENSOR, IMU_GYRO_SENSOR],
    ...WHEEL_GEOMS.map((name) => [O.mjOBJ_GEOM, name]),
  ];
  for (const [type, name] of parts) {
    assert.ok(mj.mj_name2id(model, type.value, CAR_PREFIX + name) >= 0, name);
  }
});

test('the car settles where it settles in Python', () => {
  assert.ok(maxDiff(settle(mj, model).qpos, fixtures.settled_qpos) < 1e-12);
});

test('it settles as many steps as Python at any timestep', () => {
  for (const [dt, steps] of fixtures.settle_steps) assert.equal(settleSteps(dt), steps, `timestep ${dt}`);
});

test('a second of driving ends where it ends in Python, and the encoder agrees', () => {
  const data = settle(mj, model);
  const angle = () => driveAngle(car, data.qpos);
  let state = startEncoder(ENCODER, angle());
  applyCommand(scene, data, { throttle: fixtures.drive.throttle, steer: fixtures.drive.steer });
  for (let i = 0; i < fixtures.drive.steps; i++) {
    mj.mj_step(model, data);
    state = stepEncoder(ENCODER, state, angle(), model.opt.timestep);
  }
  // WebAssembly and native code may round differently; a second drifts by
  // about 1e-14 m.
  assert.ok(maxDiff(data.qpos, fixtures.drive.qpos) < 1e-9);
  assert.ok(Math.abs(state.speed - fixtures.drive.encoder_speed) < 1e-9);
});

test('driveAngle reads drive_pos at the end of a step, where mj_step leaves the sensors at its start', () => {
  const data = settle(mj, model);
  applyCommand(scene, data, { throttle: 0.5, steer: 0 });
  for (let i = 0; i < 10; i++) mj.mj_step(model, data);
  const id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SENSOR.value, CAR_PREFIX + DRIVE_POS_SENSOR);
  const sensor = model.sensor_adr[id];
  const start = data.sensordata[sensor];
  const end = driveAngle(car, data.qpos);
  mj.mj_forward(model, data);
  assert.equal(end, data.sensordata[sensor]);
  assert.notEqual(end, start);
});

test('a turn swept from 13 poses reads what Python reads', () => {
  const data = new mj.MjData(model);
  const pose = (qpos) => {
    data.qpos.set(qpos);
    mj.mj_forward(model, data);
  };
  const instant = { ...LIDAR, latency: 0 }; // so the scan is the turn just swept
  pose(fixtures.sweep.poses[0]);
  let state = startLidar(mj, instant, scene, data);
  for (const qpos of fixtures.sweep.poses.slice(1)) {
    pose(qpos);
    state = sweepLidar(instant, scene, data, state, model.opt.timestep);
  }
  assert.ok(maxDiff(state.scan, fixtures.sweep.scan) < 1e-12);
  assert.equal(state.head, fixtures.sweep.head);
});

test('lidarPose reads from qpos the pose that mj_forward puts in site_xpos and site_xmat', () => {
  // the car tilted with a quaternion that is not of unit length, which
  // MuJoCo normalizes, and with one of zero length, which it takes as the
  // identity
  for (const [name, quat] of [
    ['tilted', [0.9, 0.2, -0.3, 0.1].map((x) => 1.5 * x)],
    ['zero', [0, 0, 0, 0]],
  ]) {
    const data = settle(mj, model);
    data.qpos.set([0.3, -0.2, 0.4], car.free);
    data.qpos.set(quat, car.free + 3);
    mj.mj_forward(model, data);
    const { pos, mat } = lidarPose(car, data.qpos);
    assert.ok(maxDiff(pos, data.site_xpos.subarray(3 * car.lidar, 3 * car.lidar + 3)) < 1e-15, name);
    assert.ok(maxDiff(mat, data.site_xmat.subarray(9 * car.lidar, 9 * car.lidar + 9)) < 1e-15, name);
  }
});

test('a second of beforeStep, mj_step and afterStep ends where the Python racecar ends', () => {
  const { speed, angle, steps, qpos, encoder_speed, throttle, scan, head } = fixtures.racecar;
  const data = settle(mj, model);
  let state = startCar(mj, NEORACER_CAR, scene, data);
  state = { ...state, command: speedAngle(actuatorLimits(model, car), NEORACER_CAR.speedLoop, speed, angle) };
  for (let i = 0; i < steps; i++) {
    beforeStep(scene, data, state);
    mj.mj_step(model, data);
    state = afterStep(NEORACER_CAR, scene, data, state, model.opt.timestep);
  }
  assert.ok(maxDiff(data.qpos, qpos) < 1e-12);
  assert.ok(Math.abs(state.encoder.speed - encoder_speed) < 1e-12);
  assert.ok(Math.abs(state.loop.throttle - throttle) < 1e-12);
  assert.ok(maxDiff(state.lidar.scan, scan) < 1e-9);
  assert.equal(state.lidar.head, head);
});

test('the encoder reports the speeds that Python reports', () => {
  const { angles, speeds } = fixtures.encoder;
  let state = startEncoder(ENCODER, angles[0]);
  const out = angles.slice(1).map((a) => (state = stepEncoder(ENCODER, state, a, fixtures.timestep)).speed);
  assert.deepEqual(out, speeds);
});

test('the speed loop sets the throttles that Python sets', () => {
  const { angles } = fixtures.encoder;
  let state = startSpeedLoop(SPEED_LOOP, angles[0]);
  const out = fixtures.speed_loop.commanded.map(
    (v, i) => (state = stepSpeedLoop(SPEED_LOOP, state, v, angles[i + 1], fixtures.timestep)).throttle,
  );
  assert.deepEqual(out, fixtures.speed_loop.throttles);
});

test('a speed loop that the firmware cannot be is refused at the start', () => {
  const bads = [
    ...['stop_speed', 'pulse_limit', 'full_throttle_pulse', 'max_speed'].map((name) => ({ [name]: 0 })),
    ...['kp', 'ki', 'kd', 'integral_limit', 'error_deadband', 'feed_forward'].map((name) => ({ [name]: -1 })),
    { deadband: 600 },
    { esc_dead_zone: -1 },
    { esc_dead_zone: SPEED_LOOP.full_throttle_pulse },
  ];
  for (const bad of bads) {
    assert.throws(() => startSpeedLoop({ ...SPEED_LOOP, ...bad }, 0), Error, JSON.stringify(bad));
  }
});

test('set_speed_angle asks for the speed and the steer that the Python adapter asks for', () => {
  const limits = actuatorLimits(model, car);
  for (const c of fixtures.commands) {
    const { target, steer } = speedAngle(limits, SPEED_LOOP, c.speed, c.angle, c.max_speed);
    assert.equal(target, c.target);
    const data = new mj.MjData(model);
    applyCommand(scene, data, { throttle: 0, steer });
    assert.equal(data.ctrl[car.steer], c.steer);
  }
});

test("the car stands at the track's start, facing its +X, or at the origin facing +X without one, and not off the world body", () => {
  const start = '<site name="start" pos="0 -2.5 0"/>';
  const replaced = (xml, from, to) => {
    const out = xml.replace(from, to);
    assert.notEqual(out, xml, from);
    return out;
  };
  const yaw = (degrees) => {
    const half = (degrees * Math.PI) / 360;
    return [Math.cos(half), 0, 0, Math.sin(half)];
  };
  const bare = replaced(trackXml, start, '');
  const tracks = [
    ['loop', trackXml, [0, -2.5], yaw(0)],
    ['turned', replaced(trackXml, start, '<site name="start" pos="1 -2 0" euler="0 0 30"/>'), [1, -2], yaw(30)],
    // Without a start, whatever the track's site defaults.
    ...['<site quat="0 0 0 1"/>', '<site euler="0 0 1.2"/>', '<site fromto="0 0 0 1 1 1" size=".01"/>'].map(
      (site) => [site, replaced(bare, '<default>', `<default>${site}`), [0, 0], yaw(0)],
    ),
  ];
  for (const [name, xml, xy, quat] of tracks) {
    const placed = compose(mj, xml);
    const data = new mj.MjData(placed.model);
    mj.mj_forward(placed.model, data);
    const b = placed.car.body;
    assert.ok(maxDiff(Array.from(data.xquat.subarray(4 * b, 4 * b + 4)), quat) < 1e-9, name);
    assert.ok(maxDiff(Array.from(data.xpos.subarray(3 * b, 3 * b + 2)), xy) < 1e-9, name);
  }
  const nested = replaced(bare, '<body name="walls">', `<body name="walls">${start}`);
  assert.throws(() => compose(mj, nested), /world body/);
});

test('cars attached behind prefixes share one scene, and findCar finds each by its prefix', () => {
  const shared = mj.parseXMLString(trackXml);
  const prefixes = [CAR_PREFIX, 'car1/'];
  for (const prefix of prefixes) attachCar(mj, shared, mj.parseXMLString(CAR_XML), prefix);
  const both = mj.mj_compile(shared);
  assert.ok(both, mj.mjs_getError(shared));
  // Each car is the whole car: twice the actuators and sensors of one alone.
  assert.equal(both.nu, 2 * model.nu);
  assert.equal(both.opt.timestep, fixtures.timestep);
  assert.equal(both.nsensordata, 2 * model.nsensordata);
  const cars = prefixes.map((prefix) => findCar(mj, shared, both, prefix));
  const O = mj.mjtObj;
  prefixes.forEach((prefix, k) => {
    assert.equal(cars[k].body, mj.mj_name2id(both, O.mjOBJ_BODY.value, prefix + CAR_BODY), prefix);
    assert.equal(cars[k].lidar, mj.mj_name2id(both, O.mjOBJ_SITE.value, prefix + LIDAR_SITE), prefix);
  });
  for (const part of Object.keys(car)) assert.notEqual(cars[0][part], cars[1][part], part);
  // The first car, behind CAR_PREFIX, is compose's car.
  assert.deepEqual(cars[0], car);
});

test('a LiDAR that is not a scan is refused at the start', () => {
  const data = settle(mj, model);
  for (const bad of [{ slots: 1.5 }, { slots: 0 }, { scan_rate: 0 }, { max_range: -1 }, { field: 7 }]) {
    assert.throws(() => startLidar(mj, { ...LIDAR, ...bad }, scene, data), Error, JSON.stringify(bad));
  }
});

test('an encoder that the firmware cannot be is refused at the start', () => {
  for (const bad of [{ window: 0 }, { window: -0.02 }, { alpha: 0 }, { alpha: -1 }, { alpha: 1.5 }]) {
    assert.throws(() => startEncoder({ ...ENCODER, ...bad }, 0), Error, JSON.stringify(bad));
  }
});

test('a car whose ranges are not symmetric about 0 has no limits, but takes direct commands', () => {
  for (const [actuator, range] of [['steer_servo', '-.2 .4'], ['motor', '0 7.4']]) {
    const pattern = new RegExp(`(<[a-z]+ name="${actuator}"[^>]*?ctrlrange=")[^"]*(")`, 's');
    const xml = CAR_XML.replace(pattern, `$1${range}$2`);
    assert.notEqual(xml, CAR_XML, actuator);
    const odd = compose(mj, trackXml, xml);
    assert.throws(() => actuatorLimits(odd.model, odd.car), /ctrlrange/, actuator);
    // A direct command needs no symmetric range, as sim.apply_command.
    const data = new mj.MjData(odd.model);
    applyCommand(odd, data, { throttle: 0.5, steer: 0.1 });
    assert.equal(data.ctrl[odd.car.steer], 0.1);
    assert.equal(data.ctrl[odd.car.drive], 0.5 * odd.model.actuator_ctrlrange[2 * odd.car.drive + 1]);
  }
});

test("the NeoRacer's parameters are Python's derive(NEORACER)", () => {
  assert.deepEqual(spec.NEORACER_PARAMS, fixtures.params);
  assert.equal(spec.NEORACER.chassis.wheelbase.status.kind, 'Measured');
});
