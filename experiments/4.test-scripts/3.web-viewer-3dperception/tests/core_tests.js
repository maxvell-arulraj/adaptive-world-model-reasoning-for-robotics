/* core_tests.js: known-answer tests of viewer-core.js.
 * Runs in a browser (tests/test_core.html, real canvas) and in a bare JavaScript runtime
 * (node / gjs through tests/run_tests.sh, mock canvas context). */
(function (root, factory) {
  if (typeof module === "object" && module.exports) { module.exports = factory(); }
  else { root.runCoreTests = factory(); }
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  /** Minimal CanvasRenderingContext2D stand-in for runtimes without a canvas. */
  function makeMockContext() {
    const noop = () => {};
    return { font: "", lineCap: "", lineJoin: "", textBaseline: "", fillStyle: "", strokeStyle: "", lineWidth: 1,
             measureText: (t) => ({ width: 6 * String(t).length }),
             save: noop, restore: noop, fillRect: noop, fillText: noop, beginPath: noop, moveTo: noop, lineTo: noop,
             stroke: noop, closePath: noop, fill: noop, arc: noop };
  }

  /** @returns {{lines: string[], pass: number, fail: number}} */
  function runCoreTests(C, ctx, opts) {
    opts = opts || {};
    const lines = [];
    let pass = 0, fail = 0;
    const check = (name, cond, info) => { if (cond) pass++; else fail++; lines.push(`${cond ? "ok  " : "FAIL"} ${name}${info !== undefined ? " -> " + info : ""}`); };
    const near = (a, b, tol) => Math.abs(a - b) <= tol;
    const vecNear = (a, b, tol) => a.length === b.length && a.every((x, i) => near(x, b[i], tol));

    // ---- camera and projection (values cross-checked with the Python tests of episode_to_perception.py)
    const cam = C.DEFAULT_CAMERA, R = cam.xmat_world_from_cam, p0 = cam.position_xyz;
    check("xmat matches MuJoCo cam_xmat of front_pixels",
          near(R[0][1], -0.628104, 2e-6) && near(R[0][2], 0.778129, 2e-6) && near(R[1][0], 1, 1e-12) && near(R[2][1], 0.778129, 2e-6) && near(R[2][2], 0.628104, 2e-6));
    let orth = true;
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) { let s = 0; for (let k = 0; k < 3; k++) s += R[k][i] * R[k][j]; if (!near(s, i === j ? 1 : 0, 1e-12)) orth = false; }
    check("xmat is orthonormal", orth);
    check("focal length = 112 / tan(22.5 deg)", near(cam.focal_px, 112 / Math.tan(Math.PI / 8), 1e-9), cam.focal_px);
    const P = C.makeProjector(cam);
    const o = P([0, 0, 0]);
    check("world origin (robot base) projects to (115.1, 75.6), depth 1.221 m", near(o.u, 115.1, 0.15) && near(o.v, 75.6, 0.15) && near(o.depth, 1.2207, 0.002), JSON.stringify(o));
    const ahead = [p0[0] - R[0][2], p0[1] - R[1][2], p0[2] - R[2][2]];
    const a = P(ahead);
    check("1 m along the viewing direction projects to the image centre", near(a.u, 112, 1e-9) && near(a.v, 112, 1e-9) && near(a.depth, 1, 1e-9));
    const right = P([ahead[0] + 0.1 * R[0][0], ahead[1] + 0.1 * R[1][0], ahead[2] + 0.1 * R[2][0]]);
    check("camera +x goes right by 0.1 * focal", near(right.u - 112, 0.1 * cam.focal_px, 1e-9) && near(right.v, 112, 1e-9));
    const up = P([ahead[0] + 0.1 * R[0][1], ahead[1] + 0.1 * R[1][1], ahead[2] + 0.1 * R[2][1]]);
    check("camera +y goes up (smaller v)", near(112 - up.v, 0.1 * cam.focal_px, 1e-9) && near(up.u, 112, 1e-9));
    check("point behind the camera -> null", P([p0[0] + R[0][2], p0[1] + R[1][2], p0[2] + R[2][2]]) === null);
    const idCam = C.cameraFromXyaxes([0, 0, 0], [1, 0, 0, 0.3, 1, 0], 90, 100, 100, "id");
    check("cameraFromXyaxes orthonormalises a skewed y like MuJoCo", vecNear(idCam.xmat_world_from_cam.flat(), [1, 0, 0, 0, 1, 0, 0, 0, 1], 1e-12));
    check("identity camera: (0.5, 0.5, -1) -> (75, 25)", (() => { const q = C.makeProjector(idCam)([0.5, 0.5, -1]); return near(q.u, 75, 1e-9) && near(q.v, 25, 1e-9) && near(q.depth, 1, 1e-9); })());

    // ---- rotations
    check("quatToMat(identity) = I", vecNear(C.quatToMat([1, 0, 0, 0]).flat(), [1, 0, 0, 0, 1, 0, 0, 0, 1], 1e-12));
    const yaw = 0.7;
    check("quatToMat(yaw quaternion) = yawToMat(yaw)", vecNear(C.quatToMat([Math.cos(yaw / 2), 0, 0, Math.sin(yaw / 2)]).flat(), C.yawToMat(yaw).flat(), 1e-12));
    check("yawToMat(pi/2) maps x axis to +y", vecNear(C.yawToMat(Math.PI / 2).map((r) => r[0]), [0, 1, 0], 1e-12));
    check("dataset quaternion [-0.937, 0, 0, 0.35] has yaw -0.715", (() => { const M = C.quatToMat([-0.937, 0, 0, 0.35]); return near(Math.atan2(M[1][0], M[0][0]), -0.7153, 2e-3); })());

    // ---- overlay item discovery on a sample state (single cube + one obstacle)
    const state = {
      step: 65, row: 8507, time: 3.25, success: true, reward: 1, image: "images/step_0065.png",
      gripper: { position_xyz: [0.461, -0.074, 0.052], yaw: 1.817, state: "holding", height_state: "low", in_contact: true, held_block: 0,
                 closure: 0.561, contact_raw: 1.0, inputs: { proprio_effector_pos: [0.461, -0.074, 0.052], proprio_effector_yaw: 1.817 } },
      cube: { block_id: 0, position_xyz: [0.462, -0.080, 0.048], yaw: -1.324, quat_wxyz: [-0.789, 0.005, 0.015, 0.615], state: "lifted", inputs: { privileged_block_0_pos: [0.462, -0.080, 0.048] } },
      cube_rel_gripper: { delta_xyz: [0.001, -0.006, -0.004], distance: 0.0073, state: "in_gripper", yaw_state: "aligned", inputs: {} },
      target: { position_xyz: [0.454, -0.068, 0.02], yaw: -1.304, inputs: {} },
      target_rel_gripper: { delta_xyz: [-0.007, 0.006, -0.032], distance: 0.033, distance_xy: 0.0092, dz: -0.032, azimuth: 2.4329, elevation: -1.2907,
                            direction_xy: "centered", direction_z: "below", yaw_rel: -3.1214, yaw_rel_sym: 0.0202, state: "above_target", yaw_state: "aligned", inputs: {} },
      target_rel_cube: { delta_xyz: [-0.008, 0.012, -0.028], distance: 0.031, state: "at_target", at_target: true, yaw_state: "aligned", inputs: {} },
      obstacles: [{ block_id: 1, position_xyz: [0.3, 0.3, 0.02], yaw: 0.0, height_state: "on_table",
                    rel_gripper: { delta_xyz: [-0.161, 0.374, -0.032], distance: 0.41, state: "far", yaw_state: "misaligned" }, inputs: {} }],
      expert_action: { values: [-0.151, 0.021, -0.765, 0.016, 0.389], move: "move_down", gripper: "close", inputs: { action: [-0.151, 0.021, -0.765, 0.016, 0.389] } },
    };
    const it = C.collectOverlayItems(state);
    const ids = (arr) => arr.map((x) => x.id);
    check("points: gripper, cube, target, obstacles[0]", JSON.stringify(ids(it.points)) === JSON.stringify(["point.gripper", "point.cube", "point.target", "point.obstacles[0]"]), ids(it.points).join(","));
    check("frames: world + gripper (yaw) + cube (quat) + target (yaw) + obstacle", JSON.stringify(ids(it.frames)) === JSON.stringify(["frame.world", "frame.gripper", "frame.cube", "frame.target", "frame.obstacles[0]"]), ids(it.frames).join(","));
    check("vectors: 3 top-level rel sections + obstacle rel_gripper + expert action", JSON.stringify(ids(it.vectors)) === JSON.stringify(["vector.cube_rel_gripper", "vector.target_rel_gripper", "vector.target_rel_cube", "vector.obstacles[0].rel_gripper", "vector.expert_action"]), ids(it.vectors).join(","));
    const vCG = it.vectors[0], vCT = it.vectors[2], vOb = it.vectors[3], vEA = it.vectors[4];
    check("cube_rel_gripper arrow starts at the gripper and uses delta_xyz", vCG.origin === state.gripper.position_xyz && vCG.delta === state.cube_rel_gripper.delta_xyz && vCG.label === "gripper → cube");
    check("target_rel_cube arrow starts at the cube", vCT.origin === state.cube.position_xyz && vCT.label === "cube → target");
    check("obstacle rel_gripper arrow starts at the gripper", vOb.origin === state.gripper.position_xyz && vOb.label === "gripper → obstacles[0]");
    check("expert action arrow: scaled, hidden by default, from the gripper", vEA.scaled === true && vEA.defaultVisible === false && vEA.origin === state.gripper.position_xyz && vecNear(vEA.delta, [-0.151, 0.021, -0.765], 1e-12));
    check("cube frame uses the quaternion (tilted z axis), gripper frame keeps z up", !near(it.frames[2].R[2][2], 1, 1e-6) && near(it.frames[1].R[2][2], 1, 1e-12));
    const noAction = C.collectOverlayItems(Object.assign({}, state, { expert_action: { values: [null, null, null, null, null], move: "none", gripper: "none" } }));
    check("null action (last step) -> no expert action arrow", !ids(noAction.vectors).includes("vector.expert_action"));
    check("empty state -> only the world frame", (() => { const e = C.collectOverlayItems({}); return e.points.length === 0 && e.vectors.length === 0 && e.frames.length === 1; })());
    check("default colours: known ids fixed, unknown ids from the palette", C.defaultColor("point.gripper") === "#00e5ff" && /^#[0-9a-f]{6}$/.test(C.defaultColor("point.obstacles[3]")));

    // ---- table rows
    const rows = C.flattenState(state);
    const find = (section, field) => rows.find((r) => r.section === section && r.field === field);
    check("context rows for scalars", find("context", "step").value === 65 && find("context", "step").kind === "context");
    check("success is a state row", find("context", "success").kind === "state");
    check("gripper.state is a state row, gripper.closure a value row", find("gripper", "state").kind === "state" && find("gripper", "closure").kind === "value");
    check("inputs are flattened as input rows", find("gripper", "inputs.proprio_effector_yaw").kind === "input" && find("gripper", "inputs.proprio_effector_yaw").value === 1.817);
    check("nested obstacle rel_gripper fields get dotted names", find("obstacles[0]", "rel_gripper.distance").value === 0.41);
    check("expert_action.gripper is a state row", find("expert_action", "gripper").kind === "state");
    check("every row has a section and a field", rows.every((r) => typeof r.section === "string" && typeof r.field === "string"));
    check("formatValue keeps precision and formats arrays / null", C.formatValue([0.46117529929913, -0.07441729873707333]) === "[0.46117529929913, -0.07441729873707333]" && C.formatValue(null) === "null" && C.formatValue(true) === "true");

    // ---- chip companions (values a state chip was derived from)
    const comp = (section, field) => C.chipCompanions(state, { section, field }).map((c) => `${c.field}=${C.formatChipValue(c.value)}`).join(" ");
    check("target_rel_gripper.state -> distance, distance_xy, dz, direction_xy, direction_z",
          comp("target_rel_gripper", "state") === "distance=0.033 distance_xy=0.009 dz=-0.032 direction_xy=centered direction_z=below", comp("target_rel_gripper", "state"));
    check("target_rel_gripper.yaw_state -> yaw_rel_sym", comp("target_rel_gripper", "yaw_state") === "yaw_rel_sym=0.020", comp("target_rel_gripper", "yaw_state"));
    check("gripper.state -> closure, contact_raw", comp("gripper", "state") === "closure=0.561 contact_raw=1", comp("gripper", "state"));
    check("gripper.height_state -> z", comp("gripper", "height_state") === "z=0.052", comp("gripper", "height_state"));
    check("cube.state -> z (no distance / closure in that section)", comp("cube", "state") === "z=0.048", comp("cube", "state"));
    check("nested obstacles[0].rel_gripper.state -> distance", comp("obstacles[0]", "rel_gripper.state") === "distance=0.410", comp("obstacles[0]", "rel_gripper.state"));
    check("context.success -> reward", comp("context", "success") === "reward=1", comp("context", "success"));
    check("expert_action.move -> values", comp("expert_action", "move") === "values=[-0.151, 0.021, -0.765, 0.016, 0.389]", comp("expert_action", "move"));
    check("fields without companions -> none", C.chipCompanions(state, { section: "gripper", field: "held_block" }).length === 0 && C.chipCompanions(state, { section: "missing", field: "state" }).length === 0);
    check("formatChipValue: 3 decimals, integers kept, arrays element-wise", C.formatChipValue(0.26312) === "0.263" && C.formatChipValue(65) === "65" && C.formatChipValue([1, 0.5]) === "[1, 0.500]" && C.formatChipValue("far") === "far");

    // ---- drawing (real canvas in a browser, mock context elsewhere): no exception, counts, visibility
    const drawn = C.drawOverlay(ctx, it, P, { zoom: 1, axisLength: 0.05, lineWidth: 2, labels: true, actionScale: 0.05 });
    check("drawOverlay draws all visible items (expert action hidden by default)", drawn.frames === 5 && drawn.points === 4 && drawn.vectors === 4, JSON.stringify(drawn));
    const drawn2 = C.drawOverlay(ctx, it, P, { zoom: 3, labels: false, visible: { "frame.world": false, "point.cube": false, "vector.expert_action": true } });
    check("visibility overrides are honoured", drawn2.frames === 4 && drawn2.points === 3 && drawn2.vectors === 5, JSON.stringify(drawn2));
    if (opts.checkPixels && ctx.getImageData) {
      const px = ctx.getImageData(0, 0, 224, 224).data;
      let painted = 0;
      for (let i = 3; i < px.length; i += 4) if (px[i] > 0) painted++;
      check("something was painted on the canvas", painted > 100, painted);
    }
    return { lines, pass, fail };
  }

  runCoreTests.makeMockContext = makeMockContext;
  return runCoreTests;
});
