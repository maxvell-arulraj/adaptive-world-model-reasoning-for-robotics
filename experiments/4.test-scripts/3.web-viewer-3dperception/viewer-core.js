/* viewer-core.js: DOM-free helpers for the 3D perception web viewer.
 * Shared by index.html and tests/test_core.html (classic script -> window.ViewerCore).
 *
 * Conventions (same as episode_to_perception.py):
 *   - world frame: x, y on the table, z up; metres and radians
 *   - camera block: pinhole model, columns of xmat_world_from_cam = camera x (right), y (up), z (backward)
 *     axes in world coordinates; p_cam = xmat^T (p_world - position);
 *     u = cx + f * p_cam.x / -p_cam.z ; v = cy - f * p_cam.y / -p_cam.z  (u right, v down)
 *   - quaternions are [w, x, y, z]
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) { module.exports = factory(); }
  else { root.ViewerCore = factory(); }
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  // ------------------------------------------------------------------ maths
  const I3 = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  const norm3 = (v) => Math.hypot(v[0], v[1], v[2]);
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const unit = (v) => { const n = norm3(v); return [v[0] / n, v[1] / n, v[2] / n]; };
  const isVec3 = (v) => Array.isArray(v) && v.length === 3 && v.every(Number.isFinite);
  const isQuat = (v) => Array.isArray(v) && v.length === 4 && v.every(Number.isFinite);
  /** origin + R[:, axis] * length  (R columns are the frame axes in world coordinates). */
  const alongAxis = (origin, R, axis, length) => [
    origin[0] + R[0][axis] * length, origin[1] + R[1][axis] * length, origin[2] + R[2][axis] * length];

  /** Camera block from a MuJoCo `pos` / `xyaxes` definition (same orthonormalisation as MuJoCo). */
  function cameraFromXyaxes(pos, xyaxes, fovyDeg, width, height, name) {
    const x = unit(xyaxes.slice(0, 3));
    const z = unit(cross(x, xyaxes.slice(3, 6)));
    const y = cross(z, x);
    const xmat = [[x[0], y[0], z[0]], [x[1], y[1], z[1]], [x[2], y[2], z[2]]];
    const focal = (height / 2) / Math.tan((fovyDeg * Math.PI / 180) / 2);
    return { name, position_xyz: pos.slice(), xmat_world_from_cam: xmat, fovy_deg: fovyDeg, width, height,
             focal_px: focal, principal_point: [width / 2, height / 2] };
  }

  /** `front_pixels` camera of the OGBench / stable-worldmodel cube env (used when the JSON has no camera block). */
  const DEFAULT_CAMERA = cameraFromXyaxes([1.053, -0.014, 0.639], [0, 1, 0, -0.628, 0.001, 0.778], 45, 224, 224,
                                          "front_pixels (viewer built-in default)");

  /** Returns project(pWorld) -> {u, v, depth} in continuous image pixels, or null when behind the camera. */
  function makeProjector(cam) {
    const R = cam.xmat_world_from_cam, p0 = cam.position_xyz, f = cam.focal_px;
    const cx = cam.principal_point[0], cy = cam.principal_point[1];
    return function project(p) {
      const d = [p[0] - p0[0], p[1] - p0[1], p[2] - p0[2]];
      const xc = R[0][0] * d[0] + R[1][0] * d[1] + R[2][0] * d[2];
      const yc = R[0][1] * d[0] + R[1][1] * d[1] + R[2][1] * d[2];
      const zc = R[0][2] * d[0] + R[1][2] * d[1] + R[2][2] * d[2];
      const depth = -zc;
      if (!(depth > 1e-6)) return null;
      return { u: cx + f * xc / depth, v: cy - f * yc / depth, depth };
    };
  }

  /** Rotation matrix (columns = frame axes in world) of a [w, x, y, z] quaternion. */
  function quatToMat(q) {
    const n = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
    const w = q[0] / n, x = q[1] / n, y = q[2] / n, z = q[3] / n;
    return [
      [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ];
  }

  /** Rotation about world z by `yaw` (gripper and target frames: yaw only, z stays up). */
  function yawToMat(yaw) {
    const c = Math.cos(yaw), s = Math.sin(yaw);
    return [[c, -s, 0], [s, c, 0], [0, 0, 1]];
  }

  // ------------------------------------------------------------ overlay items
  /** Keys whose string / boolean values are discrete states (highlighted in the table and chips). */
  const STATE_KEYS = new Set(["state", "height_state", "yaw_state", "at_target", "in_contact", "move", "gripper",
                              "held_block", "success"]);

  /** [name, object] pairs for the sections of a state; arrays of objects become `name[i]`. */
  function sectionsOf(state) {
    const out = [];
    for (const [k, v] of Object.entries(state || {})) {
      if (k === "inputs" || v === null || typeof v !== "object") continue;
      if (Array.isArray(v)) {
        v.forEach((o, i) => { if (o && typeof o === "object" && !Array.isArray(o)) out.push([`${k}[${i}]`, o]); });
      } else {
        out.push([k, v]);
      }
    }
    return out;
  }

  /**
   * Data-driven discovery of what to draw for one state:
   *   - every section with `position_xyz`            -> a point (circle)
   *   - ... with `quat_wxyz` or `yaw` as well         -> a reference frame (x, y, z axes)
   *   - every `<a>_rel_<b>` section with `delta_xyz`  -> an arrow from b's position to a's position
   *   - every nested `rel_<b>` object (obstacles)     -> an arrow from b's position
   *   - `expert_action.values[0:3]`                   -> an arrow from the gripper, scaled (off by default)
   *   - the world frame is always present.
   */
  function collectOverlayItems(state) {
    const sections = sectionsOf(state);
    const byName = Object.fromEntries(sections);
    const posOf = (name) => { const s = byName[name]; return s && isVec3(s.position_xyz) ? s.position_xyz : null; };
    const points = [], vectors = [];
    const frames = [{ id: "frame.world", label: "world", origin: [0, 0, 0], R: I3 }];
    for (const [name, s] of sections) {
      if (isVec3(s.position_xyz)) {
        points.push({ id: `point.${name}`, label: name, world: s.position_xyz });
        const R = isQuat(s.quat_wxyz) ? quatToMat(s.quat_wxyz) : (Number.isFinite(s.yaw) ? yawToMat(s.yaw) : null);
        if (R) frames.push({ id: `frame.${name}`, label: name, origin: s.position_xyz, R });
      }
      const m = /^(.+)_rel_(.+)$/.exec(name);
      if (m && isVec3(s.delta_xyz)) {
        const o = posOf(m[2]);
        if (o) vectors.push({ id: `vector.${name}`, label: `${m[2]} → ${m[1]}`, origin: o, delta: s.delta_xyz, section: name });
      }
      for (const [k, v] of Object.entries(s)) {
        const mm = /^rel_(.+)$/.exec(k);
        if (mm && v && typeof v === "object" && isVec3(v.delta_xyz)) {
          const o = posOf(mm[1]);
          if (o) vectors.push({ id: `vector.${name}.${k}`, label: `${mm[1]} → ${name}`, origin: o, delta: v.delta_xyz, section: `${name}.${k}` });
        }
      }
    }
    const ea = byName.expert_action, g = posOf("gripper");
    if (ea && Array.isArray(ea.values) && ea.values.length >= 3 && g && ea.values.slice(0, 3).every(Number.isFinite)) {
      vectors.push({ id: "vector.expert_action", label: "expert action (scaled)", origin: g, delta: ea.values.slice(0, 3),
                     scaled: true, defaultVisible: false, section: "expert_action" });
    }
    return { points, frames, vectors };
  }

  const DEFAULT_COLORS = {
    "frame.world": "#ffffff", "frame.gripper": "#00e5ff", "frame.cube": "#ffd400", "frame.target": "#7cff4d",
    "point.gripper": "#00e5ff", "point.cube": "#ffd400", "point.target": "#7cff4d",
    "vector.cube_rel_gripper": "#ffd400", "vector.target_rel_gripper": "#7cff4d", "vector.target_rel_cube": "#ffffff",
    "vector.expert_action": "#ff4dff",
  };
  const PALETTE = ["#ff9f40", "#ff4dff", "#4dd2ff", "#c6ff4d", "#ff6b6b", "#b48bff", "#4dffc3"];
  function defaultColor(id) {
    if (DEFAULT_COLORS[id]) return DEFAULT_COLORS[id];
    let h = 0;
    for (const c of id) h = (h * 31 + c.charCodeAt(0)) >>> 0;
    return PALETTE[h % PALETTE.length];
  }

  // -------------------------------------------------------------------- table
  /** Flattens one state into rows {section, field, value, kind} with kind in context | value | state | input. */
  function flattenState(state) {
    const rows = [];
    for (const [k, v] of Object.entries(state || {})) {
      if (v === null || typeof v !== "object") {
        rows.push({ section: "context", field: k, value: v, kind: isStateValue(k, v) ? "state" : "context" });
      } else if (Array.isArray(v)) {
        if (v.length && v.every((o) => o && typeof o === "object" && !Array.isArray(o))) {
          v.forEach((o, i) => flattenSection(`${k}[${i}]`, o, rows, ""));
        } else {
          rows.push({ section: "context", field: k, value: v, kind: "context" });
        }
      } else {
        flattenSection(k, v, rows, "");
      }
    }
    return rows;
  }
  const isStateValue = (key, v) => STATE_KEYS.has(key) && (typeof v === "string" || typeof v === "boolean" || v === null || Number.isInteger(v));
  function flattenSection(section, obj, rows, prefix) {
    for (const [k, v] of Object.entries(obj)) {
      const field = prefix + k;
      if (k === "inputs" && v && typeof v === "object" && !Array.isArray(v)) {
        for (const [ik, iv] of Object.entries(v)) rows.push({ section, field: `${field}.${ik}`, value: iv, kind: "input" });
      } else if (v && typeof v === "object" && !Array.isArray(v)) {
        flattenSection(section, v, rows, field + ".");
      } else {
        rows.push({ section, field, value: v, kind: isStateValue(k, v) ? "state" : "value" });
      }
    }
  }

  /** Readable text for a JSON value (numbers keep their full precision). */
  function formatValue(v) {
    if (v === null || v === undefined) return "null";
    if (Array.isArray(v)) return "[" + v.map(formatValue).join(", ") + "]";
    if (typeof v === "object") return JSON.stringify(v);
    return String(v);
  }

  // -------------------------------------------------------------------- chips
  /** Object that holds `field` of `section` in `state` (follows dotted fields and `name[i]` sections). */
  function resolveFieldObject(state, section, field) {
    let obj;
    if (section === "context") obj = state;
    else {
      const m = /^(.+)\[(\d+)\]$/.exec(section);
      obj = m ? (state[m[1]] || [])[Number(m[2])] : state[section];
    }
    const parts = field.split(".");
    for (let i = 0; i < parts.length - 1 && obj; i++) obj = obj[parts[i]];
    return obj && typeof obj === "object" ? obj : null;
  }

  /** For each state field, the fields of the same section the state was derived from (shown next to the chip). */
  const CHIP_COMPANIONS = {
    state: ["distance", "distance_xy", "dz", "direction_xy", "direction_z", "closure", "closure_velocity", "contact_raw"],
    yaw_state: ["yaw_rel_sym"],
    in_contact: ["contact_raw"],
    at_target: ["distance"],
    success: ["reward"],
    move: ["values"],
    gripper: ["values"],
  };

  /** Companion values of a state row: [{field, value}], e.g. yaw_state -> yaw_rel_sym. */
  function chipCompanions(state, row) {
    const obj = resolveFieldObject(state, row.section, row.field);
    if (!obj) return [];
    const key = row.field.split(".").pop();
    const names = CHIP_COMPANIONS[key] || [];
    const out = names.filter((n) => n in obj && obj[n] !== undefined && obj[n] !== null).map((n) => ({ field: n, value: obj[n] }));
    if (key === "height_state" && isVec3(obj.position_xyz)) out.push({ field: "z", value: obj.position_xyz[2] });
    if (key === "state" && !out.length && isVec3(obj.position_xyz)) out.push({ field: "z", value: obj.position_xyz[2] });
    return out;
  }

  /** Compact text for chip companions: 3 decimals for non-integer numbers, arrays element-wise. */
  function formatChipValue(v) {
    if (typeof v === "number") return Number.isInteger(v) ? String(v) : v.toFixed(3);
    if (Array.isArray(v)) return "[" + v.map(formatChipValue).join(", ") + "]";
    return formatValue(v);
  }

  // ------------------------------------------------------------------ drawing
  /**
   * Draws frames, vectors and points on a 2D canvas context whose unit is one image pixel * s.zoom.
   * s = { zoom, axisLength (m), lineWidth, actionScale (m per action unit), labels (bool),
   *       axisColors {x, y, z}, colors {id: css}, visible {id: bool} }
   * Returns the number of drawn items per kind.
   */
  function drawOverlay(ctx, items, project, s) {
    const zoom = s.zoom || 1, lw = s.lineWidth || 2, L = Number.isFinite(s.axisLength) ? s.axisLength : 0.05;
    const axisColors = s.axisColors || { x: "#ff4d4d", y: "#4dff4d", z: "#4d8bff" };
    const colorOf = (it) => (s.colors && s.colors[it.id]) || defaultColor(it.id);
    const visible = (it) => (s.visible && it.id in s.visible) ? !!s.visible[it.id] : it.defaultVisible !== false;
    const toC = (p) => { const q = project(p); return q ? { x: q.u * zoom, y: q.v * zoom } : null; };
    const fontPx = Math.max(10, Math.round(3.5 * zoom));
    ctx.font = `${fontPx}px system-ui, -apple-system, "Segoe UI", Roboto, sans-serif`;
    ctx.lineCap = "round"; ctx.lineJoin = "round"; ctx.textBaseline = "middle";

    const label = (text, at, color, dx, dy) => {
      if (!s.labels) return;
      const w = ctx.measureText(text).width;
      ctx.save();
      ctx.fillStyle = "rgba(0,0,0,0.6)";
      ctx.fillRect(at.x + dx - 2, at.y + dy - fontPx / 2 - 1, w + 4, fontPx + 2);
      ctx.fillStyle = color;
      ctx.fillText(text, at.x + dx, at.y + dy);
      ctx.restore();
    };
    const arrow = (a, b, color, width) => {
      ctx.save();
      ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = width;
      ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
      const ang = Math.atan2(b.y - a.y, b.x - a.x), len = Math.hypot(b.x - a.x, b.y - a.y);
      const h = Math.min(4 + 2.5 * width, Math.max(3, len * 0.35));
      ctx.beginPath(); ctx.moveTo(b.x, b.y);
      ctx.lineTo(b.x - h * Math.cos(ang - Math.PI / 6), b.y - h * Math.sin(ang - Math.PI / 6));
      ctx.lineTo(b.x - h * Math.cos(ang + Math.PI / 6), b.y - h * Math.sin(ang + Math.PI / 6));
      ctx.closePath(); ctx.fill();
      ctx.restore();
    };
    const dot = (c, color, r) => { ctx.save(); ctx.fillStyle = color; ctx.beginPath(); ctx.arc(c.x, c.y, r, 0, 2 * Math.PI); ctx.fill(); ctx.restore(); };
    const ring = (c, color, r, width) => { ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = width; ctx.beginPath(); ctx.arc(c.x, c.y, r, 0, 2 * Math.PI); ctx.stroke(); ctx.restore(); };

    const drawn = { frames: 0, vectors: 0, points: 0 };
    for (const f of items.frames || []) {
      if (!visible(f)) continue;
      const o = toC(f.origin);
      if (!o) continue;
      ["x", "y", "z"].forEach((name, i) => {
        const t = toC(alongAxis(f.origin, f.R, i, L));
        if (!t) return;
        arrow(o, t, axisColors[name], lw);
        label(name, t, axisColors[name], 4, -4);
      });
      const col = colorOf(f);
      dot(o, col, Math.max(2, 1.2 * zoom));
      // The point with the same name (same origin) draws the name; avoid a duplicate label.
      const namedByPoint = (items.points || []).some((p) => p.label === f.label && visible(p));
      if (!namedByPoint) label(f.label, o, col, -ctx.measureText(f.label).width - 8, 6);
      drawn.frames++;
    }
    for (const v of items.vectors || []) {
      if (!visible(v)) continue;
      const k = v.scaled ? (Number.isFinite(s.actionScale) ? s.actionScale : 0.05) : 1;
      const tip = [v.origin[0] + v.delta[0] * k, v.origin[1] + v.delta[1] * k, v.origin[2] + v.delta[2] * k];
      const a = toC(v.origin), b = toC(tip);
      if (!a || !b) continue;
      const col = colorOf(v), n = norm3(v.delta);
      arrow(a, b, col, lw + 1);
      label(v.scaled ? `${v.label} |a| = ${n.toFixed(2)}` : `${v.label} ${n.toFixed(3)} m`, { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 }, col, 8, 0);
      drawn.vectors++;
    }
    for (const p of items.points || []) {
      if (!visible(p)) continue;
      const c = toC(p.world);
      if (!c) continue;
      const col = colorOf(p);
      ring(c, col, Math.max(4, 2.2 * zoom), Math.max(1.5, lw));
      dot(c, col, Math.max(1, 0.6 * zoom));
      label(p.label, c, col, Math.max(6, 2.6 * zoom) + 2, 0);
      drawn.points++;
    }
    return drawn;
  }

  return { DEFAULT_CAMERA, cameraFromXyaxes, makeProjector, quatToMat, yawToMat, collectOverlayItems, defaultColor,
           flattenState, formatValue, resolveFieldObject, chipCompanions, formatChipValue, drawOverlay, STATE_KEYS };
});
