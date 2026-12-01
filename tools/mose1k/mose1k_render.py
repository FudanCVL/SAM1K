"""MOSE1K rendered scenes other than the interchange (Blender 4.2, Cycles), with an object-index pass for exact masks.

    blender -b -P tools/mose1k/mose1k_render.py -- --scene <warehouse|marbles|drones|fishpond> --out <dir> --seed 0 \
        [--frames 40] [--samples 32] [--gpu] [--only 0,39]

  warehouse  parcels on crossing conveyor belts at two levels; scanner tunnels and the upper belts hide them
  marbles    look-alike marbles roll down a pegged board (rigid-body physics) and pass under covers
  drones     a drone show at night above a lit city; formations morph and drones pass behind towers
  fishpond   schools of fish in a pond seen from above; lily pads and rocks hide them
  circuit    a figure-eight race circuit with a bridge, a tunnel and gantries
  karting    a winding kart track seen whole from above; karts never leave the frame

Every target object gets its own pass index. Writes <out>/rgb/%05d.png, <out>/idx/%05d.npy (uint16 object index) and
<out>/scene.json; tools/mose1k/mose1k_blender_post.py turns them into JPEGImages, Annotations and mose1k.json.
"""
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mose1k_blender_traffic import A, box, flat, plane, textured  # noqa: E402

O = os.path.join(A, "objaverse")


def args_():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--only", default="")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--dt", type=float, default=1.0)  # simulated time per frame; 0.5 doubles the frame rate
    ap.add_argument("--check", action="store_true")  # no rendering: count mesh interpenetrations on sampled frames
    ap.add_argument("--condition", default="")  # overcast, dusk, fog, indoor-dim, murky; empty / clear / native keep the scene look
    return ap.parse_args(sys.argv[sys.argv.index("--") + 1:])


def setup(a, hdri=None, strength=1.0, sky=None, exposure=0.0):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.samples = a.samples
    sc.cycles.use_denoising = True
    sc.cycles.device = "GPU" if a.gpu else "CPU"
    if a.gpu:
        pr = bpy.context.preferences.addons["cycles"].preferences
        pr.compute_device_type = "OPTIX"
        pr.get_devices()
        for d in pr.devices:
            d.use = d.type == "OPTIX"
    sc.render.resolution_x, sc.render.resolution_y = 1920, 1080
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.exposure = exposure
    w = bpy.data.worlds.new("w")
    sc.world = w
    w.use_nodes = True
    bg = w.node_tree.nodes["Background"]
    if hdri:
        env = w.node_tree.nodes.new("ShaderNodeTexEnvironment")
        env.image = bpy.data.images.load(hdri)
        w.node_tree.links.new(env.outputs[0], bg.inputs[0])
    else:
        bg.inputs[0].default_value = (*(sky or (.8, .8, .8)), 1)
    bg.inputs[1].default_value = strength
    return sc


def import_model(path):
    """Import a glb, join its meshes into one object at the origin, return it hidden (a prototype)."""
    before = set(bpy.data.objects)
    if path.endswith((".glb", ".gltf")):
        bpy.ops.import_scene.gltf(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    names = [o.name for o in new]
    meshes = [o for o in new if o.type == "MESH"]
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
    if len(meshes) > 1:
        bpy.ops.object.join()
    ob = bpy.context.view_layer.objects.active
    for nm in names:
        if nm in bpy.data.objects and nm != ob.name:
            bpy.data.objects.remove(bpy.data.objects[nm])
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    co = np.array([v.co[:] for v in ob.data.vertices])
    lo, hi = co.min(0), co.max(0)
    for v in ob.data.vertices:
        v.co = Vector(np.array(v.co[:]) - (lo + hi) / 2)
    ob.hide_render = ob.hide_viewport = True
    return ob, hi - lo


def separate(X, R, iters=6, scale=None, chunk=1024, lo=None, hi=None, project=None):
    """Push apart every pair closer than R_i + R_j (spheres; `scale` stretches axes first, e.g. to make a flat
    ellipsoid a sphere). Position-based projection, a few sweeps; returns the corrected copy. `lo` / `hi` bound the
    last coordinate inside every sweep, so the bound cannot undo the separation. Candidate pairs (closer than the
    contact distance plus a margin) are found once with a dense chunked pass; sweeps then touch only those pairs, and
    the list is rebuilt if a point moves farther than the margin. `project` (X -> X) enforces further constraints, e.g.
    obstacles, after every sweep, so all constraints hold together at convergence."""
    X = np.array(X, np.float64)
    R = np.asarray(R, np.float64)
    sc_ = np.ones(X.shape[1]) if scale is None else np.asarray(scale, np.float64)
    margin = .5 * float(R.max())

    def pairs(Y):
        I, J = [], []
        for c0 in range(0, len(Y), chunk):
            d = np.linalg.norm(Y[c0:c0 + chunk, None] - Y[None], axis=2)
            ii, jj = np.nonzero(d < R[c0:c0 + chunk, None] + R[None] + margin)
            ii = ii + c0
            keep = ii < jj
            I.append(ii[keep])
            J.append(jj[keep])
        return np.concatenate(I), np.concatenate(J)

    Y0 = X * sc_
    I, J = pairs(Y0)
    need = R[I] + R[J]
    for _ in range(iters):
        Y = X * sc_
        if np.abs(Y - Y0).max() > margin / 2:
            Y0 = Y
            I, J = pairs(Y0)
            need = R[I] + R[J]
        d = Y[I] - Y[J]
        r = np.linalg.norm(d, axis=1)
        ov = (r < need) & (r > 1e-9)
        if not ov.any():
            break
        push = ((need[ov] - r[ov]) / r[ov] * .5)[:, None] * d[ov] / sc_
        D = np.zeros_like(X)
        np.add.at(D, I[ov], push)
        np.add.at(D, J[ov], -push)
        X += D
        if lo is not None:
            X[:, -1] = np.clip(X[:, -1], lo, hi)
        if project is not None:
            X = project(X)
    return X


def instances(protos, which, prefix, scale=None):
    objs = []
    for i, p in enumerate(which):
        ob = bpy.data.objects.new(f"{prefix}{i:05d}", protos[p].data)
        bpy.context.collection.objects.link(ob)
        ob.pass_index = i + 1
        if scale is not None:
            ob.scale = (scale[i],) * 3
        objs.append(ob)
    return objs


def outputs(sc, out):
    bpy.context.view_layer.use_pass_object_index = True
    sc.use_nodes = True
    nt = sc.node_tree
    nt.nodes.clear()
    rl = nt.nodes.new("CompositorNodeRLayers")
    comp = nt.nodes.new("CompositorNodeComposite")
    nt.links.new(rl.outputs["Image"], comp.inputs[0])
    fo = nt.nodes.new("CompositorNodeOutputFile")  # exact integer object index (32-bit float EXR)
    fo.base_path = os.path.join(out, "idx")
    fo.format.file_format = "OPEN_EXR"
    fo.format.color_depth = "32"
    fo.format.color_mode = "RGB"
    fo.file_slots[0].path = "idx_"
    nt.links.new(rl.outputs["IndexOB"], fo.inputs[0])
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.compression = 15
    sc.render.use_persistent_data = True  # keep static geometry and BVH between frames
    os.makedirs(os.path.join(out, "idx"), exist_ok=True)


def read_index(exr, path):
    """Object index EXR written by the compositor -> uint16 [H, W] npy; the EXR is removed."""
    im = bpy.data.images.load(exr)
    w, h = im.size
    px = np.empty(w * h * im.channels, np.float32)
    im.pixels.foreach_get(px)
    np.save(path, np.rint(px.reshape(h, w, im.channels)[::-1, :, 0]).astype(np.uint16))
    bpy.data.images.remove(im)
    os.remove(exr)


def look(cam, pos, target, roll=0.0):
    cam.location = pos
    d = Vector(target) - Vector(pos)
    q = d.to_track_quat("-Z", "Y")
    cam.rotation_euler = (q @ Matrix.Rotation(roll, 4, "Z").to_quaternion()).to_euler()


SUPPORT = ("ground", "floor", "bed", "board", "track", "road", "belt", "kerb", "line", "skirt", "plane", "wall", "rail")


def check_loop(a, sc, objs, place):
    """Count interpenetrating pairs (target-target, target-obstacle) on every 10th frame, without rendering."""
    from mathutils.bvhtree import BVHTree
    dg = bpy.context.evaluated_depsgraph_get()
    statics = [o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render and not o.pass_index
               and not o.name.lower().startswith(SUPPORT)]
    def world_tree(o):
        me = o.evaluated_get(dg).to_mesh()
        tr = BVHTree.FromPolygons([tuple(o.matrix_world @ v.co) for v in me.vertices], [tuple(p.vertices) for p in me.polygons])
        o.evaluated_get(dg).to_mesh_clear()
        return tr
    st_trees = [(o, world_tree(o)) for o in statics]
    st_box = [np.array([o.matrix_world @ Vector(c) for c in o.bound_box]) for o in statics]
    st_box = [(b.min(0), b.max(0)) for b in st_box]
    tot_tt, tot_ts, frames = 0, 0, list(range(0, a.frames, 10))
    for t in frames:
        place(t)
        sc.frame_set(t + getattr(a, "frame_offset", 0))
        dg.update()
        bb = np.array([[ob.matrix_world @ Vector(c) for c in ob.bound_box] for ob in objs])
        lo, hi = bb.min(1), bb.max(1)
        trees = {}

        def tree(i):  # mesh shrunk by 10% about its bounding-box centre: touching does not count, clipping does
            if i not in trees:
                ob = objs[i]
                me = ob.evaluated_get(dg).to_mesh()
                V = np.array([ob.matrix_world @ v.co for v in me.vertices])
                c = (V.min(0) + V.max(0)) / 2
                V = c + (V - c) * .9
                trees[i] = BVHTree.FromPolygons([tuple(v) for v in V], [tuple(p.vertices) for p in me.polygons])
                ob.evaluated_get(dg).to_mesh_clear()
            return trees[i]
        cell = 4.0
        grid = {}
        for i in range(len(objs)):
            for gx in range(int(lo[i, 0] // cell), int(hi[i, 0] // cell) + 1):
                for gy in range(int(lo[i, 1] // cell), int(hi[i, 1] // cell) + 1):
                    grid.setdefault((gx, gy), []).append(i)
        cand = set()
        for ids in grid.values():
            for x in range(len(ids)):
                for y in range(x + 1, len(ids)):
                    i, j = ids[x], ids[y]
                    if (lo[i] <= hi[j]).all() and (lo[j] <= hi[i]).all():
                        cand.add((min(i, j), max(i, j)))
        hits = [(i, j) for i, j in cand if tree(i).overlap(tree(j))]
        n_tt = len(hits)
        for i, j in hits[:3]:  # a few examples: names, models and centre distance
            pi, pj = objs[i].matrix_world.translation, objs[j].matrix_world.translation
            print(f"  TT {objs[i].name}({objs[i].data.name}) {objs[j].name}({objs[j].data.name}) d={(pi - pj).length:.2f} "
                  f"at ({pi.x:.1f},{pi.y:.1f},{pi.z:.1f})", flush=True)
        n_ts = 0
        for i in range(len(objs)):
            for (o, tr), (l2, h2) in zip(st_trees, st_box):
                if (lo[i] <= h2).all() and (l2 <= hi[i]).all() and tree(i).overlap(tr):
                    n_ts += 1
                    if n_ts <= 3:
                        print(f"  TS {objs[i].name}({objs[i].data.name}) x {o.name}", flush=True)
        tot_tt += n_tt
        tot_ts += n_ts
        print(f"CHECK frame {t}: target-target {n_tt}, target-obstacle {n_ts}", flush=True)
    print(f"CHECK_DONE {meta_name(a)} frames {len(frames)} target-target {tot_tt} target-obstacle {tot_ts}")


def meta_name(a):
    return getattr(a, "scene", "interchange")


def render_loop(a, sc, objs, place, camera, meta):
    if a.check:
        return check_loop(a, sc, objs, place)
    outputs(sc, a.out)
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(meta, seed=a.seed, n_vehicles=len(objs), model=meta.get("model", ["obj"] * len(objs)),
                   road=meta.get("road", [0] * len(objs))), open(os.path.join(a.out, "scene.json"), "w"))
    only = [int(x) for x in a.only.split(",")] if a.only else range(a.frames)
    for t in only:
        rgb, idx = os.path.join(a.out, "rgb", f"{t:05d}.png"), os.path.join(a.out, "idx", f"{t:05d}.npy")
        if os.path.exists(rgb) and os.path.exists(idx):  # resume an interrupted job
            continue
        place(t)
        camera(t)
        sc.frame_set(t + getattr(a, "frame_offset", 0))
        sc.render.filepath = rgb
        bpy.ops.render.render(write_still=True)
        read_index(os.path.join(a.out, "idx", f"idx_{t + getattr(a, 'frame_offset', 0):04d}.exr"), idx)
    print("MOSE1K_DONE", len(objs), meta.get("weather"))


# ------------------------------------------------------------------------------------------------ warehouse
def warehouse(a, rng):
    sc = setup(a, sky=(.9, .9, .88), strength=.35, exposure=float(rng.uniform(-.3, .3)))
    floor = textured("floor", f"{A}/polyhaven/concrete_floor_02_diff_2k.jpg", .05, .6)
    plane("floor", -200, 200, -200, 200, 0, floor)
    belt_m = textured("belt", f"{A}/polyhaven/rubber_tiles_diff_2k.jpg", .8, .7)
    metal = textured("metal", f"{A}/polyhaven/metal_plate_diff_2k.jpg", .3, .35)
    yellow = flat("rail", (.85, .62, .05), .4)
    # light: rows of ceiling panels
    for x in np.arange(-60, 61, 20):
        for y in np.arange(-40, 41, 20):
            L = bpy.data.objects.new("lamp", bpy.data.lights.new("lamp", "AREA"))
            L.data.size, L.data.energy = 6, float(rng.uniform(5000, 8000))
            L.location = (x, y, 30)
            bpy.context.collection.objects.link(L)
    # belts: lower level along X, upper level crossing at an angle; each belt 1.2 m wide
    belts = []
    for k in range(int(rng.integers(20, 25))):
        belts.append(dict(c=np.array([0, -36 + k * 3.3 + rng.uniform(-.2, .2)]), th=0.0, z=.9, w=1.3, v=float(rng.uniform(.12, .35)) * rng.choice([-1, 1])))
    th = math.pi / 2 + float(rng.uniform(-.5, .5))
    for k in range(int(rng.integers(3, 6))):
        belts.append(dict(c=np.array([-30 + k * 15 + rng.uniform(-3, 3), 0]), th=th, z=3.6, w=1.3, v=float(rng.uniform(.12, .35)) * rng.choice([-1, 1])))
    for b in belts:
        b["e"] = np.array([math.cos(b["th"]), math.sin(b["th"])])
    for b in belts:
        e = b["e"]
        box("belt", b["c"][0], b["c"][1], 160, b["w"], b["z"] - .25, b["z"], belt_m, b["th"])
        for s in (-1, 1):
            q = np.array([-e[1], e[0]]) * s * (b["w"] / 2 + .06)
            box("rail", b["c"][0] + q[0], b["c"][1] + q[1], 160, .1, b["z"] - .3, b["z"] + .12, yellow, b["th"])
        if b["z"] > 2:  # legs of the upper belts
            for u in np.arange(-70, 71, 9):
                c = b["c"] + e * u
                if any(abs((c - b2["c"]) @ np.array([-b2["e"][1], b2["e"][0]])) < b2["w"] / 2 + .5 for b2 in belts if b2["z"] < 2):
                    continue  # it would stand on a lower belt
                box("leg", c[0], c[1], .15, .15, 0, b["z"] - .25, metal)
        for u in rng.uniform(-60, 60, int(rng.integers(1, 3))):  # scanner tunnels
            c = b["c"] + e * u
            ln = float(rng.uniform(3, 6))
            box("tunnel", c[0], c[1], ln, b["w"] + .8, b["z"] + 1.15, b["z"] + 1.3, metal, b["th"])  # roof over the belt
            for sgn in (-1, 1):  # side walls stand beside the belt, not on it
                q = np.array([-e[1], e[0]]) * sgn * (b["w"] / 2 + .3)
                box("tunnel", c[0] + q[0], c[1] + q[1], ln, .1, b["z"] - .3, b["z"] + 1.15, metal, b["th"])
    # parcels: cardboard boxes with random sizes and tape, plus totes
    proto, ext = import_model(f"{A}/polyhaven/cardboard_box_01/cardboard_box_01_1k.gltf")
    totes = [flat(f"tote{i}", c, .5) for i, c in enumerate([(.1, .3, .7), (.75, .15, .1), (.2, .55, .25), (.85, .7, .1)])]
    tote_me = bpy.data.meshes.new("tote")
    bpy.ops.mesh.primitive_cube_add(size=1)
    tote = bpy.context.active_object
    tote.hide_render = tote.hide_viewport = True
    P, objs, which = [], [], []
    for bi, b in enumerate(belts):
        u0 = -75.0 + rng.uniform(0, 1)
        u = u0
        first = len(P)
        while u < 75:
            size = rng.uniform(.35, .8, 3) * [1, .9, .7]
            rot = float(np.clip(rng.normal(0, .08), -.2, .2))
            P.append((bi, u, float(rng.uniform(-.25, .25) * b["w"] / 2), size, rot))
            u += max(size[0], size[1]) + .25 * min(size[0], size[1]) + rng.uniform(.1, .4)
        while len(P) > first + 1:  # the belt is a 150 m loop: the last parcel must clear the first one across the seam
            bi_, ul, _, sz, _ = P[-1]
            need = (max(sz[:2]) + .25 * min(sz[:2]) + max(P[first][3][:2])) / 2 + .1
            if ul + need <= u0 + 150:
                break
            P.pop()
    kinds = []
    for i, (bi, u, off, size, rot) in enumerate(P):
        kinds.append("parcel" if rng.uniform() < .8 else "tote")
        if kinds[-1] == "parcel":
            ob = bpy.data.objects.new(f"parcel{i:05d}", proto.data)
            ob.scale = tuple(size / ext)
        else:
            ob = bpy.data.objects.new(f"parcel{i:05d}", tote.data)
            ob.scale = tuple(size)
            ob.data.materials.clear() if False else None
            ob.material_slots and None
            ob.active_material = totes[rng.integers(len(totes))]
            ob.material_slots[0].link = "OBJECT"
            ob.material_slots[0].material = totes[rng.integers(len(totes))]
        bpy.context.collection.objects.link(ob)
        ob.pass_index = i + 1
        objs.append(ob)
    U = np.array([p[1] for p in P])
    V = np.array([belts[p[0]]["v"] for p in P])

    def place(t):
        for i, (bi, u, off, size, rot) in enumerate(P):
            b = belts[bi]
            uu = (U[i] + V[i] * t * a.dt * .12 + 75) % 150 - 75
            q = np.array([-b["e"][1], b["e"][0]])
            c = b["c"] + b["e"] * uu + q * off
            sz = objs[i].dimensions
            objs[i].location = (c[0], c[1], b["z"] + sz[2] / 2)
            objs[i].rotation_euler = (0, 0, b["th"] + rot)

    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    bpy.context.collection.objects.link(cam)
    sc.camera = cam
    cam.data.lens = float(rng.uniform(22, 26))
    h, tilt, az = float(rng.uniform(54, 60)), float(rng.uniform(0, .3)), float(rng.uniform(0, 2 * math.pi))
    tg0, dr = rng.uniform(-4, 4, 2), rng.uniform(-.15, .15, 2)
    roll = float(rng.uniform(-.01, .01))  # drawn once: a per-frame draw shakes the image

    def camera(t):
        tg = tg0 + dr * t * a.dt
        off = h * math.tan(tilt)
        look(cam, (tg[0] + off * math.cos(az), tg[1] + off * math.sin(az), h), (tg[0], tg[1], 0), roll)

    return sc, objs, place, camera, dict(scene="warehouse", weather="indoor", roads=[], model=kinds)


# ------------------------------------------------------------------------------------------------ marbles
def marbles(a, rng):
    sc = setup(a, hdri=f"{A}/polyhaven/kloofendal_48d_partly_cloudy_puresky_2k.hdr", strength=.8)
    wood = textured("board", f"{A}/polyhaven/brick_wall_02_diff_2k.jpg", .15, .5) if rng.uniform() < .3 else \
        textured("board", f"{A}/polyhaven/concrete_floor_02_diff_2k.jpg", .2, .4)
    slope = math.radians(float(rng.uniform(4, 7)))
    Wb, Lb = 34.0, 60.0
    board = box("board", 0, 0, Wb, Lb, -.5, 0, wood)
    for s in (-1, 1):
        box("wall", s * Wb / 2, 0, .4, Lb, 0, 1.2, wood)
    box("wall", 0, -Lb / 2, Wb, .4, 0, 1.2, wood)
    pegm = flat("peg", (.75, .75, .78), .2)
    pegs = []
    for r, y in enumerate(np.arange(-20, 24, 3.2)):
        for x in np.arange(-Wb / 2 + 1.5 + (r % 2) * 1.6, Wb / 2 - 1, 3.2):
            if rng.uniform() < .55:
                bpy.ops.mesh.primitive_cylinder_add(radius=.22, depth=1.2, location=(x, y, .6))
                pg = bpy.context.active_object
                pg.data.materials.append(pegm)
                pegs.append(pg)
    covers = []
    cov_m = textured("cover", f"{A}/polyhaven/metal_plate_diff_2k.jpg", .3, .3)
    for _ in range(int(rng.integers(3, 6))):
        x, y = rng.uniform(-12, 12), rng.uniform(-18, 18)
        covers.append(box("cover", x, y, float(rng.uniform(4, 9)), float(rng.uniform(2.5, 5)), 1.3, 1.5, cov_m))
    # marbles: a few glass and painted looks; radius 0.3-0.4
    looks = []
    for i in range(int(rng.integers(3, 7))):
        m = bpy.data.materials.new(f"marble{i}")
        m.use_nodes = True
        b = m.node_tree.nodes["Principled BSDF"]
        col = rng.uniform(.05, .95, 3)
        b.inputs["Base Color"].default_value = (*col, 1)
        b.inputs["Roughness"].default_value = float(rng.uniform(.02, .3))
        if rng.uniform() < .5:
            b.inputs["Transmission Weight"].default_value = .9
        looks.append(m)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=1, segments=24, ring_count=12)
    sph = bpy.context.active_object
    sph.hide_render = sph.hide_viewport = True
    N = int(rng.integers(1300, 1600))
    objs = []
    for i in range(N):
        ob = bpy.data.objects.new(f"marble{i:05d}", sph.data.copy() if i < len(looks) else objs[i % len(looks)].data)
        if i < len(looks):
            ob.data.materials.append(looks[i])
        r = float(rng.uniform(.3, .4))
        ob.scale = (r, r, r)
        ob.location = (rng.uniform(-Wb / 2 + 1, Wb / 2 - 1), rng.uniform(-28, 29), .4 + (i % 6) * .9)
        bpy.context.collection.objects.link(ob)
        ob.pass_index = i + 1
        objs.append(ob)
    # rigid bodies, board tilted so marbles roll towards -Y
    bpy.ops.rigidbody.world_add()
    rw = sc.rigidbody_world
    rw.substeps_per_frame, rw.solver_iterations = 10, 10
    rw.time_scale = a.dt
    warm = int(round(40 / a.dt))
    rw.point_cache.frame_start, rw.point_cache.frame_end = 1, warm + a.frames
    for ob in [board] + [o for o in bpy.data.objects if o.name.startswith("wall")] + pegs:
        bpy.context.view_layer.objects.active = ob
        bpy.ops.rigidbody.object_add(type="PASSIVE")
        ob.rigid_body.friction, ob.rigid_body.restitution = .3, .4
        if ob.name.startswith("peg"):
            ob.rigid_body.collision_shape = "CYLINDER"
    for ob in objs:
        bpy.context.view_layer.objects.active = ob
        bpy.ops.rigidbody.object_add(type="ACTIVE")
        ob.rigid_body.collision_shape = "SPHERE"
        ob.rigid_body.mass, ob.rigid_body.friction, ob.rigid_body.restitution = .05, .2, .5
    sc.gravity = (0, -9.81 * math.sin(slope), -9.81 * math.cos(slope))  # tilt by rotating gravity
    sc.frame_start, sc.frame_end = 1, warm + a.frames
    bpy.ops.ptcache.bake_all(bake=True)
    a.frame_offset = warm

    def place(t):
        pass

    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    bpy.context.collection.objects.link(cam)
    sc.camera = cam
    cam.data.lens = float(rng.uniform(24, 28))
    h, tilt = float(rng.uniform(38, 44)), float(rng.uniform(0, .25))

    def camera(t):
        look(cam, (0, -h * math.tan(tilt) - 4, h), (0, -4, 0), math.pi / 2)

    return sc, objs, place, camera, dict(scene="marbles", weather="studio", roads=[], model=["marble"] * len(objs))


# ------------------------------------------------------------------------------------------------ drones
def drones(a, rng):
    sc = setup(a, hdri=f"{A}/polyhaven/satara_night_2k.hdr", strength=.04, exposure=float(rng.uniform(-.2, .2)))
    ground = textured("ground", f"{A}/polyhaven/asphalt_02_diff_2k.jpg", .05, .7)
    plane("ground", -600, 600, -600, 600, 0, ground)
    facade = bpy.data.materials.new("facade")  # dark facades with lit windows (brick texture as window grid)
    facade.use_nodes = True
    nt = facade.node_tree
    br = nt.nodes.new("ShaderNodeTexBrick")
    br.inputs["Scale"].default_value = .12
    br.inputs["Mortar Size"].default_value = .05
    br.inputs["Bias"].default_value = -.6
    br.inputs["Color1"].default_value = (0, 0, 0, 1)
    br.inputs["Color2"].default_value = (1, .75, .45, 1)
    br.inputs["Mortar"].default_value = (0, 0, 0, 1)
    gc = nt.nodes.new("ShaderNodeNewGeometry")
    sx = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(gc.outputs["Position"], sx.inputs[0])
    ad = nt.nodes.new("ShaderNodeMath")
    nt.links.new(sx.outputs[0], ad.inputs[0])
    nt.links.new(sx.outputs[1], ad.inputs[1])
    cx = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(ad.outputs[0], cx.inputs[0])
    nt.links.new(sx.outputs[2], cx.inputs[1])
    nt.links.new(cx.outputs[0], br.inputs["Vector"])
    sn = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(gc.outputs["Normal"], sn.inputs[0])
    wall = nt.nodes.new("ShaderNodeMath")
    wall.operation = "ABSOLUTE"
    nt.links.new(sn.outputs[2], wall.inputs[0])
    inv = nt.nodes.new("ShaderNodeMath")
    inv.operation = "SUBTRACT"
    inv.inputs[0].default_value = 1.0
    nt.links.new(wall.outputs[0], inv.inputs[1])
    mul = nt.nodes.new("ShaderNodeMixRGB")
    mul.blend_type = "MULTIPLY"
    mul.inputs[0].default_value = 1.0
    nt.links.new(br.outputs["Color"], mul.inputs[1])
    nt.links.new(inv.outputs[0], mul.inputs[2])
    bs = nt.nodes["Principled BSDF"]
    bs.inputs["Base Color"].default_value = (.02, .02, .025, 1)
    nt.links.new(mul.outputs[0], bs.inputs["Emission Color"])
    bs.inputs["Emission Strength"].default_value = .8
    bs.inputs["Roughness"].default_value = .3
    for _ in range(90):
        c = rng.uniform(-260, 260, 2)
        rc = np.linalg.norm(c)
        if rc < 40:
            continue
        top = float(rng.uniform(6, 15)) if rc < 160 else float(rng.uniform(20, 110))  # nothing under the show reaches the drones
        box("tower", c[0], c[1], float(rng.uniform(15, 35)), float(rng.uniform(15, 35)), 0, top, facade)
    # drones: small body with a coloured LED
    bpy.ops.mesh.primitive_cube_add(size=1)
    body = bpy.context.active_object
    body.scale = (2.0, 2.0, .5)
    bpy.ops.object.transform_apply(scale=True)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=.9, location=(0, 0, .35))
    led = bpy.context.active_object
    led.select_set(True)
    body.select_set(True)
    bpy.context.view_layer.objects.active = body
    bpy.ops.object.join()
    body.hide_render = body.hide_viewport = True
    dark = flat("drone", (.08, .08, .09), .4)
    leds = []
    for i, col in enumerate([(1, .2, .2), (.2, .5, 1), (1, 1, 1), (.3, 1, .4), (1, .7, .1)]):
        m = bpy.data.materials.new(f"led{i}")
        m.use_nodes = True
        b = m.node_tree.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = (*col, 1)
        b.inputs["Emission Color"].default_value = (*col, 1)
        b.inputs["Emission Strength"].default_value = 12
        leds.append(m)
    N = int(rng.integers(1800, 2000))
    # formations: grid, ring, sphere shell, wave; morph from one to the next over the clip
    k = np.arange(N)

    def grid():
        s = int(math.ceil(math.sqrt(N)))
        return np.stack([(k % s - s / 2) * 5.0, (k // s - s / 2) * 5.0, np.full(N, 80.0)], 1)

    def ring():
        rad = np.repeat(30 + np.arange(6) * 17.0, 3)
        lev = np.tile(np.arange(3), 6)
        cnt = np.floor(rad / rad.sum() * N).astype(int)
        cnt[: N - cnt.sum()] += 1
        out = []
        for r, z, c in zip(rad, lev, cnt):
            th = np.arange(c) / c * 2 * math.pi + z * .4
            out.append(np.stack([r * np.cos(th), r * np.sin(th), 70 + 10 * z + 4 * np.sin(3 * th)], 1))
        return np.concatenate(out)

    def shell():
        ph = np.arccos(1 - 2 * (k + .5) / N)
        th = math.pi * (1 + 5 ** .5) * k
        return np.stack([95 * np.cos(th) * np.sin(ph), 95 * np.sin(th) * np.sin(ph), 85 + 55 * np.cos(ph)], 1)

    def wave():
        s = int(math.ceil(math.sqrt(N)))
        x, y = (k % s - s / 2) * 5.2, (k // s - s / 2) * 5.2
        return np.stack([x, y, 80 + 12 * np.sin(x / 15) * np.cos(y / 15)], 1)

    forms = [grid, ring, shell, wave]
    rng.shuffle(forms)
    # each drone flies to a nearby slot: match consecutive formations by rank of polar angle within radius bands
    def order(f):
        r = np.linalg.norm(f[:, :2], axis=1)
        band = np.minimum((r / (r.max() + 1e-6) * 6).astype(int), 5)
        return np.lexsort((np.arctan2(f[:, 1], f[:, 0]), band))
    hold, morph = 25.0, 160.0  # simulated time per formation: hold it, then morph into the next one
    K = int(math.ceil((a.frames - 1) * a.dt / (hold + morph))) + 1
    F = [forms[0]()]
    for j in range(1, K):
        f = forms[j % len(forms)]()
        fn = np.empty_like(f)
        fn[order(F[-1])] = f[order(f)]
        F.append(fn)
    jitter = rng.normal(0, .6, (N, 3))
    objs = []
    for i in range(N):
        ob = bpy.data.objects.new(f"drone{i:05d}", body.data.copy() if i < 5 else objs[i % 5].data)
        if i < 5:
            ob.data.materials.append(dark)
            ob.data.materials.append(leds[i])
            for p in ob.data.polygons:
                p.material_index = 1 if p.center.z > .3 else 0
        bpy.context.collection.objects.link(ob)
        ob.pass_index = i + 1
        objs.append(ob)

    def place(t):
        tau = t * a.dt
        k = min(int(tau // (hold + morph)), K - 2)
        s = min(max((tau - k * (hold + morph) - hold) / morph, 0), 1)
        s = s * s * (3 - 2 * s)
        P = F[k] * (1 - s) + F[k + 1] * s + jitter + np.stack([np.zeros(N), np.zeros(N), 8 * np.sin(math.pi * s) * np.ones(N)], 1)
        P = separate(P, np.full(N, 1.75), iters=40)
        for i, ob in enumerate(objs):
            ob.location = P[i]
            ob.rotation_euler = (0, 0, .3 * i)

    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    bpy.context.collection.objects.link(cam)
    sc.camera = cam
    cam.data.lens = float(rng.uniform(26, 30))
    az0, el = float(rng.uniform(0, 2 * math.pi)), float(rng.uniform(.6, .9))
    R = float(rng.uniform(190, 210))

    def camera(t):
        az = az0 + .004 * t * a.dt
        look(cam, (R * math.cos(el) * math.cos(az), R * math.cos(el) * math.sin(az), 85 + R * math.sin(el)), (0, 0, 75))

    return sc, objs, place, camera, dict(scene="drones", weather="night", roads=[], model=["drone"] * len(objs))


# ------------------------------------------------------------------------------------------------ fishpond
def fishpond(a, rng, uids, names):
    sc = setup(a, hdri=f"{A}/polyhaven/kloofendal_48d_partly_cloudy_puresky_2k.hdr", strength=.9)
    bed = textured("bed", f"{A}/polyhaven/{rng.choice(['coast_sand_rocks_02', 'aerial_rocks_02', 'forest_ground_04'])}_diff_2k.jpg", .06, .9)
    BED = -4.5  # pond floor; fish swim in several layers above it
    plane("bed", -150, 150, -150, 150, BED, bed)
    # water: a thin absorbing volume tints and dims the bed with depth
    tint = bed.node_tree.nodes.new("ShaderNodeMixRGB")  # murky water: tint and darken the bed
    tint.blend_type = "MULTIPLY"
    tint.inputs[0].default_value = 1.0
    tint.inputs[2].default_value = (*rng.uniform([.25, .45, .35], [.4, .6, .5]), 1)
    bb = bed.node_tree.nodes["Principled BSDF"]
    src = bb.inputs["Base Color"].links[0].from_socket
    bed.node_tree.links.new(src, tint.inputs[1])
    bed.node_tree.links.new(tint.outputs[0], bb.inputs["Base Color"])
    # lily pads (floating, hide fish below) and rocks
    pad = flat("pad", (.04, .14, .03), .45)
    for _ in range(int(rng.integers(20, 40))):
        r = float(rng.uniform(.9, 2.2))
        bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=.05, location=(*rng.uniform(-30, 30, 2), .02))
        bpy.context.active_object.data.materials.append(pad)
    rock = textured("rock", f"{A}/polyhaven/aerial_rocks_02_diff_2k.jpg", .3, .9)
    rocks = []  # (x, y, plan radius, top height)
    for _ in range(int(rng.integers(6, 12))):
        rad, c = float(rng.uniform(1.5, 3.5)), rng.uniform(-30, 30, 2)
        bpy.ops.mesh.primitive_ico_sphere_add(radius=rad, subdivisions=3, location=(c[0], c[1], BED + .5))
        r = bpy.context.active_object
        r.scale = (1, float(rng.uniform(.6, 1.4)), float(rng.uniform(.4, .8)))
        r.data.materials.append(rock)
        rocks.append((c[0], c[1], rad * max(1, r.scale[1]), BED + .5 + rad * r.scale[2]))

    def off_rocks(pos, depth):  # fish above a rock's top pass over it; others are pushed out of its plan circle
        pos = pos.copy()
        for x, y, rad, top in rocks:
            d = pos - [x, y]
            r = np.linalg.norm(d, axis=1) + 1e-6
            hit = (r < rad + size * .6) & (depth < top + .6)
            pos[hit] = np.array([x, y]) + d[hit] / r[hit, None] * (rad + size[hit, None] * .6)
        return pos
    protos = []
    pnames = []
    for u, nm in zip(uids, names):
        try:
            ob, ext = import_model(f"{O}/glb/{u}.glb")
        except Exception:  # noqa: BLE001
            continue
        pnames.append(nm)
        L = max(ext[:2]) if max(ext[:2]) > 0 else 1
        long_axis = int(np.argmax(ext[:2]))
        protos.append((ob, 1.0 / L, long_axis, float(ext[2]) / L))  # last: height / length
    N = int(rng.integers(1900, 2100))
    G = int(rng.integers(5, 10))
    g = rng.integers(0, G, N)
    sp = rng.integers(0, len(protos), G)  # one species per school
    size = rng.uniform(1.5, 2.2, G)[g] * rng.uniform(.85, 1.15, N)
    c = rng.uniform(-16, 16, (G, 2))
    pos = c[g] + rng.normal(0, 1, (N, 2)) * rng.uniform(4, 8, G)[g][:, None]
    head = rng.uniform(0, 2 * math.pi, G)
    vel = np.stack([np.cos(head[g]), np.sin(head[g])], 1) * rng.uniform(.2, .45, G)[g][:, None]
    hh = np.array([protos[sp[g[i]] % len(protos)][3] for i in range(N)]) * size / 2  # half-height of each fish
    zr = float((size * .6).max() / (1.5 * hh.max())) if hh.max() > 0 else 1.0  # vertical stretch; 1.5: fins, off-centre meshes
    lo_z, hi_z = BED + .2 + hh, -.15 - hh  # stay off the floor and under the lily pads (surface at 0)
    depth = rng.uniform(lo_z, hi_z)
    T = int(math.ceil((a.frames - 1) * a.dt)) + 2  # simulation steps; frames sample them every a.dt steps
    def rocks_out(X):  # obstacle constraint inside the separation sweeps
        X = X.copy()
        X[:, :2] = off_rocks(X[:, :2], X[:, 2])
        return X
    X = separate(np.c_[off_rocks(pos, depth), depth], size * .6, iters=3000, scale=(1, 1, zr), lo=lo_z, hi=hi_z, project=rocks_out)
    pos, depth = X[:, :2].copy(), X[:, 2].copy()
    Ps, Vs, Ds = [pos.copy()], [vel.copy()], [depth.copy()]
    same = g[:, None] == g[None]
    for t in range(1, T):
        d = pos[None] - pos[:, None]
        r = np.linalg.norm(d, axis=2) + 1e-6
        near = (r < 5) & same
        np.fill_diagonal(near, False)
        n = near.sum(1, keepdims=True) + 1e-6
        coh = (near[:, :, None] * d).sum(1) / n * .02
        ali = ((near[:, :, None] * vel[None]).sum(1) / n - vel) * .3 * (n > 1e-3)
        close = r < size[:, None] * .9
        np.fill_diagonal(close, False)
        sep = -(close[:, :, None] * d / r[:, :, None]).sum(1) * .4
        wall = -pos * np.clip(np.abs(pos) - 23, 0, None) / 23 * .1
        vel = vel + coh + ali + sep + wall + rng.normal(0, .025, vel.shape)
        s_ = np.linalg.norm(vel, axis=1, keepdims=True)
        vel = vel / s_ * np.clip(s_, .12, .5)
        pos = pos + vel * .5
        X = separate(np.c_[off_rocks(pos, depth), depth], size * .6, iters=600, scale=(1, 1, zr), lo=lo_z, hi=hi_z,
                     project=rocks_out)
        pos, depth = X[:, :2].copy(), X[:, 2].copy()
        Ps.append(pos.copy())
        Ds.append(depth.copy())
        Vs.append(vel.copy())
    Ps, Vs = np.stack(Ps), np.stack(Vs)
    ts = np.arange(a.frames) * a.dt
    i0 = np.floor(ts).astype(int)
    w = (ts - i0)[:, None, None]
    Ds = np.stack(Ds)
    Ps, Vs = Ps[i0] * (1 - w) + Ps[i0 + 1] * w, Vs[i0] * (1 - w) + Vs[i0 + 1] * w
    Ds = Ds[i0] * (1 - w[..., 0]) + Ds[i0 + 1] * w[..., 0]
    objs = []
    for i in range(N):
        ob, k, ax, _ = protos[sp[g[i]] % len(protos)]
        o = bpy.data.objects.new(f"fish{i:05d}", ob.data)
        o.scale = (size[i] * k,) * 3
        o["ax"] = ax
        bpy.context.collection.objects.link(o)
        o.pass_index = i + 1
        objs.append(o)
    phase = rng.uniform(0, 2 * math.pi, N)

    def place(t):
        for i, o in enumerate(objs):
            yaw = math.atan2(Vs[t, i, 1], Vs[t, i, 0]) - (math.pi / 2 if o["ax"] == 1 else 0) + .12 * math.sin(phase[i] + .8 * t * a.dt)
            o.location = (Ps[t, i, 0], Ps[t, i, 1], Ds[t, i])
            o.rotation_euler = (0, 0, yaw)

    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    bpy.context.collection.objects.link(cam)
    sc.camera = cam
    cam.data.lens = float(rng.uniform(22, 26))
    h, roll = float(rng.uniform(33, 35)), float(rng.uniform(-.01, .01))

    def camera(t):
        look(cam, (.03 * t * a.dt, .02 * t * a.dt, h), (.03 * t * a.dt, .02 * t * a.dt, 0), roll)

    return sc, objs, place, camera, dict(scene="fishpond", weather="clear", roads=[], model=[pnames[sp[g[i]] % len(protos)] for i in range(N)])


# ------------------------------------------------------------------------------------------------ birds
def birds(a, rng, uids, names):
    """Pigeons on a town square seen whole from above. Flocks walk between spots where food lands, crowd there and
    move on; low walls keep them on the square, so no bird leaves the frame. Market umbrellas, tree canopies and
    benches hide them for a while."""
    sc = setup(a, hdri=f"{A}/polyhaven/kloofendal_48d_partly_cloudy_puresky_2k.hdr", strength=float(rng.uniform(.9, 1.2)),
               exposure=float(rng.uniform(-.3, .2)))
    W = float(rng.uniform(38, 42))
    H = W * 9 / 16  # the square fills the 16:9 frame
    pave = textured("pave", f"{A}/polyhaven/{rng.choice(['brick_wall_02', 'concrete_floor_02'])}_diff_2k.jpg", .25, .8)
    plane("ground", -W, W, -W, W, 0, pave)
    stone = flat("stone", (.55, .53, .5))
    for sx, sy, lx, ly in ((0, -1, W + 2, 1), (0, 1, W + 2, 1), (-1, 0, 1, H + 2), (1, 0, 1, H + 2)):  # low walls
        box("wall", sx * (W / 2 + .5), sy * (H / 2 + .5), lx, ly, 0, .6, stone)
    obst = []  # (x, y, radius): birds are pushed out of these plan circles
    # fountain in the middle part, benches, lamp posts
    fc = rng.uniform([-W / 6, -H / 6], [W / 6, H / 6])
    fr = float(rng.uniform(2.5, 3.5))
    bpy.ops.mesh.primitive_cylinder_add(radius=fr, depth=.7, location=(fc[0], fc[1], .35))
    bpy.context.active_object.data.materials.append(stone)
    water = flat("water", (.12, .25, .3), .05)
    bpy.ops.mesh.primitive_cylinder_add(radius=fr - .3, depth=.05, location=(fc[0], fc[1], .7))
    bpy.context.active_object.data.materials.append(water)
    obst.append((fc[0], fc[1], fr + .3))
    wood = flat("wood", (.35, .22, .12), .7)
    for _ in range(int(rng.integers(6, 11))):
        c, th = rng.uniform([-W / 2 + 3, -H / 2 + 3], [W / 2 - 3, H / 2 - 3]), float(rng.uniform(0, math.pi))
        if np.linalg.norm(c - fc) < fr + 3:
            continue
        box("bench", c[0], c[1], 2.0, .6, .45, .55, wood, th)  # birds walk around benches (taller birds would clip the seat)
        for e in (-.85, .85):
            box("bench_leg", c[0] + e * math.cos(th), c[1] + e * math.sin(th), .1, .55, 0, .45, stone, th)
        for e in (-.7, 0, .7):
            obst.append((c[0] + e * math.cos(th), c[1] + e * math.sin(th), .45))
    canvas = [flat(f"canvas{i}", c_, .7) for i, c_ in enumerate([(.75, .1, .1), (.95, .95, .9), (.1, .35, .6), (.9, .65, .1)])]
    for _ in range(int(rng.integers(5, 9))):  # market umbrellas: a thin canopy 2.4 m up on a pole
        c = rng.uniform([-W / 2 + 4, -H / 2 + 4], [W / 2 - 4, H / 2 - 4])
        if np.linalg.norm(c - fc) < fr + 4:
            continue
        r = float(rng.uniform(1.6, 2.4))
        bpy.ops.mesh.primitive_cone_add(radius1=r, depth=.5, location=(c[0], c[1], 2.6))
        bpy.context.active_object.data.materials.append(canvas[rng.integers(len(canvas))])
        bpy.ops.mesh.primitive_cylinder_add(radius=.05, depth=2.4, location=(c[0], c[1], 1.2))
        bpy.context.active_object.data.materials.append(stone)
        obst.append((c[0], c[1], .25))
    leaf = [flat(f"leaf{i}", c_, .9) for i, c_ in enumerate([(.08, .25, .06), (.15, .3, .07), (.1, .2, .05)])]
    bark = flat("bark", (.25, .17, .1))
    for _ in range(int(rng.integers(4, 8))):  # trees: the canopy hides the birds under it
        c = rng.uniform([-W / 2 + 3, -H / 2 + 3], [W / 2 - 3, H / 2 - 3])
        if np.linalg.norm(c - fc) < fr + 4:
            continue
        r = float(rng.uniform(2, 3.2))
        bpy.ops.mesh.primitive_cylinder_add(radius=.25, depth=4, location=(c[0], c[1], 2))
        bpy.context.active_object.data.materials.append(bark)
        bpy.ops.mesh.primitive_ico_sphere_add(radius=r, subdivisions=2, location=(c[0], c[1], 4 + r * .5))
        bpy.context.active_object.scale = (1, 1, .7)
        bpy.context.active_object.data.materials.append(leaf[rng.integers(len(leaf))])
        obst.append((c[0], c[1], .45))
    ob_ = np.array(obst)

    def off_obst(pos, size):
        pos = pos.copy()
        for x, y, rad in ob_:
            d = pos - [x, y]
            r = np.linalg.norm(d, axis=1) + 1e-6
            hit = r < rad + size * .5
            pos[hit] = np.array([x, y]) + d[hit] / r[hit, None] * (rad + size[hit, None] * .5)
        lim = np.array([W / 2 - .3, H / 2 - .3])[None] - size[:, None] * .5
        return np.clip(pos, -lim, lim)
    protos, pnames = [], []
    for u, nm in zip(uids, names):
        try:
            ob, ext = import_model(f"{O}/glb/{u}.glb")
        except Exception:  # noqa: BLE001
            continue
        L = max(ext[:2]) if max(ext[:2]) > 0 else 1
        protos.append((ob, 1.0 / L, int(np.argmax(ext[:2])), float(ext[2]) / L))
        pnames.append(nm)
    N = int(rng.integers(1400, 1550))
    G = int(rng.integers(6, 11))
    g = rng.integers(0, G, N)
    sp = rng.integers(0, len(protos), N)
    size = rng.uniform(.48, .56, G)[g] * rng.uniform(.9, 1.1, N)  # body length in m
    c = rng.uniform([-W / 2 + 5, -H / 2 + 4], [W / 2 - 5, H / 2 - 4], (G, 2))
    pos = c[g] + rng.normal(0, 1, (N, 2)) * rng.uniform(2.5, 4, G)[g][:, None]
    goal = c.copy()
    vel = rng.normal(0, .02, (N, 2))
    T = int(math.ceil((a.frames - 1) * a.dt)) + 2

    def sep(P_):
        return separate(off_obst(P_, size), size * .5, iters=400, project=lambda X: off_obst(X, size))
    pos = separate(off_obst(pos, size), size * .5, iters=3000, project=lambda X: off_obst(X, size))
    Ps, Vs = [pos.copy()], [vel.copy()]
    for t in range(1, T):
        move = rng.random(G) < .004  # food lands elsewhere: the flock walks there
        goal[move] = rng.uniform([-W / 2 + 5, -H / 2 + 4], [W / 2 - 5, H / 2 - 4], (int(move.sum()), 2))
        to = goal[g] - pos
        dist = np.linalg.norm(to, axis=1, keepdims=True) + 1e-6
        want = to / dist * np.clip(dist / 6, 0, 1) * .06  # walking pace, slower close to the food
        vel = .85 * vel + .15 * want + rng.normal(0, .012, vel.shape)
        s_ = np.linalg.norm(vel, axis=1, keepdims=True)
        vel = vel / (s_ + 1e-9) * np.clip(s_, 0, .08)
        pos = sep(pos + vel)
        Ps.append(pos.copy())
        Vs.append(vel.copy())
    Ps, Vs = np.stack(Ps), np.stack(Vs)
    ts = np.arange(a.frames) * a.dt
    i0 = np.floor(ts).astype(int)
    w = (ts - i0)[:, None, None]
    Ps = Ps[i0] * (1 - w) + Ps[i0 + 1] * w
    Vs = Vs[i0] * (1 - w) + Vs[i0 + 1] * w
    objs = []
    for i in range(N):
        ob, k, ax, hr = protos[sp[i]]
        o = bpy.data.objects.new(f"bird{i:05d}", ob.data)
        o.scale = (size[i] * k,) * 3
        o["ax"], o["z"] = ax, hr * size[i] / 2
        bpy.context.collection.objects.link(o)
        o.pass_index = i + 1
        objs.append(o)
    yaw0 = rng.uniform(0, 2 * math.pi, N)
    phase = rng.uniform(0, 2 * math.pi, N)

    def place(t):
        sp_ = np.linalg.norm(Vs[t], axis=1)
        for i, o in enumerate(objs):  # face the walking direction; idle birds turn slowly
            yaw = math.atan2(Vs[t, i, 1], Vs[t, i, 0]) if sp_[i] > .01 else yaw0[i] + .3 * math.sin(phase[i] + .05 * t * a.dt)
            o.location = (Ps[t, i, 0], Ps[t, i, 1], o["z"])
            o.rotation_euler = (0, 0, yaw - (math.pi / 2 if o["ax"] == 1 else 0))

    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    bpy.context.collection.objects.link(cam)
    sc.camera = cam
    cam.data.lens = 24.0
    dist = 1.04 * max((W / 2 + 1) / .75, (H / 2 + 1) / .42)  # the whole square stays in the frame
    tilt, ph0 = float(rng.uniform(.05, .12)), float(rng.uniform(0, 2 * math.pi))

    def camera(t):
        az = -math.pi / 2 + .03 * math.sin(ph0 + .002 * t * a.dt)
        off = dist * math.sin(tilt)
        look(cam, (off * math.cos(az), off * math.sin(az), dist * math.cos(tilt)), (0, 0, 0), 0.0)

    return sc, objs, place, camera, dict(scene="birds", weather="clear", roads=[], model=[pnames[sp[i]] for i in range(N)])


# ------------------------------------------------------------------------------------------------ circuit
def circuit(a, rng):
    """A figure-eight race circuit with rolling height; one branch crosses over the other on a bridge. Cars lap it in
    many lanes and follow the car ahead. A tunnel, gantries, billboards, trees and covered stands hide them."""
    from mose1k_blender_traffic import load_model
    sc = setup(a, hdri=f"{A}/polyhaven/kloofendal_48d_partly_cloudy_puresky_2k.hdr", strength=float(rng.uniform(.9, 1.2)),
               exposure=float(rng.uniform(-.3, .2)))
    grass = textured("grass", f"{A}/polyhaven/aerial_grass_rock_diff_2k.jpg", .006, 1)
    plane("ground", -900, 900, -900, 900, -.05, grass)
    asphalt = textured("asphalt", f"{A}/polyhaven/asphalt_02_diff_2k.jpg", .12, .6)
    white, red = flat("white", (.85, .85, .82)), flat("kerb", (.7, .06, .05))
    conc = flat("concrete", (.5, .5, .48))
    # centre line: a figure eight (lemniscate of Gerono) with a few smooth wiggles; s in [0, 1)
    lanes, lw = int(rng.integers(10, 14)), 3.0
    half = lanes * lw / 2 + 1.0
    M = 6000
    ss = np.arange(M) / M
    for _ in range(200):  # draw shapes until the only crossing is the bridge and no bend is tighter than the track
        Ax, Ay, H = float(rng.uniform(150, 175)), float(rng.uniform(80, 95)), float(rng.uniform(8, 10))
        Bx, By, ph = float(rng.uniform(4, 10)), float(rng.uniform(3, 7)), rng.uniform(0, 2 * math.pi, 2)
        X = Ax * np.sin(2 * math.pi * ss) + Bx * np.sin(6 * math.pi * ss + ph[0])
        Y = Ay * np.sin(4 * math.pi * ss) + By * np.sin(10 * math.pi * ss + ph[1])
        Z = H * (.5 + .5 * np.cos(2 * math.pi * ss))  # high where s = 0, on the ground where s = 0.5: a bridge at the crossing
        P = np.stack([X, Y], 1)
        d1 = (np.roll(P, -1, 0) - np.roll(P, 1, 0)) / 2
        d2 = np.roll(P, -1, 0) - 2 * P + np.roll(P, 1, 0)
        curv = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.linalg.norm(d1, axis=1) ** 3
        if 1 / curv.max() < half + 12:  # the inner lane keeps a radius of at least 12 m
            continue
        seg_ = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1)
        S_, Lt_ = np.r_[0, np.cumsum(seg_)[:-1]], float(seg_.sum())
        sub = np.arange(0, M, 10)
        dd = np.linalg.norm(P[sub, None] - P[None, sub], axis=2)
        arc = np.abs(S_[sub, None] - S_[None, sub])
        arc = np.minimum(arc, Lt_ - arc)
        close = (arc > 4 * (2 * half + 6)) & (dd < 2 * half + 6)  # two different stretches of the track overlap in plan
        if (np.abs(Z[sub, None] - Z[None, sub])[close] < 6.0).any():
            continue  # two stretches meet without enough clearance between their heights
        break
    else:
        raise RuntimeError("no circuit without level crossings")
    seg = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1)
    Ltot = float(seg.sum())
    S = np.r_[0, np.cumsum(seg)[:-1]]  # arc length at each sample
    Tg = np.roll(P, -1, 0) - np.roll(P, 1, 0)
    Tg /= np.linalg.norm(Tg, axis=1, keepdims=True)
    Nm = np.stack([-Tg[:, 1], Tg[:, 0]], 1)

    def at(u):  # arc length -> sample index (periodic)
        return np.searchsorted(S, np.mod(u, Ltot), side="right") - 1

    def ribbon(name, o0, o1, dz, mat, mask=None, mats=None, idx=None):
        V, F, mi = [], [], []
        for i in range(M + 1):
            j = i % M
            for o in (o0, o1):
                c = P[j] + Nm[j] * o
                V.append((c[0], c[1], Z[j] + dz))
        for i in range(M):
            if mask is not None and not mask[i]:
                continue
            F.append((2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2))
            mi.append(0 if idx is None else idx[i])
        me = bpy.data.meshes.new(name)
        me.from_pydata(V, [], F)
        ob = bpy.data.objects.new(name, me)
        bpy.context.collection.objects.link(ob)
        for m in (mats or [mat]):
            ob.data.materials.append(m)
        for f, k in zip(ob.data.polygons, mi):
            f.material_index = k
        return ob

    ribbon("track", -half, half, 0.02, asphalt)
    for sgn in (-1, 1):  # edge lines, red and white kerbs, and the side skirts of the raised parts
        ribbon("line", sgn * (half - .5), sgn * (half - .25), .05, white)
        ribbon("kerb", sgn * half, sgn * (half + 1.2), .06, None, mats=[red, white], idx=((S // 3).astype(int) % 2))
        ribbon("skirt_top", sgn * (half + 1.2), sgn * (half + 1.6), .9, conc, mask=Z > .8)
    low = P[Z < 3]
    for i in range(0, M, 40):  # pillars under the raised parts, never on a lower stretch of the track
        if Z[i] > 3:
            for sgn in (-1, 1):
                c = P[i] + Nm[i] * sgn * half * .55
                if np.min(np.linalg.norm(low - c, axis=1)) < half + 2:
                    continue
                box("pillar", c[0], c[1], 1.4, 1.4, 0, Z[i] - .3, conc)
    # tunnel over a ground stretch, gantries and billboards across the track
    s0 = float(rng.uniform(.56, .64))
    tun = (ss > s0) & (ss < s0 + float(rng.uniform(.04, .06)))
    roof = textured("tunnel", f"{A}/polyhaven/concrete_floor_02_diff_2k.jpg", .05, .7)
    ribbon("tunnel_roof", -half - 2, half + 2, 6.5, roof, mask=tun)
    for sgn in (-1, 1):
        ribbon("tunnel_wall", sgn * (half + 1.6), sgn * (half + 2.2), 6.4, conc, mask=tun)
    ads = [flat(f"ad{i}", c, .4) for i, c in enumerate([(.9, .75, .05), (.05, .3, .75), (.85, .1, .1), (.95, .95, .95), (.1, .55, .2)])]
    for _ in range(int(rng.integers(5, 9))):
        i = int(rng.integers(0, M))
        c = P[i]
        th = math.atan2(Tg[i, 1], Tg[i, 0])
        box("gantry", c[0], c[1], float(rng.uniform(2.5, 6)), 2 * half + 4, Z[i] + 6.5, Z[i] + 8.0, ads[rng.integers(len(ads))], th)
    # trees, some overhanging the track edge, and covered stands outside the circuit
    leaf = [flat(f"leaf{i}", c, .9) for i, c in enumerate([(.08, .25, .06), (.15, .3, .07), (.1, .2, .05)])]
    bark = flat("bark", (.25, .17, .1))
    for _ in range(260):
        c = rng.uniform([-Ax - 60, -Ay - 70], [Ax + 60, Ay + 70])
        dist = np.linalg.norm(P[::10] - c, axis=1)
        d, near = float(dist.min()), int(np.argmin(dist)) * 10
        r = float(rng.uniform(3, 6))
        if d < half + 2.5 or (Z[np.nonzero(dist < half + r + 2)[0] * 10] > 1.5).any():
            continue  # the trunk stands off the track; canopies overhang only stretches on the ground
        bpy.ops.mesh.primitive_cylinder_add(radius=.4, depth=6, location=(c[0], c[1], 3))
        bpy.context.active_object.data.materials.append(bark)
        bpy.ops.mesh.primitive_ico_sphere_add(radius=r, subdivisions=2, location=(c[0], c[1], 6 + r * .6))
        bpy.context.active_object.scale = (1, 1, .75)
        bpy.context.active_object.data.materials.append(leaf[rng.integers(len(leaf))])
    stand = textured("stand", f"{A}/polyhaven/metal_plate_diff_2k.jpg", .1, .4)
    for _ in range(int(rng.integers(3, 6))):
        i = int(rng.integers(0, M))
        if Z[i] > 1:
            continue
        sgn = rng.choice([-1, 1])
        c = P[i] + Nm[i] * sgn * (half + 9)
        th = math.atan2(Tg[i, 1], Tg[i, 0])
        box("stand", c[0], c[1], float(rng.uniform(40, 70)), 14, 0, 4, conc, th)
        cr = P[i] + Nm[i] * sgn * (half + 5)
        box("stand_roof", cr[0], cr[1], float(rng.uniform(40, 70)), 12, 9, 9.4, stand, th)
    # cars: race and sports models with bright liveries; per lane a speed; follow the car ahead around the loop
    names = ["race", "race-future", "sedan-sports", "hatchback-sports", "suv-luxury", "police", "taxi"]
    plen = 4.4
    protos = [load_model(m) for m in names]
    pw = np.array([5, 4, 3, 2, 1, .5, .5])
    lane_S, lane_L = [], []
    for k in range(lanes):  # arc length along each lane's own line
        off = -half + 1.0 + (k + .5) * lw
        Pk = P + Nm * off
        sk = np.linalg.norm(np.roll(Pk, -1, 0) - Pk, axis=1)
        lane_S.append(np.r_[0, np.cumsum(sk)[:-1]])
        lane_L.append(float(sk.sum()))
    cars = []  # lane, offset, u (along the lane), v_lane, proto
    for k in range(lanes):
        off = -half + 1.0 + (k + .5) * lw
        Ltot = lane_L[k]
        v_lane = float(rng.uniform(4, 9))
        gap = float(rng.uniform(1.2, 4.0))
        u = float(rng.uniform(0, 5))
        while u < Ltot - plen - gap:
            cars.append([k, off + rng.normal(0, .08), u, v_lane * rng.uniform(.9, 1.1), int(rng.choice(len(names), p=pw / pw.sum()))])
            u += plen + max(gap * rng.uniform(.5, 1.8), 1.0)
    cars = np.array(cars)
    N = len(cars)
    livery = np.array([(.9, .05, .05), (.05, .2, .8), (.95, .75, .05), (.05, .6, .2), (.95, .95, .95), (.08, .08, .09),
                       (.9, .35, .02), (.5, .1, .7), (.2, .75, .85), (.95, .4, .6)])
    objs = []
    for i, c in enumerate(cars):
        ob = bpy.data.objects.new(f"car{i:05d}", protos[int(c[4])].data)
        bpy.context.collection.objects.link(ob)
        ob.pass_index = i + 1
        ob.color = (*np.clip(livery[rng.integers(len(livery))] * rng.uniform(.85, 1.1), 0, 1), 1)
        objs.append(ob)
    dt = .12 * a.dt
    u, v = cars[:, 2].copy(), cars[:, 3].copy()
    U = [u.copy()]
    LL = np.array([lane_L[int(k)] for k in cars[:, 0]])
    for t in range(1, a.frames):
        u = np.mod(u, LL)
        for k in range(lanes):
            Ltot = lane_L[k]
            ii = np.nonzero(cars[:, 0] == k)[0]
            o = ii[np.argsort(np.mod(u[ii], Ltot))]
            uo = np.mod(u[o], Ltot)
            gapn = np.r_[uo[1:] - uo[:-1], uo[0] + Ltot - uo[-1]] - plen - 1.0
            v[o] = np.clip(v[o] + .3 * (cars[o, 3] - v[o]) - np.clip(5 - gapn, 0, None) * .6, 0, 25)
        un = u + v * dt
        for k in range(lanes):  # hard rule: never closer than 0.8 m to the car ahead (two sweeps round the loop)
            Ltot = lane_L[k]
            ii = np.nonzero(cars[:, 0] == k)[0]
            o = ii[np.argsort(np.mod(u[ii], Ltot))]
            uo = un[o].copy()
            for _ in range(2):
                for m in range(len(o) - 1, -1, -1):
                    lead = uo[(m + 1) % len(o)] + (Ltot if m == len(o) - 1 else 0)
                    if uo[m] > lead - plen - .8:
                        uo[m] = lead - plen - .8
            un[o] = uo
        v = np.maximum((un - u) / dt, 0)
        u = un
        U.append(u.copy())
    U = np.stack(U)

    def place(t):
        j = np.array([np.searchsorted(lane_S[int(cars[i, 0])], np.mod(U[t, i], lane_L[int(cars[i, 0])]), side="right") - 1
                      for i in range(N)])
        j2 = (j + 3) % M
        slope = (Z[j2] - Z[j]) / np.maximum(S[j2] - S[j] if True else 1, 1e-3)
        slope = np.where(j2 > j, slope, 0)
        for i, ob in enumerate(objs):
            c = P[j[i]] + Nm[j[i]] * cars[i, 1]
            ob.location = (c[0], c[1], Z[j[i]] + .03)
            ob.rotation_euler = (math.atan(slope[i]), 0, math.atan2(Tg[j[i], 1], Tg[j[i], 0]) - math.pi / 2)
            ob.rotation_mode = "ZXY"

    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    bpy.context.collection.objects.link(cam)
    sc.camera = cam
    cam.data.lens = float(rng.uniform(22, 25))
    dist, tilt, az0 = float(rng.uniform(290, 310)), float(rng.uniform(.15, .35)), float(rng.uniform(0, 2 * math.pi))

    def camera(t):
        az = az0 + .0015 * t * a.dt
        off = dist * math.sin(tilt)
        look(cam, (off * math.cos(az), off * math.sin(az), dist * math.cos(tilt)), (0, 0, 0), 0.0)

    return sc, objs, place, camera, dict(scene="circuit", weather="clear", roads=[], model=[names[int(c[4])] for c in cars])


# ------------------------------------------------------------------------------------------------ karting
def karting(a, rng):
    """A flat serpentine kart track seen whole from above; karts lap it in many lanes and follow the kart ahead, so
    every kart stays in view for the whole video. Footbridges, a covered pit stretch, tyre walls and overhanging trees
    hide them for short stretches."""
    from mose1k_blender_traffic import load_model
    sc = setup(a, hdri=f"{A}/polyhaven/kloofendal_48d_partly_cloudy_puresky_2k.hdr", strength=float(rng.uniform(.9, 1.2)),
               exposure=float(rng.uniform(-.3, .2)))
    grass = textured("grass", f"{A}/polyhaven/aerial_grass_rock_diff_2k.jpg", .01, 1)
    plane("ground", -600, 600, -600, 600, -.05, grass)
    asphalt = textured("asphalt", f"{A}/polyhaven/asphalt_02_diff_2k.jpg", .2, .6)
    white, red = flat("white", (.85, .85, .82)), flat("kerb", (.7, .06, .05))
    conc = flat("concrete", (.5, .5, .48))
    lanes, lw = int(rng.integers(4, 6)), 1.9
    half = lanes * lw / 2 + .6
    M = 6000

    def resample(Q, m):  # closed polyline -> m points evenly spaced in arc length
        sg = np.linalg.norm(np.roll(Q, -1, 0) - Q, axis=1)
        c = np.r_[0, np.cumsum(sg)]
        t = np.arange(m) * c[-1] / m
        Qc = np.vstack([Q, Q[:1]])
        return np.stack([np.interp(t, c, Qc[:, 0]), np.interp(t, c, Qc[:, 1])], 1)

    def arc(cx, cy, r, a0, a1, n=200):
        aa = np.linspace(a0, a1, n, endpoint=False)
        return np.stack([cx + r * np.cos(aa), cy + r * np.sin(aa)], 1)

    for _ in range(200):  # a serpentine: R straights joined by hairpins, closed by a return straight on the left
        R = int(rng.choice([4, 6]))
        sp = 2 * half + float(rng.uniform(7, 10))  # centre-line distance of neighbouring straights
        r_ret = sp / 2 + 2 * half + float(rng.uniform(4, 6))  # radius of the two corners of the return straight
        H = (R - 1) * sp
        Lx = 1.75 * (H + 2 * half) - sp / 2 - r_ret  # the layout is about 16:9
        xL, xR, y0 = -Lx / 2, Lx / 2, -H / 2
        wig, lam = float(rng.uniform(0, 1.5)), float(rng.uniform(40, 80))
        pts = []
        for i in range(R):
            y = y0 + i * sp
            xs = np.linspace(xL, xR, 400, endpoint=False) if i % 2 == 0 else np.linspace(xR, xL, 400, endpoint=False)
            pts.append(np.stack([xs, y + wig * np.sin(2 * math.pi * (xs - xL) / lam) * np.sin(math.pi * (xs - xL) / Lx)], 1))
            if i < R - 1:  # hairpin on the right after an even straight, on the left after an odd one
                pts.append(arc(xR, y + sp / 2, sp / 2, -math.pi / 2, math.pi / 2) if i % 2 == 0 else
                           arc(xL, y + sp / 2, sp / 2, 3 * math.pi / 2, math.pi / 2))
        yT = y0 + (R - 1) * sp
        pts.append(arc(xL, yT - r_ret, r_ret, math.pi / 2, math.pi))
        ys = np.linspace(yT - r_ret, y0 + r_ret, 300, endpoint=False)
        pts.append(np.stack([np.full_like(ys, xL - r_ret), ys], 1))
        pts.append(arc(xL, y0 + r_ret, r_ret, math.pi, 3 * math.pi / 2))
        P = resample(np.vstack(pts), M)
        d1 = (np.roll(P, -1, 0) - np.roll(P, 1, 0)) / 2
        d2 = np.roll(P, -1, 0) - 2 * P + np.roll(P, 1, 0)
        curv = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.linalg.norm(d1, axis=1) ** 3
        if 1 / curv.max() < half + 3:
            continue
        seg_ = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1)
        S_, Lt_ = np.r_[0, np.cumsum(seg_)[:-1]], float(seg_.sum())
        sub = np.arange(0, M, 10)
        dd = np.linalg.norm(P[sub, None] - P[None, sub], axis=2)
        arc_ = np.abs(S_[sub, None] - S_[None, sub])
        arc_ = np.minimum(arc_, Lt_ - arc_)
        if ((arc_ > 4 * (2 * half + 4)) & (dd < 2 * half + 4)).any():
            continue  # two stretches of the track would overlap
        break
    else:
        raise RuntimeError("no kart track found")
    P -= (P.min(0) + P.max(0)) / 2
    th = 2 * math.pi * np.arange(M) / M
    Z = np.zeros(M)
    seg = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1)
    S = np.r_[0, np.cumsum(seg)[:-1]]
    Tg = np.roll(P, -1, 0) - np.roll(P, 1, 0)
    Tg /= np.linalg.norm(Tg, axis=1, keepdims=True)
    Nm = np.stack([-Tg[:, 1], Tg[:, 0]], 1)

    def ribbon(name, o0, o1, dz, mat, mask=None, mats=None, idx=None):
        V, F, mi = [], [], []
        for i in range(M + 1):
            j = i % M
            for o in (o0, o1):
                c = P[j] + Nm[j] * o
                V.append((c[0], c[1], Z[j] + dz))
        for i in range(M):
            if mask is not None and not mask[i]:
                continue
            F.append((2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2))
            mi.append(0 if idx is None else idx[i])
        me = bpy.data.meshes.new(name)
        me.from_pydata(V, [], F)
        ob = bpy.data.objects.new(name, me)
        bpy.context.collection.objects.link(ob)
        for m in (mats or [mat]):
            ob.data.materials.append(m)
        for f, k in zip(ob.data.polygons, mi):
            f.material_index = k
        return ob

    ribbon("track", -half, half, 0.02, asphalt)
    for sgn in (-1, 1):
        ribbon("line", sgn * (half - .35), sgn * (half - .2), .04, white)
        ribbon("kerb", sgn * half, sgn * (half + .8), .05, None, mats=[red, white], idx=((S // 2).astype(int) % 2))
    tyre = flat("tyre", (.04, .04, .045), .7)
    for sgn in (-1, 1):  # tyre walls on the outside of the bends
        bend = np.zeros(M, bool)
        k = np.nonzero(1 / np.maximum(curv, 1e-9) < 45)[0]
        bend[k] = True
        ribbon("wall_tyre", sgn * (half + 1.6), sgn * (half + 2.3), .9, tyre, mask=bend)
    # a covered pit stretch and footbridges across the track (above the karts), billboards on the footbridges
    s0 = float(rng.uniform(0, 1))
    pit = np.abs(np.mod(th / (2 * math.pi) - s0 + .5, 1) - .5) < float(rng.uniform(.008, .014))
    roof = textured("pit_roof", f"{A}/polyhaven/metal_plate_diff_2k.jpg", .1, .4)
    ribbon("pit_roof", -half - 1.5, half + 1.5, 3.6, roof, mask=pit)
    for sgn in (-1, 1):
        ribbon("pit_wall", sgn * (half + 1.2), sgn * (half + 1.6), 3.5, conc, mask=pit)
    ads = [flat(f"ad{i}", c, .4) for i, c in enumerate([(.9, .75, .05), (.05, .3, .75), (.85, .1, .1), (.95, .95, .95), (.1, .55, .2)])]
    for _ in range(int(rng.integers(4, 7))):
        i = int(rng.integers(0, M))
        c = P[i]
        box("gantry", c[0], c[1], float(rng.uniform(2, 4)), 2 * half + 3, 3.4, 4.4, ads[rng.integers(len(ads))],
            math.atan2(Tg[i, 1], Tg[i, 0]))
    leaf = [flat(f"leaf{i}", c, .9) for i, c in enumerate([(.08, .25, .06), (.15, .3, .07), (.1, .2, .05)])]
    bark = flat("bark", (.25, .17, .1))
    ext = np.abs(P).max(0)
    for _ in range(200):  # trees inside and around the loop; canopies may overhang the track edge
        c = rng.uniform(-ext - 30, ext + 30)
        d = float(np.min(np.linalg.norm(P[::5] - c, axis=1)))
        if d < half + 3:
            continue
        rr = float(rng.uniform(2.5, 5))
        bpy.ops.mesh.primitive_cylinder_add(radius=.3, depth=5, location=(c[0], c[1], 2.5))
        bpy.context.active_object.data.materials.append(bark)
        bpy.ops.mesh.primitive_ico_sphere_add(radius=rr, subdivisions=2, location=(c[0], c[1], 5 + rr * .6))
        bpy.context.active_object.scale = (1, 1, .75)
        bpy.context.active_object.data.materials.append(leaf[rng.integers(len(leaf))])
    # karts: five kit karts with bright bodies; per lane a speed; follow the kart ahead around the loop
    names = [f"kart-oo{c}i" for c in "bdlpz"]
    plen = 2.0
    protos = [load_model(m) for m in names]
    lane_S, lane_L = [], []
    for k in range(lanes):
        off = -half + .6 + (k + .5) * lw
        Pk = P + Nm * off
        sk = np.linalg.norm(np.roll(Pk, -1, 0) - Pk, axis=1)
        lane_S.append(np.r_[0, np.cumsum(sk)[:-1]])
        lane_L.append(float(sk.sum()))
    karts = []
    for k in range(lanes):
        off = -half + .6 + (k + .5) * lw
        v_lane = float(rng.uniform(1.2, 2.6))
        gap = float(rng.uniform(.7, 1.6))
        u = float(rng.uniform(0, 3))
        while u < lane_L[k] - plen - gap:
            karts.append([k, off + rng.normal(0, .05), u, v_lane * rng.uniform(.9, 1.1), int(rng.integers(len(names)))])
            u += plen + max(gap * rng.uniform(.5, 1.8), .6)
    karts = np.array(karts)
    N = len(karts)
    livery = np.array([(.9, .05, .05), (.05, .2, .8), (.95, .75, .05), (.05, .6, .2), (.95, .95, .95), (.08, .08, .09),
                       (.9, .35, .02), (.5, .1, .7), (.2, .75, .85), (.95, .4, .6)])
    objs = []
    for i, c in enumerate(karts):
        ob = bpy.data.objects.new(f"kart{i:05d}", protos[int(c[4])].data)
        bpy.context.collection.objects.link(ob)
        ob.pass_index = i + 1
        ob.color = (*np.clip(livery[rng.integers(len(livery))] * rng.uniform(.85, 1.1), 0, 1), 1)
        objs.append(ob)
    dt = .12 * a.dt
    u, v = karts[:, 2].copy(), karts[:, 3].copy()
    U = [u.copy()]
    LL = np.array([lane_L[int(k)] for k in karts[:, 0]])
    for t in range(1, a.frames):
        u = np.mod(u, LL)
        for k in range(lanes):
            Ltot = lane_L[k]
            ii = np.nonzero(karts[:, 0] == k)[0]
            o = ii[np.argsort(np.mod(u[ii], Ltot))]
            uo = np.mod(u[o], Ltot)
            gapn = np.r_[uo[1:] - uo[:-1], uo[0] + Ltot - uo[-1]] - plen - .6
            v[o] = np.clip(v[o] + .3 * (karts[o, 3] - v[o]) - np.clip(2.5 - gapn, 0, None) * .6, 0, 8)
        un = u + v * dt
        for k in range(lanes):  # hard rule: never closer than 0.4 m to the kart ahead (two sweeps round the loop)
            Ltot = lane_L[k]
            ii = np.nonzero(karts[:, 0] == k)[0]
            o = ii[np.argsort(np.mod(u[ii], Ltot))]
            uo = un[o].copy()
            for _ in range(2):
                for m in range(len(o) - 1, -1, -1):
                    lead = uo[(m + 1) % len(o)] + (Ltot if m == len(o) - 1 else 0)
                    if uo[m] > lead - plen - .4:
                        uo[m] = lead - plen - .4
            un[o] = uo
        v = np.maximum((un - u) / dt, 0)
        u = un
        U.append(u.copy())
    U = np.stack(U)

    def place(t):
        for i, ob in enumerate(objs):
            k = int(karts[i, 0])
            j = np.searchsorted(lane_S[k], np.mod(U[t, i], lane_L[k]), side="right") - 1
            c = P[j] + Nm[j] * karts[i, 1]
            ob.location = (c[0], c[1], .03)
            ob.rotation_euler = (0, 0, math.atan2(Tg[j, 1], Tg[j, 0]) - math.pi / 2)

    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    bpy.context.collection.objects.link(cam)
    sc.camera = cam
    cam.data.lens = 24.0  # 36 mm sensor: half the frame spans .75 x distance across and .42 x distance up
    sx, sy = float(np.abs(P[:, 0]).max() + half + 3), float(np.abs(P[:, 1]).max() + half + 3)
    dist = 1.06 * max(sx / .75, sy / .42)  # the whole track stays in the frame: no kart ever leaves it
    tilt, ph0 = float(rng.uniform(.1, .2)), float(rng.uniform(0, 2 * math.pi))

    def camera(t):  # seen from the south, swaying slightly
        az = -math.pi / 2 + .04 * math.sin(ph0 + .002 * t * a.dt)
        off = dist * math.sin(tilt)
        look(cam, (off * math.cos(az), off * math.sin(az), dist * math.cos(tilt)), (0, 0, 0), 0.0)

    return sc, objs, place, camera, dict(scene="karting", weather="clear", roads=[], model=[names[int(c[4])] for c in karts])


def condition(sc, cond, meta):
    """Lighting condition on top of a built scene: scales the sky and every lamp, desaturates or tints the sky and adds
    leaves haze (fog, murky water) to tools/mose1k/mose1k_blender_post.py: a world volume would block the sky light in Cycles.
    The condition is stored as the video's weather (statistics: AW = fog / murky, LL = dusk / indoor-dim)."""
    if cond in ("", "clear", "night", "studio", "indoor"):
        return
    sky, lamp, expo, sat, tint = {"overcast": (.45, .35, -.2, .35, None), "dusk": (.4, .3, -.1, .8, (1, .68, .48)),
                                  "fog": (.6, .5, 0, .3, None), "indoor-dim": (.35, .25, -.6, 1, None),
                                  "murky": (.7, .7, -.2, .55, (.8, .95, .75))}[cond]
    nt = sc.world.node_tree
    bg = nt.nodes["Background"]
    bg.inputs[1].default_value *= sky
    src = bg.inputs[0].links[0].from_socket if bg.inputs[0].is_linked else None
    if src is not None:
        hs = nt.nodes.new("ShaderNodeHueSaturation")
        hs.inputs["Saturation"].default_value = sat
        nt.links.new(src, hs.inputs["Color"])
        out = hs.outputs[0]
        if tint:
            mix = nt.nodes.new("ShaderNodeMixRGB")
            mix.blend_type = "MULTIPLY"
            mix.inputs[0].default_value = 1.0
            mix.inputs[2].default_value = (*tint, 1)
            nt.links.new(out, mix.inputs[1])
            out = mix.outputs[0]
        nt.links.new(out, bg.inputs[0])
    for L in bpy.data.lights:
        L.energy *= lamp
        if tint:
            L.color = tint
    sc.view_settings.exposure += expo
    meta["weather"] = cond


def main():
    a = args_()
    rng = np.random.default_rng(a.seed)
    if a.scene in ("fishpond", "birds"):
        assets = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "mose1k_assets.json")))
        key = "fish" if a.scene == "fishpond" else "birds"
        sc, objs, place, camera, meta = globals()[a.scene](a, rng, assets[key], assets[f"{key}_names"])
    else:
        sc, objs, place, camera, meta = globals()[a.scene](a, rng)
    condition(sc, a.condition, meta)
    render_loop(a, sc, objs, place, camera, meta)


if __name__ == "__main__" and "mose1k_render" in sys.argv[sys.argv.index("-P") + 1]:
    main()
