"""MOSE1K rendered scene: an interchange seen from above (Blender, Cycles), with an object-index pass for exact masks.

Run inside Blender (4.2), headless:

    blender -b -P tools/mose1k/mose1k_blender_traffic.py -- --out <dir> --seed 0 --frames 40 [--samples 24] [--only 0,20,39]

Assets (CC0, direct downloads under $MOSE1K_ASSETS): the Kenney Car Kit models, and a
Poly Haven sky, asphalt and grass texture. Every vehicle is an instance of one of the kit's models with its own paint
tint, drives in its lane at the speed of that lane with its own offset, and brakes behind the vehicle ahead. A wide
ground-level highway is crossed by elevated roads, so vehicles disappear under a deck and reappear behind it, and
blocks of buildings stand beside the roads. A video draws one weather (clear, overcast, dusk, fog, rain, snow), which
sets the light and the ground here and the fog and rain of tools/mose1k/mose1k_blender_post.py. The camera looks down from
above, slightly tilted, and drifts and turns slowly. Writes <out>/rgb/%05d.png and <out>/idx/%05d.npy (object
index per pixel); tools/mose1k/mose1k_blender_post.py turns them into JPEGImages and Annotations.
"""
import argparse
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Vector

A = os.environ.get("MOSE1K_ASSETS", "assets_cc0")  # CC0 downloads, see docs/DATA.md
MODELS = ["sedan", "sedan-sports", "suv", "suv-luxury", "hatchback-sports", "taxi", "police", "van", "delivery",
          "delivery-flat", "truck", "truck-flat", "ambulance", "firetruck", "garbage-truck", "race", "race-future"]
LENGTH = {"truck": 7.5, "truck-flat": 7.5, "firetruck": 8.5, "garbage-truck": 8.0, "delivery": 6.5, "delivery-flat": 6.5,
          "van": 5.2, "ambulance": 5.6, **{f"kart-oo{c}i": 2.0 for c in "bdlpz"}}  # metres; others 4.4


def args_():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--dt", type=float, default=1.0)  # simulated time per frame; 0.5 doubles the frame rate
    ap.add_argument("--samples", type=int, default=24)
    ap.add_argument("--only", default="")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--weather", default="")
    ap.add_argument("--check", action="store_true")  # no rendering: count mesh interpenetrations
    return ap.parse_args(sys.argv[sys.argv.index("--") + 1:])


def load_model(name):
    """One joined mesh object per kit model, scaled to its length, nose towards +Y, wheels on z = 0."""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=f"{A}/kenney_car/Models/GLB format/{name}.glb")
    new = [o for o in bpy.data.objects if o not in before]
    names = [o.name for o in new]
    meshes = [o for o in new if o.type == "MESH"]
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
    bpy.ops.object.join()
    ob = bpy.context.view_layer.objects.active
    for nm in names:  # empties left by the import
        if nm in bpy.data.objects and nm != ob.name:
            bpy.data.objects.remove(bpy.data.objects[nm])
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    co = np.array([v.co[:] for v in ob.data.vertices])
    lo, hi = co.min(0), co.max(0)
    ext = hi - lo
    long_axis = int(np.argmax(ext[:2]))
    k = LENGTH.get(name, 4.4) / ext[long_axis]
    kw = min(k, 2.4 / ext[1 - long_axis])  # no vehicle wider than 2.4 m (lanes are 3.6 m)
    for v in ob.data.vertices:
        c = (np.array(v.co[:]) - [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]]) * k
        c[1 - long_axis] *= kw / k
        if long_axis == 0:
            c = np.array([-c[1], c[0], c[2]])
        v.co = c
    for m in ob.data.materials:  # paint tint: multiply the base colour by the object colour
        nt = m.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None or not bsdf.inputs["Base Color"].links:
            continue
        src = bsdf.inputs["Base Color"].links[0].from_socket
        mix = nt.nodes.new("ShaderNodeMixRGB")
        mix.blend_type = "MULTIPLY"
        mix.inputs[0].default_value = 1
        info = nt.nodes.new("ShaderNodeObjectInfo")
        nt.links.new(src, mix.inputs[1])
        nt.links.new(info.outputs["Color"], mix.inputs[2])
        nt.links.new(mix.outputs[0], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = .35
    ob.hide_render = True
    ob.hide_viewport = True
    return ob


def textured(name, image, scale, rough=.9):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(image)
    co = nt.nodes.new("ShaderNodeNewGeometry")  # world position, so scaled boxes are not stretched
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (scale, scale, 1)
    nt.links.new(co.outputs["Position"], mp.inputs[0])
    nt.links.new(mp.outputs[0], tex.inputs[0])
    bsdf = nt.nodes["Principled BSDF"]
    nt.links.new(tex.outputs[0], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = rough
    return m


def plane(name, x0, x1, y0, y1, z, mat):
    me = bpy.data.meshes.new(name)
    me.from_pydata([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], [], [(0, 1, 2, 3)])
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    ob.data.materials.append(mat)
    return ob


WEATHER = ["clear", "overcast", "dusk", "fog", "rain", "snow"]


def flat(name, rgb, rough=.8):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*rgb, 1)
    b.inputs["Roughness"].default_value = rough
    return m


def box(name, cx, cy, sx, sy, z0, z1, mat, rot=0.0):
    bpy.ops.mesh.primitive_cube_add(size=1, location=(cx, cy, (z0 + z1) / 2), rotation=(0, 0, rot))
    ob = bpy.context.active_object
    ob.name = name
    ob.scale = (sx, sy, z1 - z0)
    ob.data.materials.append(mat)
    return ob


def main():
    a = args_()
    rng = np.random.default_rng(a.seed)
    weather = a.weather or WEATHER[a.seed % len(WEATHER)]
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
    sc.view_settings.exposure = {"dusk": -1.6, "overcast": -.5, "fog": -.3, "rain": -.9}.get(weather, 0.0)

    w = bpy.data.worlds.new("w")
    sc.world = w
    w.use_nodes = True
    env = w.node_tree.nodes.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(f"{A}/polyhaven/kloofendal_48d_partly_cloudy_puresky_2k.hdr")
    mp = w.node_tree.nodes.new("ShaderNodeMapping")
    co = w.node_tree.nodes.new("ShaderNodeTexCoord")
    mp.inputs["Rotation"].default_value = (0, 0, float(rng.uniform(0, 2 * math.pi)))  # sun direction
    w.node_tree.links.new(co.outputs["Generated"], mp.inputs[0])
    w.node_tree.links.new(mp.outputs[0], env.inputs[0])
    w.node_tree.links.new(env.outputs[0], w.node_tree.nodes["Background"].inputs[0])
    w.node_tree.nodes["Background"].inputs[1].default_value = float(rng.uniform(.9, 1.15))
    if weather in ("overcast", "fog", "rain", "snow"):  # no direct sun: a uniform grey sky
        w.node_tree.links.remove(w.node_tree.nodes["Background"].inputs[0].links[0])
        w.node_tree.nodes["Background"].inputs[0].default_value = (.75, .78, .82, 1)
        w.node_tree.nodes["Background"].inputs[1].default_value = 1.3

    wet = weather == "rain"
    asphalt = textured("asphalt", f"{A}/polyhaven/asphalt_02_diff_2k.jpg", .12, .25 if wet else .9)
    if weather == "snow":
        ground = flat("snow", (.86, .88, .9), .6)
    else:
        ground = textured("grass", f"{A}/polyhaven/aerial_grass_rock_diff_2k.jpg", .006, 1)
    plane("ground", -900, 900, -900, 900, -.05, ground)
    white = flat("white", (.85, .85, .8))
    conc = flat("concrete", (.5, .5, .48))
    lw = 3.6

    # roads: (centre, heading, height, lanes per direction). One wide highway on the ground and elevated crossings
    heading = float(rng.uniform(-.15, .15))
    roads = [dict(c=np.zeros(2), th=heading, z=0.0, n=int(rng.integers(13, 18)))]
    for k in range(int(rng.integers(2, 4))):
        along = float((k - .5 * rng.uniform(.6, 1.4)) * rng.uniform(85, 120) * rng.choice([-1, 1]))
        d = np.array([-math.sin(heading), math.cos(heading)])
        roads.append(dict(c=d * along, th=heading + math.pi / 2 + float(rng.uniform(-.35, .35)), z=float(rng.uniform(7.5, 9.5)) + 6.5 * (k % 2),
                          n=int(rng.integers(2, 5))))
    L = 700.0
    verts, faces = [], []
    for r in roads:  # geometry of every road first, so pillars can avoid all other decks
        r.update(e=np.array([-math.sin(r["th"]), math.cos(r["th"])]), q=np.array([math.cos(r["th"]), math.sin(r["th"])]),
                 half=r["n"] * lw + 1.5)
    for ri, r in enumerate(roads):
        half = r["n"] * lw + 1.5
        e = np.array([-math.sin(r["th"]), math.cos(r["th"])])  # driving axis
        q = np.array([math.cos(r["th"]), math.sin(r["th"])])  # across the road
        r.update(e=e, q=q, half=half)
        deck = box(f"road{ri}", r["c"][0], r["c"][1], 2 * half + 4, 2 * L, r["z"] - (1.2 if r["z"] else .02), r["z"], asphalt, r["th"])
        if r["z"]:
            for u in np.arange(-L, L, 38.0):  # pillars and parapets of an elevated road
                for sgn in (-1, 1):
                    c = r["c"] + e * u + q * sgn * half * .6
                    if any(abs((c - g["c"]) @ g["q"]) < g["half"] + 3 for g in roads if g is not r and g["z"] < r["z"]):
                        continue  # it would stand on a lower road
                    box("pillar", c[0], c[1], 1.6, 1.6, 0, r["z"] - 1.2, conc)
            for sgn in (-1, 1):
                c = r["c"] + q * sgn * (half + 1.8)
                box("parapet", c[0], c[1], .4, 2 * L, r["z"], r["z"] + 1.0, conc, r["th"])

        def quad(x0, x1, u0, u1, z=r["z"] + .03):
            i = len(verts)
            for x, u in ((x0, u0), (x1, u0), (x1, u1), (x0, u1)):
                c = r["c"] + q * x + e * u
                verts.append((c[0], c[1], z))
            faces.append((i, i + 1, i + 2, i + 3))

        for sgn in (-1, 1):
            for k in range(r["n"] + 1):
                x = sgn * (1.5 + k * lw)
                if k in (0, r["n"]):
                    quad(x - .14, x + .14, -L, L)
                else:
                    for u in np.arange(-L, L, 12.0):
                        quad(x - .11, x + .11, u, u + 5)
        quad(-1.0, 1.0, -L, L, r["z"] + .3)  # median
    me = bpy.data.meshes.new("lines")
    me.from_pydata(verts, [], faces)
    ln = bpy.data.objects.new("lines", me)
    bpy.context.collection.objects.link(ln)
    ln.data.materials.append(white)

    # blocks of buildings beside the roads (they hide vehicles behind them when the camera is tilted)
    roofs = [flat(f"roof{i}", c) for i, c in enumerate([(.55, .52, .5), (.4, .42, .45), (.6, .45, .38), (.7, .7, .68), (.3, .33, .36)])]
    for _ in range(140):
        c = rng.uniform(-330, 330, 2)
        sx, sy = rng.uniform(12, 38, 2)
        if all(abs((c - r["c"]) @ r["q"]) > r["half"] + 6 + max(sx, sy) * .75 for r in roads):
            box("bld", c[0], c[1], sx, sy, 0, float(rng.uniform(5, 28)), roofs[rng.integers(len(roofs))], float(heading + rng.choice([0, math.pi / 2])))

    # vehicles: per lane a speed and a density; positions advance with a simple car-following rule
    protos = [load_model(m) for m in MODELS]
    plen = [LENGTH.get(m, 4.4) for m in MODELS]
    pw = np.array([6, 4, 6, 3, 4, 2, 1, 3, 2, 1, 2, 1, .5, .5, .5, .7, .5])
    dt = .12 * a.dt
    cars = []  # road, lateral offset, direction, u (along the driving direction), speed, proto, lane id
    lane_id = 0
    lane_of = {}  # (road, side, lane index) -> lane id; a U-turn moves a vehicle to (road, -side, index)
    for ri, r in enumerate(roads):
        for sgn in (-1, 1):
            for k in range(r["n"]):
                lane_of[(ri, sgn, k)] = lane_id
                x = sgn * (1.5 + (k + .5) * lw)
                v_lane = float(rng.uniform(5, 24) * (1 if rng.uniform() > .3 else .2))  # some lanes are jammed
                gap = float(rng.uniform(1.5, 5) + v_lane * rng.uniform(.12, .4))
                u = -330 + rng.uniform(0, 10)  # centre of the next vehicle
                prev = None
                while u < 330:
                    p = int(rng.choice(len(protos), p=pw / pw.sum()))
                    if prev is not None:
                        u += (plen[prev] + plen[p]) / 2 + max(gap * rng.uniform(.6, 1.6), 1.0)
                    cars.append([ri, x + rng.normal(0, .08), -sgn, u, v_lane * rng.uniform(.85, 1.15), p, lane_id])
                    prev = p
                lane_id += 1
    cars = np.array(cars)
    N = len(cars)
    palette = np.array([(1, 1, 1), (.9, .9, .9), (.25, .25, .27), (.08, .08, .09), (.75, .08, .08), (.1, .25, .6), (.6, .6, .62),
                        (.8, .65, .2), (.15, .4, .2), (.55, .3, .12)])
    objs = []
    for i, c in enumerate(cars):
        ob = bpy.data.objects.new(f"car{i:05d}", protos[int(c[5])].data)
        bpy.context.collection.objects.link(ob)
        ob.pass_index = i + 1
        col = palette[rng.integers(len(palette))] * rng.uniform(.8, 1.1)
        ob.color = (*np.clip(col, 0, 1), 1)
        ob.rotation_euler = (0, 0, roads[int(c[0])]["th"] + (0 if c[2] > 0 else math.pi))
        objs.append(ob)
    opposite = {lid: lane_of[(ri, -sgn, k)] for (ri, sgn, k), lid in lane_of.items()}
    UTURN = 380.0  # metres from the road centre, out of view: vehicles turn round into the opposite lane and come back
    u = cars[:, 3].copy()
    v = cars[:, 4].copy()
    U, Xh, Dh = [u.copy()], [cars[:, 1].copy()], [cars[:, 2].copy()]
    for t in range(1, a.frames):
        for Lid in np.unique(cars[:, 6]):
            ii = np.nonzero(cars[:, 6] == Lid)[0]
            o = ii[np.argsort(u[ii])]
            hl = np.array([plen[int(p)] for p in cars[o, 5]]) / 2
            gapn = np.r_[u[o][1:] - u[o][:-1] - hl[1:] - hl[:-1], 1e3]  # bumper to bumper
            v[o] = np.clip(v[o] + .4 * (cars[o, 4] - v[o]) - np.clip(8 - gapn, 0, None) * .5, 0, 30)
        un = u + v * dt
        for Lid in np.unique(cars[:, 6]):  # hard rule: never closer than 0.8 m to the vehicle ahead
            ii = np.nonzero(cars[:, 6] == Lid)[0]
            o = ii[np.argsort(u[ii])]
            hl = np.array([plen[int(p)] for p in cars[o, 5]]) / 2
            for m in range(len(o) - 2, -1, -1):
                lim = un[o[m + 1]] - hl[m + 1] - hl[m] - .8
                if un[o[m]] > lim:
                    un[o[m]] = lim
        v = np.maximum((un - u) / dt, 0)
        u = un
        for i in np.nonzero(u > UTURN)[0]:  # same place, opposite direction: u -> -u, behind the last vehicle there
            L2 = opposite[int(cars[i, 6])]
            jj = np.nonzero(cars[:, 6] == L2)[0]
            nu = -u[i]
            if len(jj):
                last = jj[np.argmin(u[jj])]
                nu = min(nu, u[last] - (plen[int(cars[last, 5])] + plen[int(cars[i, 5])]) / 2 - 2.0)
            u[i], cars[i, 1], cars[i, 2], cars[i, 6] = nu, -cars[i, 1], -cars[i, 2], L2
        U.append(u.copy())
        Xh.append(cars[:, 1].copy())
        Dh.append(cars[:, 2].copy())
    U, Xh, Dh = np.stack(U), np.stack(Xh), np.stack(Dh)
    C = np.stack([roads[int(c[0])]["c"] for c in cars])
    Ee = np.stack([roads[int(c[0])]["e"] for c in cars])
    Qq = np.stack([roads[int(c[0])]["q"] for c in cars])
    TH = np.array([roads[int(c[0])]["th"] for c in cars])
    Z = np.array([roads[int(c[0])]["z"] for c in cars])

    def place(t):
        P_ = C + Ee * (Dh[t] * U[t])[:, None] + Qq * Xh[t][:, None]
        for i, ob in enumerate(objs):
            ob.location = (P_[i, 0], P_[i, 1], Z[i])
            ob.rotation_euler = (0, 0, TH[i] + (0 if Dh[t, i] > 0 else math.pi))
    os.makedirs(a.out, exist_ok=True)

    # camera: from above, tilted by up to 20 degrees, drifting and turning slowly
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    bpy.context.collection.objects.link(cam)
    sc.camera = cam
    cam.data.lens = float(rng.uniform(22, 26))
    cam.data.clip_end = 3000
    h = float(rng.uniform(240, 270))
    tilt = float(rng.uniform(0, math.radians(20)))
    az = float(rng.uniform(0, 2 * math.pi))
    yaw0 = heading + math.pi / 2 + float(rng.uniform(-.2, .2))  # the highway runs along the image width
    target0 = rng.uniform(-15, 15, 2)
    drift = rng.uniform(-.5, .5, 2)
    yaw_rate = float(rng.uniform(-.004, .004))

    bpy.context.view_layer.use_pass_object_index = True
    sc.use_nodes = True
    nt = sc.node_tree
    nt.nodes.clear()
    rl = nt.nodes.new("CompositorNodeRLayers")
    comp = nt.nodes.new("CompositorNodeComposite")
    nt.links.new(rl.outputs["Image"], comp.inputs[0])
    fo = nt.nodes.new("CompositorNodeOutputFile")
    fo.base_path = os.path.join(a.out, "idx")
    fo.format.file_format = "OPEN_EXR"
    fo.format.color_depth = "32"
    fo.format.color_mode = "RGB"
    fo.file_slots[0].path = "idx_"
    nt.links.new(rl.outputs["IndexOB"], fo.inputs[0])
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.compression = 15
    sc.render.use_persistent_data = True
    import json
    json.dump(dict(weather=weather, seed=a.seed, n_vehicles=N, roads=[dict(z=r["z"], lanes=2 * r["n"]) for r in roads],
                   road=[int(c[0]) for c in cars], model=[MODELS[int(c[5])] for c in cars]), open(os.path.join(a.out, "scene.json"), "w"))

    if a.check:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from mose1k_render import check_loop
        a.scene = "interchange"
        return check_loop(a, sc, objs, place)
    only = [int(x) for x in a.only.split(",")] if a.only else range(a.frames)
    for t in only:
        if os.path.exists(os.path.join(a.out, "rgb", f"{t:05d}.png")) and os.path.exists(os.path.join(a.out, "idx", f"{t:05d}.npy")):
            continue  # resume an interrupted job
        place(t)
        tg = target0 + drift * t * a.dt
        off = h * math.tan(tilt)
        cam.location = (tg[0] + off * math.cos(az), tg[1] + off * math.sin(az), h)
        d = Vector((tg[0], tg[1], 0)) - cam.location
        up = Vector((math.cos(yaw0 + yaw_rate * t * a.dt + math.pi / 2), math.sin(yaw0 + yaw_rate * t * a.dt + math.pi / 2), 0))
        zc = -d.normalized()
        xc = up.cross(zc).normalized()
        yc = zc.cross(xc)
        from mathutils import Matrix
        cam.rotation_euler = Matrix((xc, yc, zc)).transposed().to_euler()
        sc.frame_set(t)
        sc.render.filepath = os.path.join(a.out, "rgb", f"{t:05d}.png")
        bpy.ops.render.render(write_still=True)
        f = os.path.join(a.out, "idx", f"idx_{t:04d}.exr")  # object index -> uint16 array, top row first
        im = bpy.data.images.load(f)
        px = np.empty(im.size[0] * im.size[1] * im.channels, np.float32)
        im.pixels.foreach_get(px)
        np.save(os.path.join(a.out, "idx", f"{t:05d}.npy"), np.rint(px.reshape(im.size[1], im.size[0], im.channels)[::-1, :, 0]).astype(np.uint16))
        bpy.data.images.remove(im)
        os.remove(f)
    print("MOSE1K_DONE", N, weather)


if __name__ == "__main__" and "mose1k_blender_traffic" in sys.argv[sys.argv.index("-P") + 1]:
    main()
