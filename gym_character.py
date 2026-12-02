"""
3D Gym Character - rigged anatomy mannequin (incline dumbbell press)
=====================================================================

Builds an animation-ready, anatomically proportioned gym mannequin in Blender
and poses it doing an incline dumbbell press. The worked muscles (pecs, front
delts, triceps) get an orange/blue heat-map like a fitness-app illustration.

Anatomy
  * Base body: MakeHuman base mesh (CC0, see assets/makehuman/LICENSE.ASSETS.md)
    shaped with MakeHuman targets into a young, lean, muscular male
    (+ pectoral / lat / V-taper / stomach-tone targets).
  * Extra muscle definition is sculpted on top (pec borders, six-pack, serratus,
    deltoid heads, biceps/triceps, forearm, quads, calves) as a displacement
    pass, so the topology stays the clean MakeHuman quad layout.

Rig  (object "Rig")
  * 53 deform bones (game-engine/UE-style names): pelvis, spine_01..03,
    neck_01, head, clavicle/upperarm/lowerarm/hand, thumb/index/middle/ring/
    pinky _01.._03, thigh/calf/foot/ball  (_l / _r).  MakeHuman skin weights.
  * IK controls: ik_hand_l/r + pole_elbow_l/r, ik_foot_l/r + pole_knee_l/r.
    Custom properties on the Rig object switch IK<->FK per limb
    (ik_arm_l, ik_arm_r, ik_leg_l, ik_leg_r).
  * Bone collections: Controls, Torso, Arms, Fingers, Legs, Deform.
  * Animation "InclinePress": 48-frame loop keyed on the IK controls
    (frame 1 = bottom, frame 25 = lockout). Fingers are posed around the handle.

Usage
  Blender:      Scripting workspace -> open this file -> Run Script
  CLI:          blender --background --python gym_character.py -- --save --render
  pip "bpy":    python gym_character.py --save --render

  --save            write gym_character.blend next to this script
  --render          render renders/incline_press_<view>_f<frame>.png (Cycles)
  --fbx             export gym_character.fbx (mesh + rig + baked animation)
  --view NAME       hero | front | side | chest | grip | afront | aside | aback | ahand
  --frame N         frame to render (default 1)
  --samples N       Cycles samples (default 96)
  --res WxH         resolution (default 1600x1300)
  --no-pose         keep the character in its rest pose
"""

import gzip
import json
import math
import os
import sys

import bpy
import bmesh
import numpy as np
from mathutils import Matrix, Quaternion, Vector

# --------------------------------------------------------------------------
# Arguments / paths
# --------------------------------------------------------------------------
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]


def _arg(name, default):
    return argv[argv.index(name) + 1] if name in argv else default


DO_RENDER = "--render" in argv
DO_SAVE = "--save" in argv
DO_FBX = "--fbx" in argv
DO_POSE = "--no-pose" not in argv
SAMPLES = int(_arg("--samples", 96))
RES = [int(v) for v in _arg("--res", "1600x1300").split("x")]
CAM_VIEW = _arg("--view", "hero")
FRAME = int(_arg("--frame", 1))

try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    if not os.path.isdir(BASE_DIR):
        raise NameError
except NameError:
    BASE_DIR = bpy.path.abspath("//") or os.getcwd()
ASSETS = os.path.join(BASE_DIR, "assets", "makehuman")

V = Vector
X, Y, Z = V((1, 0, 0)), V((0, 1, 0)), V((0, 0, 1))
SIDES = (("l", 1), ("r", -1))
SOLE = 0.028          # shoe sole thickness: the bare feet stand this high
DEFINITION = 2.2      # muscle-definition strength multiplier

# --------------------------------------------------------------------------
# Math helpers
# --------------------------------------------------------------------------


def frame(u, hint):
    """Right-handed orthonormal frame (u, v, w): u along `u`, w towards `hint`."""
    u = u.normalized()
    w = (hint - hint.dot(u) * u).normalized()
    return u, w.cross(u), w


def frame_mat(u, hint):
    return Matrix(frame(u, hint)).transposed()


def axes_mat(a, b, c):
    return Matrix((a, b, c)).transposed()


def perp(v, axis):
    axis = axis.normalized()
    return (v - v.dot(axis) * axis).normalized()


def two_bone_ik(root, target, a, b, pole):
    d_vec = target - root
    d = min(d_vec.length, a + b - 1e-4)
    dir_ = d_vec.normalized()
    cos_a = max(-1.0, min(1.0, (a * a + d * d - b * b) / (2 * a * d)))
    return root + a * (cos_a * dir_ + math.sqrt(1 - cos_a * cos_a) * perp(pole, dir_))


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


# --------------------------------------------------------------------------
# Scene helpers
# --------------------------------------------------------------------------
def clear_scene():
    if bpy.context.object and bpy.context.object.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    for coll in (bpy.data.objects, bpy.data.meshes, bpy.data.materials,
                 bpy.data.armatures, bpy.data.cameras, bpy.data.lights,
                 bpy.data.curves, bpy.data.actions):
        for item in list(coll):
            coll.remove(item)
    for c in list(bpy.data.collections):
        bpy.data.collections.remove(c)


def new_collection(name, parent=None):
    c = bpy.data.collections.new(name)
    (parent or bpy.context.scene.collection).children.link(c)
    return c


def link(obj, coll):
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    coll.objects.link(obj)
    return obj


def set_active(obj):
    for o in bpy.context.scene.objects:
        o.select_set(False)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)


def vert_co(obj):
    co = np.empty(len(obj.data.vertices) * 3)
    obj.data.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def set_vert_co(obj, co):
    obj.data.vertices.foreach_set("co", np.asarray(co, dtype=np.float64).ravel())
    obj.data.update()


# --------------------------------------------------------------------------
# Materials
# --------------------------------------------------------------------------
def principled(name, color, rough=0.5, metal=0.0, coat=0.0, sheen=0.0, sss=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    b.inputs["Coat Weight"].default_value = coat
    b.inputs["Sheen Weight"].default_value = sheen
    if sss:
        b.inputs["Subsurface Weight"].default_value = sss
        b.inputs["Subsurface Radius"].default_value = (0.4, 0.3, 0.3)
        b.inputs["Subsurface Scale"].default_value = 0.02
    m.diffuse_color = (*color, 1)
    return m


def skin_material():
    m = principled("Mannequin", (0.80, 0.82, 0.85), rough=0.42, coat=0.15, sss=0.08)
    nt = m.node_tree
    attr = nt.nodes.new("ShaderNodeVertexColor")
    attr.layer_name = "Heat"
    attr.location = (-400, 200)
    nt.links.new(attr.outputs["Color"], nt.nodes["Principled BSDF"].inputs["Base Color"])
    return m


# --------------------------------------------------------------------------
# MakeHuman base mesh
# --------------------------------------------------------------------------
BODY_TARGETS = [
    # macro: young male, max muscle, average weight, ideal proportions
    ("caucasian-male-young", 1 / 3),
    ("african-male-young", 1 / 3),
    ("asian-male-young", 1 / 3),
    ("universal-male-young-maxmuscle-averageweight", 0.9),
    ("universal-male-young-maxmuscle-minweight", 0.1),
    ("male-young-maxmuscle-averageweight-idealproportions", 1.0),
    ("male-young-maxmuscle-averageweight-maxheight", 0.08),
    # torso: full chest, moderate lats / V-taper, natural waist
    ("torso-muscle-pectoral-incr", 0.35),
    ("torso-muscle-dorsi-incr", 0.5),
    ("torso-vshape-incr", 0.35),
    ("measure-hips-circ-decr", 0.15),
    ("stomach-tone-incr", 1.0),
    ("stomach-pregnant-decr", 0.4),
    # neck
    ("measure-neck-circ-incr", 0.15),
    # arms: delts, biceps/triceps, forearms (lean)
    ("l-upperarm-shoulder-muscle-incr", 0.7),
    ("r-upperarm-shoulder-muscle-incr", 0.7),
    ("l-upperarm-muscle-incr", 0.85),
    ("r-upperarm-muscle-incr", 0.85),
    ("measure-upperarm-circ-incr", 0.2),
    ("l-lowerarm-muscle-incr", 0.75),
    ("r-lowerarm-muscle-incr", 0.75),
    ("l-upperarm-fat-decr", 0.6),
    ("r-upperarm-fat-decr", 0.6),
    ("l-lowerarm-fat-decr", 0.5),
    ("r-lowerarm-fat-decr", 0.5),
    # legs: quads, hamstrings, calves (lean)
    ("l-upperleg-muscle-incr", 1.0),
    ("r-upperleg-muscle-incr", 1.0),
    ("measure-thigh-circ-incr", 0.55),
    ("l-lowerleg-muscle-incr", 1.0),
    ("r-lowerleg-muscle-incr", 1.0),
    ("measure-calf-circ-incr", 0.5),
    ("l-upperleg-fat-decr", 0.8),
    ("r-upperleg-fat-decr", 0.8),
    ("l-lowerleg-fat-decr", 0.7),
    ("r-lowerleg-fat-decr", 0.7),
]


class MakeHuman:
    """Loads base.obj, applies targets, converts to Blender metres (Z up, -Y front)."""

    def __init__(self, targets=BODY_TARGETS):
        verts, self.uv, self.groups = [], [], {}
        cur = None
        with open(os.path.join(ASSETS, "base.obj")) as fh:
            for line in fh:
                if line.startswith("v "):
                    verts.append(line.split()[1:4])
                elif line.startswith("vt "):
                    self.uv.append([float(x) for x in line.split()[1:3]])
                elif line.startswith("g "):
                    cur = line.split()[1]
                elif line.startswith("f "):
                    f = [tuple(int(i) - 1 for i in p.split("/")) for p in line.split()[1:]]
                    self.groups.setdefault(cur, []).append(f)
        co = np.array(verts, dtype=np.float64)
        for name, w in targets:
            co += w * self._target(name, len(co))
        self.co = np.stack([co[:, 0], -co[:, 2], co[:, 1]], 1) * 0.1
        body = self.group_verts("body")
        self.co[:, 2] += SOLE - self.co[body, 2].min()

    @staticmethod
    def _target(name, n):
        d = np.zeros((n, 3))
        with gzip.open(os.path.join(ASSETS, "targets", name + ".target.gz"), "rt") as fh:
            for line in fh:
                p = line.split()
                if len(p) == 4 and not line.startswith("#"):
                    d[int(p[0])] += [float(x) for x in p[1:]]
        return d

    def group_verts(self, name):
        return sorted({v for f in self.groups[name] for v, *_ in f})

    def joint(self, name):
        return V(self.co[self.group_verts(name)].mean(0))

    def mesh_object(self, name, groups, face_filter=None):
        faces = [f for g in groups for f in self.groups[g]]
        if face_filter is not None:
            faces = [f for f in faces if face_filter(self.co[[v for v, *_ in f]].mean(0))]
        used = sorted({v for f in faces for v, *_ in f})
        remap = {v: i for i, v in enumerate(used)}
        me = bpy.data.meshes.new(name)
        me.from_pydata(self.co[used].tolist(), [], [[remap[v] for v, *_ in f] for f in faces])
        uvl = me.uv_layers.new(name="UVMap")
        loop_uv = [self.uv[t] for f in faces for _, t in f]
        uvl.data.foreach_set("uv", np.array(loop_uv, dtype=np.float32).ravel())
        for p in me.polygons:
            p.use_smooth = True
        obj = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(obj)
        obj["mh_index"] = used          # original MakeHuman vertex indices
        return obj


# --------------------------------------------------------------------------
# Skeleton (MakeHuman game-engine rig)
# --------------------------------------------------------------------------
def load_rig_spec(mh):
    spec = json.load(open(os.path.join(ASSETS, "rig.game_engine.json")))
    bones = {}

    def pos(p):
        if p["strategy"] == "CUBE":
            return mh.joint(p["cube_name"])
        return V(mh.co[p["vertex_indices"]].mean(0))

    for name, b in spec.items():
        bones[name] = dict(head=pos(b["head"]), tail=pos(b["tail"]), roll=b["roll"],
                           parent=b["parent"] or None, connect=b["use_connect"])
    # order parents first
    order, seen = [], set()

    def visit(n):
        if n in seen:
            return
        p = bones[n]["parent"]
        if p:
            visit(p)
        seen.add(n)
        order.append(n)

    for n in bones:
        visit(n)
    return bones, order


def limb_side(name):
    return name[-1] if name[-2:] in ("_l", "_r") else None


def bone_group(name):
    if any(name.startswith(k) for k in ("thumb", "index", "middle", "ring", "pinky")):
        return "Fingers"
    if any(name.startswith(k) for k in ("clavicle", "upperarm", "lowerarm", "hand")):
        return "Arms"
    if any(name.startswith(k) for k in ("thigh", "calf", "foot", "ball")):
        return "Legs"
    return "Torso"


def make_widgets(coll):
    def mesh_obj(name, verts, edges):
        me = bpy.data.meshes.new(name)
        me.from_pydata(verts, edges, [])
        o = bpy.data.objects.new(name, me)
        coll.objects.link(o)
        return o

    n = 32
    circ = [(math.cos(2 * math.pi * i / n), 0.0, math.sin(2 * math.pi * i / n)) for i in range(n)]
    ring = mesh_obj("WGT_ring", circ, [(i, (i + 1) % n) for i in range(n)])
    sv = []
    se = []
    for ax in range(3):
        base = len(sv)
        for i in range(n):
            a = 2 * math.pi * i / n
            p = [0.0, 0.0, 0.0]
            p[(ax + 1) % 3], p[(ax + 2) % 3] = math.cos(a), math.sin(a)
            sv.append(tuple(p))
            se.append((base + i, base + (i + 1) % n))
    sphere = mesh_obj("WGT_sphere", sv, se)
    b = [(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
         (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]
    cube = mesh_obj("WGT_cube", b, [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
                                     (0, 4), (1, 5), (2, 6), (3, 7)])
    coll.hide_viewport = True
    coll.hide_render = True
    return dict(ring=ring, sphere=sphere, cube=cube)


def build_rig(bones, order, widgets):
    arm = bpy.data.armatures.new("Rig")
    arm.display_type = 'OCTAHEDRAL'
    rig = bpy.data.objects.new("Rig", arm)
    bpy.context.scene.collection.objects.link(rig)
    set_active(rig)
    bpy.ops.object.mode_set(mode='EDIT')
    eb = {}
    for name in order:
        b = bones[name]
        e = arm.edit_bones.new(name)
        e.head, e.tail, e.roll = b["head"], b["tail"], b["roll"]
        if b["parent"]:
            e.parent = eb[b["parent"]]
            e.use_connect = b["connect"]
        e.use_deform = name != "Root"
        eb[name] = e

    # --- IK controls (non-deforming, children of Root)
    def ctrl(name, src=None, head=None, tail=None):
        e = arm.edit_bones.new(name)
        if src:
            e.head, e.tail, e.roll = eb[src].head, eb[src].tail, eb[src].roll
        else:
            e.head, e.tail = head, tail
        e.parent = eb["Root"]
        e.use_deform = False
        return e

    for s, sg in SIDES:
        ctrl("ik_hand_" + s, "hand_" + s)
        el = eb["lowerarm_" + s].head
        ctrl("pole_elbow_" + s, head=el + Y * 0.35, tail=el + Y * 0.40)
        ctrl("ik_foot_" + s, "foot_" + s)
        kn = eb["calf_" + s].head
        ctrl("pole_knee_" + s, head=kn - Y * 0.45, tail=kn - Y * 0.50)
    bpy.ops.object.mode_set(mode='OBJECT')

    # --- bone collections
    colls = {n: arm.collections.new(n) for n in ("Controls", "Torso", "Arms", "Fingers", "Legs")}
    for b in arm.bones:
        if b.name.startswith(("ik_", "pole_")) or b.name == "Root":
            colls["Controls"].assign(b)
        else:
            colls[bone_group(b.name)].assign(b)

    for pb in rig.pose.bones:
        pb.rotation_mode = 'QUATERNION'
        if pb.name.startswith("ik_"):
            pb.custom_shape = widgets["ring"]
            pb.custom_shape_scale_xyz = (1.6, 1.6, 1.6)
            pb.use_custom_shape_bone_size = True
        elif pb.name.startswith("pole_"):
            pb.custom_shape = widgets["sphere"]
            pb.custom_shape_scale_xyz = (0.5, 0.5, 0.5)
            pb.rotation_mode = 'XYZ'
        elif pb.name == "Root":
            pb.custom_shape = widgets["ring"]
            pb.custom_shape_scale_xyz = (0.8, 0.8, 0.8)

    # --- IK constraints with IK/FK switch properties
    def driven_influence(con, prop):
        fc = con.driver_add("influence")
        drv = fc.driver
        drv.type = 'AVERAGE'
        var = drv.variables.new()
        var.name = "ik"
        var.type = 'SINGLE_PROP'
        var.targets[0].id = rig
        var.targets[0].data_path = '["%s"]' % prop

    for s, sg in SIDES:
        for limb, lower, end, ik, pole in (("arm", "lowerarm_", "hand_", "ik_hand_", "pole_elbow_"),
                                            ("leg", "calf_", "foot_", "ik_foot_", "pole_knee_")):
            prop = "ik_%s_%s" % (limb, s)
            rig[prop] = 1.0
            rig.id_properties_ui(prop).update(min=0.0, max=1.0, description="IK (1) / FK (0)")
            c = rig.pose.bones[lower + s].constraints.new('IK')
            c.target, c.subtarget = rig, ik + s
            c.pole_target, c.pole_subtarget = rig, pole + s
            c.chain_count = 2
            driven_influence(c, prop)
            c2 = rig.pose.bones[end + s].constraints.new('COPY_ROTATION')
            c2.target, c2.subtarget = rig, ik + s
            driven_influence(c2, prop)
            c.pole_angle = solve_pole_angle(rig, lower + s, c)
    rig.show_in_front = True
    return rig


def solve_pole_angle(rig, bone, con):
    """Pole angle that keeps the chain in its rest pose."""
    pb = rig.pose.bones[bone]
    rest_tail = rig.data.bones[bone].tail_local.copy()
    rest_mid = rig.data.bones[bone].head_local.copy()

    def err(a):
        con.pole_angle = a
        bpy.context.view_layer.update()
        return (pb.head - rest_mid).length + (pb.tail - rest_tail).length

    best = min((err(math.radians(d)), math.radians(d)) for d in range(-180, 180, 5))[1]
    for step in (2.0, 0.5, 0.1):
        cand = [best + math.radians(step * k) for k in range(-3, 4)]
        best = min((err(a), a) for a in cand)[1]
    con.pole_angle = best
    return best


def assign_weights(obj, rig):
    w = json.load(open(os.path.join(ASSETS, "weights.game_engine.json")))["weights"]
    index = {mh: i for i, mh in enumerate(obj["mh_index"])}
    for bone, pairs in w.items():
        sel = [(index[v], wt) for v, wt in pairs if v in index]
        if not sel:
            continue
        g = obj.vertex_groups.get(bone) or obj.vertex_groups.new(name=bone)
        for vi, wt in sel:
            g.add([vi], wt, 'REPLACE')
    del obj["mh_index"]
    add_armature(obj, rig)


def add_armature(obj, rig):
    mod = obj.modifiers.new("Armature", 'ARMATURE')
    mod.object = rig
    obj.modifiers.move(len(obj.modifiers) - 1, 0)
    obj.parent = rig


def parent_to_bone(obj, rig, bone):
    mw = obj.matrix_world.copy()
    obj.parent = rig
    obj.parent_type = 'BONE'
    obj.parent_bone = bone
    bpy.context.view_layer.update()
    obj.matrix_world = mw


# --------------------------------------------------------------------------
# Landmarks + muscle definition sculpt
# --------------------------------------------------------------------------
class Landmarks:
    def __init__(self, bones, co):
        self.b = bones
        self.co = co
        self.pelvis = bones["pelvis"]["head"]
        self.neck = bones["neck_01"]["head"]
        sh = bones["upperarm_l"]["head"]
        self.z_sh = sh.z                                    # shoulder joint height
        self.z_nip = sh.z - 0.165                           # nipple line
        self.z_navel = self.pelvis.z + 0.105
        self.z_xiph = self.z_nip - 0.06                     # bottom of sternum

    def head(self, n):
        return self.b[n]["head"]

    def tail(self, n):
        return self.b[n]["tail"]

    def surf(self, x, z, side=-1, r=0.012):
        """Body surface point at lateral x / height z on the front (-1) or back (+1)."""
        c = self.co
        m = (np.abs(c[:, 0] - x) < r) & (np.abs(c[:, 2] - z) < r) & (np.abs(c[:, 1]) < 0.3)
        ys = c[m, 1]
        y = ys.min() if side < 0 else ys.max()
        return V((x, y, z))

    def limb_surf(self, bone, t, direction):
        """Surface point around a limb bone at fraction t, in `direction` from the axis."""
        a, b = self.head(bone), self.tail(bone)
        p = a.lerp(b, t)
        u = (b - a).normalized()
        d = perp(direction, u)
        rel = self.co - np.array(p)
        along = rel @ np.array(u)
        m = np.abs(along) < 0.012
        side = rel[m] - along[m, None] * np.array(u)
        dist = np.linalg.norm(side, axis=1)
        score = (side @ np.array(d)) / np.maximum(dist, 1e-6)
        ok = (score > 0.97) & (dist < 0.16)
        if not ok.any():
            return p + d * 0.05
        return p + d * float(dist[ok].max())


def sculpt_definition(obj, lm):
    """Displace vertices along their normals: bumps (+) and grooves (-) in metres."""
    co = vert_co(obj)
    nrm = np.empty(len(co) * 3)
    obj.data.vertices.foreach_get("normal", nrm)
    nrm = nrm.reshape(-1, 3)
    disp = np.zeros(len(co))

    def bump(c, axes, semi, amp):
        R = np.array([list(a) for a in axes])
        q2 = ((((co - np.array(c)) @ R.T) / np.array(semi)) ** 2).sum(1)
        return amp * np.exp(-q2)

    def groove(a, b, width, amp, depth=0.03):
        a, b = np.array(a), np.array(b)
        ab = b - a
        t = np.clip(((co - a) @ ab) / ab.dot(ab), 0, 1)
        d = np.linalg.norm(co - (a + t[:, None] * ab), axis=1)
        return amp * np.exp(-(d / width) ** 2) * (d < depth)

    T = (X, Z, -Y)
    S = lm.surf
    for s, sg in SIDES:
        x = lambda v: sg * v  # noqa: E731
        # --- chest
        disp += bump(S(x(0.085), lm.z_nip + 0.035), T, (0.075, 0.055, 0.03), 0.003)      # pec mass
        disp += groove(S(x(0.025), lm.z_nip - 0.035), S(x(0.105), lm.z_nip - 0.045), 0.010, -0.004)
        disp += groove(S(x(0.105), lm.z_nip - 0.045), S(x(0.155), lm.z_nip + 0.005), 0.010, -0.0035)
        disp += groove(S(x(0.13), lm.z_sh - 0.02), S(x(0.155), lm.z_nip + 0.02), 0.010, -0.003)  # delto-pec
        disp += groove(S(x(0.03), lm.z_sh + 0.025), S(x(0.13), lm.z_sh + 0.02), 0.008, -0.0025)   # clavicle edge
        # --- abs (rectus columns, semilunar line, obliques, serratus)
        for i, zc in enumerate(np.linspace(lm.z_xiph - 0.035, lm.z_navel + 0.01, 3)):
            disp += bump(S(x(0.036), zc), T, (0.028, 0.026, 0.02), 0.0035)
        disp += bump(S(x(0.036), lm.z_navel - 0.05), T, (0.03, 0.04, 0.02), 0.002)
        disp += groove(S(x(0.075), lm.z_xiph + 0.01), S(x(0.07), lm.z_navel - 0.08), 0.009, -0.003)
        disp += bump(S(x(0.11), lm.z_navel + 0.02), T, (0.03, 0.07, 0.03), 0.003)          # obliques
        for i in range(3):
            disp += bump(S(x(0.118 + 0.006 * i), lm.z_nip - 0.03 - 0.03 * i), T,
                         (0.014, 0.01, 0.02), 0.0022)                                     # serratus
        disp += groove(S(x(0.09), lm.z_navel - 0.06), S(x(0.035), lm.z_navel - 0.15), 0.012, -0.003)  # iliac
        # --- back: lats edge, spine erectors
        disp += bump(S(x(0.06), lm.z_navel + 0.05, +1), T, (0.03, 0.1, 0.02), 0.003)
        # --- shoulder / arm
        up, lo = "upperarm_" + s, "lowerarm_" + s
        ua, fa = lm.head(up), lm.head(lo)
        u = (fa - ua).normalized()
        front = perp(-Y, u)
        outer = perp(X * sg, u)
        ax = frame(u, front)
        disp += bump(lm.limb_surf(up, 0.05, front), ax, (0.06, 0.04, 0.04), 0.004)        # front delt
        disp += bump(lm.limb_surf(up, 0.12, outer), ax, (0.07, 0.045, 0.04), 0.005)       # side delt
        disp += bump(lm.limb_surf(up, 0.08, Y), ax, (0.06, 0.04, 0.04), 0.003)            # rear delt
        disp += groove(lm.limb_surf(up, 0.32, front + outer * 0.6),
                       lm.limb_surf(up, 0.45, outer), 0.009, -0.003)                       # delt insertion
        disp += bump(lm.limb_surf(up, 0.6, front), ax, (0.075, 0.03, 0.03), 0.005)       # biceps
        disp += bump(lm.limb_surf(up, 0.5, -front), ax, (0.09, 0.035, 0.03), 0.004)      # triceps
        disp += groove(lm.limb_surf(up, 0.35, outer), lm.limb_surf(up, 0.85, outer + front * 0.3),
                       0.008, -0.003)                                                      # biceps / triceps
        f_front = perp(-Y, (lm.tail(lo) - fa))
        f_out = perp(X * sg, (lm.tail(lo) - fa))
        fax = frame(lm.tail(lo) - fa, f_front)
        disp += bump(lm.limb_surf(lo, 0.25, f_out + f_front), fax, (0.07, 0.025, 0.025), 0.004)  # brachiorad.
        disp += bump(lm.limb_surf(lo, 0.3, -f_out + f_front), fax, (0.07, 0.025, 0.025), 0.003)  # flexors
        # --- legs
        th, ca = "thigh_" + s, "calf_" + s
        tu = (lm.tail(th) - lm.head(th)).normalized()
        tf, to = perp(-Y, tu), perp(X * sg, tu)
        tax = frame(tu, tf)
        disp += bump(lm.limb_surf(th, 0.5, tf), tax, (0.17, 0.045, 0.04), 0.007)           # rectus femoris
        disp += bump(lm.limb_surf(th, 0.55, to + tf * 0.3), tax, (0.16, 0.05, 0.045), 0.009)  # vastus lateralis
        disp += bump(lm.limb_surf(th, 0.82, -to + tf * 0.8), tax, (0.075, 0.045, 0.04), 0.011)  # teardrop (VMO)
        disp += bump(lm.limb_surf(th, 0.35, -to), tax, (0.12, 0.045, 0.04), 0.005)          # adductors
        disp += bump(lm.limb_surf(th, 0.5, -tf + to * 0.5), tax, (0.15, 0.04, 0.04), 0.007)  # biceps femoris
        disp += bump(lm.limb_surf(th, 0.5, -tf - to * 0.5), tax, (0.15, 0.04, 0.04), 0.006)  # semitendinosus
        disp += groove(lm.limb_surf(th, 0.25, to + tf * 0.6), lm.limb_surf(th, 0.8, to + tf * 0.9),
                       0.009, -0.0045)                                                     # rectus / vastus lat.
        disp += groove(lm.limb_surf(th, 0.1, -to + tf * 0.4), lm.limb_surf(th, 0.75, -to + tf * 0.8),
                       0.009, -0.0035)                                                     # sartorius line
        disp += groove(lm.limb_surf(th, 0.3, -tf), lm.limb_surf(th, 0.85, -tf), 0.008, -0.003)  # hamstring split
        cu = (lm.tail(ca) - lm.head(ca)).normalized()
        cb, co_ = perp(Y, cu), perp(X * sg, cu)
        cax = frame(cu, cb)
        disp += bump(lm.limb_surf(ca, 0.27, cb + co_ * 0.6), cax, (0.085, 0.035, 0.035), 0.009)  # gastroc lat
        disp += bump(lm.limb_surf(ca, 0.3, cb - co_ * 0.6), cax, (0.095, 0.038, 0.035), 0.011)   # gastroc med
        disp += groove(lm.limb_surf(ca, 0.12, cb), lm.limb_surf(ca, 0.42, cb), 0.007, -0.003)    # gastroc split
        disp += bump(lm.limb_surf(ca, 0.55, cb), cax, (0.09, 0.04, 0.03), 0.004)                 # soleus
        disp += bump(lm.limb_surf(ca, 0.3, -cb + co_ * 0.5), cax, (0.11, 0.022, 0.022), 0.005)   # tibialis
    # midline
    disp += groove(S(0, lm.z_nip + 0.07), S(0, lm.z_xiph), 0.012, -0.003)                # sternum
    disp += groove(S(0, lm.z_xiph), S(0, lm.z_navel - 0.02), 0.008, -0.0035)              # linea alba
    for zc in np.linspace(lm.z_xiph - 0.035, lm.z_navel + 0.01, 3)[:-1] + 0.034:
        disp += groove(S(-0.06, zc), S(0.06, zc - 0.006), 0.007, -0.0028)                 # tendinous lines
    disp += groove(S(0, lm.z_navel - 0.06, +1), S(0, lm.z_sh - 0.05, +1), 0.012, -0.004)  # spine

    # keep hands / face / feet untouched
    disp *= DEFINITION * smoothstep(0.10, 0.16, co[:, 2]) * (np.abs(co[:, 0]) < 0.55)
    set_vert_co(obj, co + nrm * disp[:, None])


# --------------------------------------------------------------------------
# Heat map
# --------------------------------------------------------------------------
BASE_COL = np.array([0.70, 0.72, 0.76])
BLUE = np.array([0.02, 0.12, 1.0])
ORANGE = np.array([1.0, 0.23, 0.02])


def paint_heat(obj, lm):
    co = vert_co(obj)
    T = (X, Z, -Y)
    src = []
    for s, sg in SIDES:
        up = "upperarm_" + s
        u = (lm.tail(up) - lm.head(up)).normalized()
        ax = frame(u, perp(-Y, u))
        front, outer = perp(-Y, u), perp(X * sg, u)
        src += [
            (lm.surf(sg * 0.07, lm.z_nip + 0.05), T, (0.085, 0.05, 0.09), 1.0),       # upper pec (incline)
            (lm.surf(sg * 0.08, lm.z_nip + 0.025), T, (0.13, 0.085, 0.10), 0.45),      # whole pec
            (lm.limb_surf(up, 0.08, front), T, (0.05, 0.06, 0.05), 1.0),                # front delt
            (lm.limb_surf(up, 0.15, outer), T, (0.06, 0.08, 0.06), 0.42),               # side delt
            (lm.limb_surf(up, 0.5, -front), ax, (0.12, 0.06, 0.06), 0.38),              # triceps
        ]
    w = np.zeros(len(co))
    for c, axes, semi, peak in src:
        R = np.array([list(a) for a in axes])
        q2 = ((((co - np.array(c)) @ R.T) / np.array(semi)) ** 2).sum(1)
        w = np.maximum(w, peak * np.exp(-1.2 * q2 ** 1.6))       # flat-topped falloff
    w *= np.abs(co[:, 0]) < 0.5
    a = smoothstep(0.05, 0.28, w)[:, None]
    b = smoothstep(0.32, 0.88, w)[:, None]
    col = BASE_COL * (1 - a) + (BLUE * (1 - b) + ORANGE * b) * a
    rgba = np.hstack([col, np.ones((len(co), 1))]).astype(np.float32)
    attr = obj.data.color_attributes.new("Heat", 'FLOAT_COLOR', 'POINT')
    attr.data.foreach_set("color", rgba.ravel())
    obj.data.color_attributes.active_color = attr


# --------------------------------------------------------------------------
# Hard-surface helpers
# --------------------------------------------------------------------------
def box(name, center, size, axes, bevel, mat, segments=4):
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    m = axes_mat(*axes).to_4x4()
    m.translation = center
    obj.matrix_world = m @ Matrix.Diagonal((*size, 1))
    if bevel:
        bv = obj.modifiers.new("Bevel", 'BEVEL')
        bv.width, bv.segments, bv.limit_method = bevel, segments, 'NONE'
    for p in me.polygons:
        p.use_smooth = True
    me.materials.append(mat)
    return obj


def cylinder(name, a, b, r, mat, verts=48, bevel=0.0):
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=verts, radius1=1, radius2=1, depth=1)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    d = b - a
    m = Z.rotation_difference(d.normalized()).to_matrix().to_4x4()
    m.translation = (a + b) / 2
    obj.matrix_world = m @ Matrix.Diagonal((r, r, d.length, 1))
    if bevel:
        bv = obj.modifiers.new("Bevel", 'BEVEL')
        bv.width, bv.segments, bv.limit_method = bevel, 3, 'ANGLE'
    for p in me.polygons:
        p.use_smooth = len(p.vertices) == 4
    me.materials.append(mat)
    return obj


def join(objs, name):
    """Bake modifiers + transforms of `objs` into one new mesh object."""
    dg = bpy.context.evaluated_depsgraph_get()
    bm = bmesh.new()
    mats = []
    for o in objs:
        me = bpy.data.meshes.new_from_object(o.evaluated_get(dg))
        me.transform(o.matrix_world)
        for p in me.polygons:
            m = me.materials[p.material_index] if me.materials else None
            if m not in mats:
                mats.append(m)
            p.material_index = mats.index(m)
        bm.from_mesh(me)
        bpy.data.meshes.remove(me)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for m in mats:
        me.materials.append(m)
    for o in objs:
        old = o.data
        bpy.data.objects.remove(o)
        if old.users == 0:
            bpy.data.meshes.remove(old)
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def build_dumbbell(name, center, axis, mats):
    plate, chrome, knurl = mats
    axis = axis.normalized()
    parts = [cylinder("Handle", center - axis * 0.075, center + axis * 0.075, 0.0165, knurl)]
    for sg in (1, -1):
        def at(off):
            return center + axis * sg * off
        parts += [
            cylinder("Collar", at(0.075), at(0.095), 0.03, chrome, bevel=0.003),
            cylinder("Hub", at(0.0949), at(0.1785), 0.04, chrome),
            cylinder("PlateA", at(0.095), at(0.128), 0.105, plate, bevel=0.008),
            cylinder("PlateB", at(0.128), at(0.156), 0.088, plate, bevel=0.007),
            cylinder("PlateC", at(0.156), at(0.178), 0.07, plate, bevel=0.006),
            cylinder("Nut", at(0.178), at(0.198), 0.032, chrome, bevel=0.004),
        ]
    return join(parts, name)


# --------------------------------------------------------------------------
# Clothing: shorts + shoes from the MakeHuman tights helper
# --------------------------------------------------------------------------
def build_shorts(mh, bones, rig, mat):
    pel = bones["pelvis"]["head"]
    legs = [(np.array(bones["thigh_" + s]["head"]), np.array(bones["thigh_" + s]["tail"]), sg)
            for s, sg in SIDES]

    def keep(c):
        if c[2] > pel.z + 0.075 or abs(c[0]) > 0.3:
            return False
        for h, k, sg in legs:
            d = k - h
            if c[0] * sg > 0 and ((c - h) @ d) / d.dot(d) > 0.42:
                return False
        return True

    obj = mh.mesh_object("Shorts", ["helper-tights"], keep)
    straighten_hems(obj, pel.z + 0.06, legs)
    obj.data.materials.append(mat)
    assign_weights(obj, rig)
    d = obj.modifiers.new("Loose", 'DISPLACE')
    d.strength, d.mid_level = 0.013, 0.0
    sub = obj.modifiers.new("Subdivision", 'SUBSURF')
    sub.levels = sub.render_levels = 2
    so = obj.modifiers.new("Thickness", 'SOLIDIFY')
    so.thickness, so.offset = 0.004, 1
    return obj


def straighten_hems(obj, waist_z, legs):
    """Snap the jagged cut edges onto clean planes (waistband, leg openings)."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    for v in bm.verts:
        if not v.is_boundary:
            continue
        c = np.array(v.co)
        if c[2] > waist_z - 0.03:
            v.co.z = waist_z + 0.012
            continue
        for h, k, sg in legs:
            if c[0] * sg > 0:
                d = k - h
                t = ((c - h) @ d) / d.dot(d)
                v.co = V(c + (0.40 - t) * d)
    bm.to_mesh(obj.data)
    bm.free()


def build_shoes(mh, bones, rig, mat_upper, mat_sole):
    shoes = []
    for s, sg in SIDES:
        an = bones["foot_" + s]["head"]
        obj = mh.mesh_object("Shoe_" + s, ["helper-tights"],
                             lambda c: c[2] < an.z + 0.035 and c[0] * sg > 0.02)
        obj.data.materials.append(mat_upper)
        assign_weights(obj, rig)
        d = obj.modifiers.new("Loose", 'DISPLACE')
        d.strength, d.mid_level = 0.006, 0.0
        sub = obj.modifiers.new("Subdivision", 'SUBSURF')
        sub.levels = sub.render_levels = 2
        so = obj.modifiers.new("Thickness", 'SOLIDIFY')
        so.thickness, so.offset = 0.004, 1
        # sole, following the foot direction
        co = vert_co(obj)
        toe = bones["ball_" + s]["tail"]
        fwd = perp(toe - an, Z)
        lat = Z.cross(fwd)
        along = (co - np.array(an)) @ np.array(fwd)
        side = (co - np.array(an)) @ np.array(lat)
        L0, L1 = along.min() - 0.012, along.max() + 0.012
        W = (side.max() - side.min()) + 0.022
        c = an + fwd * ((L0 + L1) / 2) + lat * ((side.max() + side.min()) / 2)
        c.z = SOLE / 2 + 0.002
        sole = box("Sole_" + s, c, (L1 - L0, W, SOLE + 0.004), frame(fwd, Z), 0.012, mat_sole)
        parent_to_bone(sole, rig, "foot_" + s)
        shoes += [obj, sole]
    return shoes


# --------------------------------------------------------------------------
# Props: bench + studio
# --------------------------------------------------------------------------
def build_bench(fit, mats):
    pad, frame_m, rubber = mats
    P, UP, FWD = fit["P"], fit["UP"], fit["FWD"]
    T = (Y, UP, FWD)
    objs = []
    c = P + UP * 0.46 - FWD * (fit["back"] + 0.0375)
    objs.append(box("BackPad", c, (0.28, 0.88, 0.075), T, 0.03, pad, 6))
    objs.append(box("BackBoard", c - FWD * 0.048, (0.25, 0.84, 0.02), T, 0.004, frame_m))
    sa = (X, Y, Z)
    st = fit["seat_top"]
    seat_c = V((P.x + 0.17, 0, st - 0.04))
    objs.append(box("SeatPad", seat_c, (0.42, 0.30, 0.08), sa, 0.03, pad, 6))
    objs.append(box("SeatBoard", seat_c - Z * 0.05, (0.38, 0.26, 0.02), sa, 0.004, frame_m))
    rail_z = 0.31
    objs.append(box("Rail", V((P.x + 0.02, 0, rail_z)), (1.10, 0.07, 0.07), sa, 0.008, frame_m))
    post_h = seat_c.z - 0.06 - rail_z
    objs.append(box("SeatPost", V((seat_c.x, 0, rail_z + post_h / 2)), (0.06, 0.06, post_h + 0.03),
                    sa, 0.006, frame_m))
    a, b = V((P.x - 0.28, 0, rail_z)), c - FWD * 0.06 + UP * 0.08
    d = b - a
    objs.append(box("BackStrut", (a + b) / 2, (d.length, 0.06, 0.06), frame(d, Y.cross(d)), 0.006, frame_m))
    hb = P - FWD * (fit["back"] + 0.08) + UP * 0.02
    objs.append(box("Hinge", V((hb.x, 0, (hb.z + rail_z) / 2)), (0.08, 0.08, abs(hb.z - rail_z) + 0.05),
                    sa, 0.006, frame_m))
    for x0, x1, nm in ((P.x + 0.5, P.x + 0.58, "Front"), (P.x - 0.45, P.x - 0.59, "Rear")):
        a, b = V((x0, 0, rail_z)), V((x1, 0, 0.05))
        d = b - a
        objs.append(box(nm + "Leg", (a + b) / 2, (d.length, 0.06, 0.06), frame(d, Y.cross(d)), 0.006, frame_m))
        objs.append(box(nm + "Base", V((x1, 0, 0.035)), (0.07, 0.50, 0.06), sa, 0.008, frame_m))
        for sg in (1, -1):
            objs.append(box(nm + "Foot", V((x1, sg * 0.24, 0.012)), (0.08, 0.06, 0.024), sa, 0.006, rubber))
    for i in range(5):
        objs.append(box("Ladder", V((P.x - 0.13 - i * 0.07, 0, rail_z + 0.04)), (0.025, 0.09, 0.03),
                        sa, 0.004, frame_m))
    return join(objs, "Bench")


def build_studio(mat):
    me = bpy.data.meshes.new("Cyclorama")
    bm = bmesh.new()
    W, D, H, R = 14.0, 7.0, 6.0, 1.6
    prof = [V((4.0 - i * (D - 1.0) / 19, 0, 0)) for i in range(20)]
    cx = prof[-1].x - 0.05
    for i in range(1, 17):
        t = (i / 16) * math.pi / 2
        prof.append(V((cx - R * math.sin(t), 0, R - R * math.cos(t))))
    prof.append(V((cx - R, 0, H)))
    rows = [[bm.verts.new(p + Y * y) for p in prof] for y in np.linspace(-W / 2, W / 2, 24)]
    for r0, r1 in zip(rows[:-1], rows[1:]):
        for i in range(len(prof) - 1):
            bm.faces.new((r0[i], r0[i + 1], r1[i + 1], r1[i]))
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    me.materials.append(mat)
    obj = bpy.data.objects.new("Cyclorama", me)
    bpy.context.scene.collection.objects.link(obj)
    obj.rotation_euler = (0, 0, math.radians(-140))
    obj.location = (0.4, 0.3, 0)
    return obj


# --------------------------------------------------------------------------
# Hand / grip
# --------------------------------------------------------------------------
FINGERS = ("index", "middle", "ring", "pinky")


def hand_frame(rig, s):
    """Rest-pose hand frame: (dir, across = thumb side, palm normal, grip centre)."""
    B = rig.data.bones
    wrist = B["hand_" + s].head_local
    knuck = [B[f + "_01_" + s].head_local for f in FINGERS]
    mid = sum(knuck, V()) / 4
    d = (mid - wrist).normalized()
    across = perp(knuck[0] - knuck[3], d)
    palm = d.cross(across)
    thumb = B["thumb_02_" + s].head_local
    if (thumb - mid).dot(palm) < 0:
        palm = -palm
    grip = mid + palm * 0.024 - d * 0.022
    return d, across, palm, grip


def solve_curl(rig, s, f, grip, d, palm, wrap=0.026):
    """Per-joint curl angles (deg) so a finger wraps a handle at `grip` (2-D search)."""
    B = rig.data.bones
    names = ["%s_%02d_%s" % (f, i, s) for i in (1, 2, 3)]

    def p2(p):
        r = p - grip
        return np.array([r.dot(-d), r.dot(palm)])

    base = p2(B[names[0]].head_local)
    vecs = [p2(B[n].tail_local) - p2(B[n].head_local) for n in names]

    def rot(v, a):
        c, sn = math.cos(a), math.sin(a)
        return np.array([v[0] * c + v[1] * sn, -v[0] * sn + v[1] * c])

    best = None
    grid = np.radians(np.arange(0, 112, 3))
    for a1 in grid:
        t1 = base + rot(vecs[0], a1)
        r1 = np.linalg.norm(t1)
        e1 = (r1 - wrap) ** 2 + (50 * (wrap - 0.004 - r1)) ** 2 * (r1 < wrap - 0.004)
        if best and e1 > best[0]:
            continue
        for a2 in grid:
            t2 = t1 + rot(vecs[1], a1 + a2)
            r2 = np.linalg.norm(t2)
            e2 = e1 + (r2 - wrap) ** 2 + (50 * (wrap - 0.004 - r2)) ** 2 * (r2 < wrap - 0.004)
            if best and e2 > best[0]:
                continue
            for a3 in grid[:25]:
                t3 = t2 + rot(vecs[2], a1 + a2 + a3)
                r3 = np.linalg.norm(t3)
                e = e2 + (r3 - wrap) ** 2 + (50 * (wrap - 0.004 - r3)) ** 2 * (r3 < wrap - 0.004)
                if best is None or e < best[0]:
                    best = (e, a1, a2, a3)
    return [math.degrees(a) for a in best[1:]]


def pose_grip(rig, s, frame_no=None):
    d, across, palm, grip = hand_frame(rig, s)
    B = rig.data.bones
    for f in FINGERS:
        for i, ang in enumerate(solve_curl(rig, s, f, grip, d, palm)):
            name = "%s_%02d_%s" % (f, i + 1, s)
            bone = B[name]
            u = (bone.tail_local - bone.head_local).normalized()
            axis = u.cross(perp(palm, u))           # rotates the bone towards the palm
            local = bone.matrix_local.to_3x3().inverted() @ axis
            pb = rig.pose.bones[name]
            pb.rotation_quaternion = Quaternion(local.normalized(), math.radians(ang))
            if frame_no is not None:
                pb.keyframe_insert("rotation_quaternion", frame=frame_no)
    # thumb: wraps over the index/middle fingers on the palm side
    names = ["thumb_%02d_%s" % (i, s) for i in (1, 2, 3)]
    for name, q in zip(names, solve_thumb(rig, s, d, across, palm, grip)):
        M = B[name].matrix_local.to_3x3()
        pb = rig.pose.bones[name]
        pb.rotation_quaternion = (M.inverted() @ q.to_matrix() @ M).to_quaternion()
        if frame_no is not None:
            pb.keyframe_insert("rotation_quaternion", frame=frame_no)


def solve_thumb(rig, s, d, across, palm, grip):
    B = rig.data.bones
    names = ["thumb_%02d_%s" % (i, s) for i in (1, 2, 3)]
    h1 = B[names[0]].head_local
    vec = [B[n].tail_local - B[n].head_local for n in names]
    u = [v.normalized() for v in vec]
    curl = [ui.cross(perp(palm, ui)).normalized() for ui in u]
    swing = u[0].cross(perp(-across, u[0])).normalized()
    t3_goal = grip + palm * 0.042 + d * 0.004 + across * 0.014
    t2_goal = grip + palm * 0.034 + across * 0.036 - d * 0.012

    def radial(p):
        r = p - grip
        return (r - r.dot(across) * across).length

    best = None
    rng = lambda a, b, st: [math.radians(x) for x in range(a, b + 1, st)]  # noqa: E731
    for sw in rng(-30, 70, 5):
        qs = Quaternion(swing, sw)
        for c1 in rng(-30, 60, 5):
            R1 = Quaternion(qs @ curl[0], c1) @ qs
            t1 = h1 + R1 @ vec[0]
            for c2 in rng(0, 70, 5):
                R2 = R1 @ Quaternion(curl[1], c2)
                t2 = t1 + R2 @ vec[1]
                e2 = 0.5 * (t2 - t2_goal).length_squared
                for c3 in rng(0, 70, 5):
                    R3 = R2 @ Quaternion(curl[2], c3)
                    t3 = t2 + R3 @ vec[2]
                    e = e2 + (t3 - t3_goal).length_squared
                    for p in (t1, t2, t3, (t2 + t3) / 2):
                        if radial(p) < 0.03:
                            e += (0.03 - radial(p)) ** 2 * 40
                    if best is None or e < best[0]:
                        best = (e, sw, c1, c2, c3)
    _, sw, c1, c2, c3 = best
    qs = Quaternion(swing, sw)
    q1 = Quaternion(qs @ curl[0], c1) @ qs
    return [q1, Quaternion(curl[1], c2), Quaternion(curl[2], c3)]


# --------------------------------------------------------------------------
# Incline press pose (driven through the controls)
# --------------------------------------------------------------------------
INCLINE = math.radians(38)
UP_T = V((-math.cos(INCLINE), 0, math.sin(INCLINE)))   # spine direction on the bench
FWD_T = V((math.sin(INCLINE), 0, math.cos(INCLINE)))   # chest normal
R_TORSO = frame_mat(UP_T, FWD_T) @ frame_mat(Z, -Y).transposed()   # rest -> bench rotation
PELVIS_T = V((0.05, 0.0, 0.60))


def set_pose_matrix(rig, name, M, key=None):
    pb = rig.pose.bones[name]
    pb.matrix = M
    bpy.context.view_layer.update()
    if key is not None:
        pb.keyframe_insert("location", frame=key)
        if pb.rotation_mode == 'QUATERNION':
            pb.keyframe_insert("rotation_quaternion", frame=key)


def rest_mat(rig, name):
    return rig.data.bones[name].matrix_local.copy()


def rotated(rig, name, R, head):
    M = (R @ rest_mat(rig, name).to_3x3()).to_4x4()
    M.translation = head
    return M


def posed_point(p_rest, origin_rest=None):
    """Map a rest-pose torso point onto the bench pose (rigid torso)."""
    return PELVIS_T + R_TORSO @ (p_rest - origin_rest)


def pose_static(rig, key=1):
    B = rig.data.bones
    pel = B["pelvis"].head_local
    set_pose_matrix(rig, "pelvis", rotated(rig, "pelvis", R_TORSO, PELVIS_T), key)
    # chin slightly up, resting the head on the pad
    for n, ang in (("neck_01", 4), ("head", 4)):
        pb = rig.pose.bones[n]
        pb.rotation_quaternion = Quaternion(V((1, 0, 0)), math.radians(ang))
        pb.keyframe_insert("rotation_quaternion", frame=key)
    bpy.context.view_layer.update()
    # legs: feet flat on the floor, knees out
    for s, sg in SIDES:
        hip = posed_point(B["thigh_" + s].head_local, pel)
        an_rest = B["foot_" + s].head_local
        Lt = B["thigh_" + s].length
        Lc = B["calf_" + s].length
        h = hip.z - an_rest.z
        horiz = math.sqrt(max((Lt + Lc) ** 2 * 0.86 ** 2 - h * h, 0.04))
        ankle = hip + V((0.88, sg * 0.47, 0)).normalized() * horiz
        ankle.z = an_rest.z
        yaw = Matrix.Rotation(sg * math.radians(18), 3, 'Z') @ Matrix.Rotation(math.radians(90), 3, 'Z')
        set_pose_matrix(rig, "ik_foot_" + s, rotated(rig, "ik_foot_" + s, yaw, ankle), key)
        knee = two_bone_ik(hip, ankle, Lt, Lc, Z + X * 0.5 + Y * sg * 0.5)
        pole_dir = (knee - (hip + ankle) / 2).normalized()
        M = Matrix.Translation(knee + pole_dir * 0.45)
        set_pose_matrix(rig, "pole_knee_" + s, M, key)
        pose_grip(rig, s, key)


def pose_arms(rig, phase, key=None):
    """phase 0 = dumbbells at the chest, 1 = lockout."""
    B = rig.data.bones
    pel = B["pelvis"].head_local
    grips = {}
    for s, sg in SIDES:
        sh = posed_point(B["upperarm_" + s].head_local, pel)
        bottom = sh + V((-0.01, sg * 0.20, 0.155))
        top = sh + V((0.03, sg * 0.085, 0.48))
        grip = bottom.lerp(top, phase) + Y * sg * 0.035 * math.sin(math.pi * phase)
        pole = (Y * sg - Z * 0.6).lerp(Y * sg + FWD_T * 0.2, phase)
        d, across, palm, grip_r = hand_frame(rig, s)
        wrist_r = B["hand_" + s].head_local
        La, Lf = B["upperarm_" + s].length, B["lowerarm_" + s].length
        # hand orientation: knuckles up along the forearm, thumbs to the midline,
        # palm facing the feet; solve wrist / elbow consistently
        fdir = Z.copy()
        for _ in range(4):
            Rh = frame_mat(fdir, -Y * sg) @ frame_mat(d, across).transposed()
            wrist = grip - Rh @ (grip_r - wrist_r)
            elbow = two_bone_ik(sh, wrist, La, Lf, pole)
            fdir = (wrist - elbow).normalized()
        set_pose_matrix(rig, "ik_hand_" + s, rotated(rig, "ik_hand_" + s, Rh, wrist), key)
        pd = (elbow - (sh + wrist) / 2).normalized()
        set_pose_matrix(rig, "pole_elbow_" + s, Matrix.Translation(elbow + pd * 0.4), key)
        grips[s] = (grip, Rh @ across)
    return grips


def animate_press(rig, length=48, step=2):
    pose_static(rig, key=1)
    for f in range(1, length + 2, step):
        phase = 0.5 - 0.5 * math.cos(2 * math.pi * (f - 1) / length)
        pose_arms(rig, phase, key=f)
    act = rig.animation_data.action
    act.name = "InclinePress"
    sc = bpy.context.scene
    sc.frame_start, sc.frame_end = 1, length
    sc.render.fps = 24


def fit_bench(body):
    """Measure the posed body so the seat and back pad touch it."""
    dg = bpy.context.evaluated_depsgraph_get()
    ev = body.evaluated_get(dg)
    me = ev.to_mesh()
    co = np.array([body.matrix_world @ v.co for v in me.vertices])
    ev.to_mesh_clear()
    P = np.array(PELVIS_T)
    rel = co - P
    h = rel @ np.array(UP_T)
    f = rel @ np.array(FWD_T)
    seat = co[(np.abs(co[:, 1]) < 0.16) & (co[:, 0] > P[0] - 0.12) & (co[:, 0] < P[0] + 0.25)
              & (co[:, 2] < P[2])][:, 2].min()
    back = -f[(np.abs(co[:, 1]) < 0.12) & (h > 0.12) & (h < 0.5)].min()
    return dict(P=PELVIS_T, UP=UP_T, FWD=FWD_T, seat_top=float(seat) + 0.004, back=float(back) - 0.004)


# --------------------------------------------------------------------------
# Camera, lights, render
# --------------------------------------------------------------------------
def look_at(obj, target):
    obj.rotation_euler = (target - obj.location).to_track_quat('-Z', 'Y').to_euler()


def build_lights_camera(coll, lm, rig=None):
    def area(name, loc, target, energy, size, color=(1, 1, 1)):
        ld = bpy.data.lights.new(name, 'AREA')
        ld.energy, ld.size, ld.color = energy, size, color
        lo = bpy.data.objects.new(name, ld)
        lo.location = loc
        lo.visible_camera = False
        look_at(lo, target)
        coll.objects.link(lo)

    tgt = V((0.0, 0.0, 0.7))
    area("Key", V((2.2, -1.6, 3.2)), tgt, 300, 2.0)
    area("Fill", V((1.0, 2.6, 1.6)), tgt, 110, 3.0, (0.92, 0.95, 1.0))
    area("Rim", V((-2.2, -0.6, 2.6)), tgt, 260, 1.5)
    area("Top", V((0.0, 0.0, 4.0)), tgt, 70, 4.0)
    if CAM_VIEW.startswith("a"):          # raking light for the rest-pose anatomy views
        area("RestFront", V((1.6, -3.0, 2.6)), V((0, 0, 1)), 450, 1.5)

    cd = bpy.data.cameras.new("Camera")
    cd.lens = 50
    cam = bpy.data.objects.new("Camera", cd)
    hl = lm.head("hand_l")
    views = {
        "hero": (V((2.55, -2.35, 1.95)), V((0.02, 0.0, 0.72)), 50),
        "front": (V((3.0, 0.0, 1.6)), V((-0.1, 0.0, 0.8)), 50),
        "chest": (V((1.5, -0.5, 1.55)), V((-0.2, 0.0, 0.85)), 50),
        "side": (V((0.1, -3.6, 0.9)), V((0.0, 0.0, 0.7)), 50),
        "grip": (V((0.75, -0.95, 1.55)), V((-0.15, 0.26, 1.12)), 70),
        "afront": (V((0.0, -4.5, 0.95)), V((0.0, 0.0, 0.92)), 85),
        "aside": (V((4.5, 0.0, 0.95)), V((0.0, 0.0, 0.92)), 85),
        "aback": (V((0.0, 4.5, 0.95)), V((0.0, 0.0, 0.92)), 85),
        "atorso": (V((0.4, -1.6, 1.35)), V((0.0, 0.0, 1.25)), 70),
        "ahand": (hl + V((0.25, -0.45, 0.05)), hl + V((0.03, -0.03, -0.06)), 60),
    }
    if rig is not None and DO_POSE:
        for s, off in (("l", V((0.30, 0.30, 0.10))), ("r", V((0.30, -0.30, 0.10)))):
            h = rig.matrix_world @ rig.pose.bones["hand_" + s].tail
            views["grip" + s] = (h + off, h + V((0, 0, -0.02)), 50)
            views["grip%sb" % s] = (h + V((-0.25, off.y, 0.25)), h, 50)
    cam.location, t, cd.lens = views.get(CAM_VIEW, views["hero"])
    look_at(cam, t)
    coll.objects.link(cam)
    bpy.context.scene.camera = cam

    world = bpy.data.worlds.get("World") or bpy.data.worlds.new("World")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.78, 0.82, 0.88, 1)
    bg.inputs["Strength"].default_value = 0.35


def setup_render(path):
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.samples = SAMPLES
    sc.cycles.use_denoising = True
    sc.render.resolution_x, sc.render.resolution_y = RES
    sc.render.resolution_percentage = 100
    sc.render.filepath = path
    sc.render.image_settings.file_format = 'PNG'
    sc.view_settings.view_transform = 'AgX'
    sc.view_settings.look = 'AgX - Medium High Contrast'
    sc.view_settings.exposure = -0.35


# --------------------------------------------------------------------------
# Build everything
# --------------------------------------------------------------------------
def main():
    clear_scene()
    scene = bpy.context.scene
    c_char = new_collection("Character")
    c_props = new_collection("Props")
    c_studio = new_collection("Studio")
    c_wgt = new_collection("Widgets")

    m_skin = skin_material()
    m_shorts = principled("Shorts", (0.012, 0.012, 0.014), rough=0.75, sheen=0.4)
    m_shoe = principled("ShoeUpper", (0.85, 0.86, 0.88), rough=0.6, sheen=0.2)
    m_sole = principled("ShoeSole", (0.92, 0.92, 0.93), rough=0.5)
    m_pad = principled("BenchPad", (0.012, 0.012, 0.014), rough=0.38, coat=0.2)
    m_frame = principled("BenchFrame", (0.03, 0.03, 0.035), rough=0.35, metal=0.6)
    m_rubber = principled("Rubber", (0.01, 0.01, 0.01), rough=0.8)
    m_plate = principled("PlateRubber", (0.015, 0.015, 0.017), rough=0.45, coat=0.1)
    m_chrome = principled("Chrome", (0.85, 0.86, 0.88), rough=0.12, metal=1.0)
    m_knurl = principled("Knurl", (0.7, 0.7, 0.72), rough=0.35, metal=1.0)
    m_floor = principled("Backdrop", (0.66, 0.72, 0.80), rough=0.85)

    # --- body + skeleton (rest pose)
    mh = MakeHuman()
    bones, order = load_rig_spec(mh)
    widgets = make_widgets(c_wgt)
    rig = link(build_rig(bones, order, widgets), c_char)

    body = link(mh.mesh_object("GymCharacter", ["body"]), c_char)
    body.data.materials.append(m_skin)
    assign_weights(body, rig)
    # one subdivision level baked in (weights + UVs are interpolated) for muscle detail
    sub = body.modifiers.new("Bake", 'SUBSURF')
    sub.levels = 1
    body.modifiers.move(1, 0)
    set_active(body)
    bpy.ops.object.modifier_apply(modifier="Bake")
    lm = Landmarks(bones, vert_co(body))
    sculpt_definition(body, lm)
    paint_heat(body, lm)
    sub = body.modifiers.new("Subdivision", 'SUBSURF')
    sub.levels, sub.render_levels = 0, 1
    body.modifiers["Armature"].use_deform_preserve_volume = True

    eyes = link(mh.mesh_object("Eyes", ["helper-l-eye", "helper-r-eye"]), c_char)
    eyes.data.materials.append(m_skin)
    assign_weights(eyes, rig)
    eyes.modifiers.new("Subdivision", 'SUBSURF').levels = 2
    link(build_shorts(mh, bones, rig, m_shorts), c_char)
    for o in build_shoes(mh, bones, rig, m_shoe, m_sole):
        link(o, c_char)

    # --- dumbbells in the (rest) hands
    for s, sg in SIDES:
        d, across, palm, grip = hand_frame(rig, s)
        db = link(build_dumbbell("Dumbbell_" + s, grip, across, (m_plate, m_chrome, m_knurl)), c_props)
        parent_to_bone(db, rig, "hand_" + s)

    if DO_POSE:
        animate_press(rig)
        scene.frame_set(1)
        link(build_bench(fit_bench(body), (m_pad, m_frame, m_rubber)), c_props)
        scene.frame_set(FRAME)
    else:
        for o in c_props.objects:
            o.hide_render = o.hide_viewport = True

    if not CAM_VIEW.startswith("a"):
        link(build_studio(m_floor), c_studio)
    build_lights_camera(c_studio, lm, rig)
    print("Body: %d verts, %d faces, %d bones" % (len(body.data.vertices), len(body.data.polygons),
                                                   len(rig.data.bones)))

    if DO_SAVE:
        path = os.path.join(BASE_DIR, "gym_character.blend")
        bpy.ops.wm.save_as_mainfile(filepath=path, compress=True)
        print("Saved", path)
    if DO_FBX:
        path = os.path.join(BASE_DIR, "gym_character.fbx")
        for o in bpy.context.scene.objects:
            o.select_set(o.name in c_char.objects or o.name.startswith(("Dumbbell", "Sole")))
        bpy.ops.export_scene.fbx(filepath=path, use_selection=True, bake_anim=True,
                                 add_leaf_bones=False, mesh_smooth_type='FACE',
                                 apply_scale_options='FBX_SCALE_ALL')
        print("Exported", path)
    if DO_RENDER:
        out = os.path.join(BASE_DIR, "renders", f"incline_press_{CAM_VIEW}_f{FRAME}.png")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        setup_render(out)
        bpy.ops.render.render(write_still=True)
        print("Rendered", out)


main()
