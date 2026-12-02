"""
3D Gym Character - rigged anatomy mannequin (incline dumbbell press)
=====================================================================

Procedurally builds a stylised white anatomy mannequin, rigs it, and poses it
on an adjustable incline bench doing a dumbbell press. The worked muscles
(pecs, front delts, triceps) are highlighted with an orange/blue heat-map, in
the style of a fitness-app exercise illustration.

Built to be animated:
  * The body is sculpted in a neutral A-pose (the armature rest pose), so the
    same character can be posed for any gym movement.
  * Clean, symmetric all-quad topology (QuadriFlow) + Subdivision modifier.
  * Armature "Rig" with named, consistently rolled deform bones
    (hips, spine, chest, neck, head, shoulder/upper_arm/forearm/hand .L/.R,
    thigh/shin/foot .L/.R) and automatic distance-based skin weights.
  * Bone local axes: Y along the bone, Z points to the front of the body in
    rest pose, so elbow/knee flexion is a rotation around local X.
  * Dumbbells are parented to the hand bones, shoes to the foot bones.
  * A 48-frame looping incline-press animation is keyed (frame 1 = bottom,
    frame 25 = top). Press Space in Blender to play it.

Usage
  Inside Blender:  Scripting workspace -> open this file -> Run Script
  Command line:    blender --background --python gym_character.py -- --save --render
  (pip "bpy"):     python gym_character.py --save --render

  --save            write gym_character.blend next to this script
  --render          render renders/incline_press_<view>_f<frame>.png (Cycles)
  --fbx             export gym_character.fbx (mesh + rig + animation)
  --view NAME       hero | front | side | chest | rest | restback | hand
  --frame N         frame to render (default 1)
  --samples N       Cycles samples (default 96)
  --res WxH         resolution (default 1600x1300)
  --no-pose         leave the character in its A-pose rest pose
  --fast            skip QuadriFlow retopology (quick previews)
"""

import math
import os
import sys

import bpy
import bmesh
import numpy as np
from mathutils import Matrix, Vector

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
FAST = "--fast" in argv            # skip QuadriFlow (quick previews)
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

# --------------------------------------------------------------------------
# Math helpers
# --------------------------------------------------------------------------
V = Vector
X, Y, Z = V((1, 0, 0)), V((0, 1, 0)), V((0, 0, 1))


def frame(u, hint):
    """Right-handed orthonormal frame (u, v, w): u along `u`, w towards `hint`."""
    u = u.normalized()
    w = (hint - hint.dot(u) * u).normalized()
    return u, w.cross(u), w


def frame_mat(u, hint):
    return Matrix(frame(u, hint)).transposed()   # columns = axes


def axes_mat(a, b, c):
    return Matrix((a, b, c)).transposed()


def perp(v, axis):
    axis = axis.normalized()
    return (v - v.dot(axis) * axis).normalized()


def two_bone_ik(root, target, a, b, pole):
    """Elbow/knee position for a 2-segment chain (lengths a, b)."""
    d_vec = target - root
    d = min(d_vec.length, a + b - 1e-4)
    dir_ = d_vec.normalized()
    cos_a = (a * a + d * d - b * b) / (2 * a * d)
    sin_a = math.sqrt(max(0.0, 1 - cos_a * cos_a))
    return root + a * (cos_a * dir_ + sin_a * perp(pole, dir_))


# --------------------------------------------------------------------------
# Scene helpers
# --------------------------------------------------------------------------
def clear_scene():
    if bpy.context.object and bpy.context.object.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    for coll in (bpy.data.objects, bpy.data.meshes, bpy.data.materials,
                 bpy.data.metaballs, bpy.data.armatures, bpy.data.cameras,
                 bpy.data.lights, bpy.data.curves, bpy.data.actions):
        for item in list(coll):
            coll.remove(item)
    for c in list(bpy.data.collections):
        bpy.data.collections.remove(c)


def new_collection(name):
    c = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(c)
    return c


def link(obj, coll):
    for c in obj.users_collection:
        c.objects.unlink(obj)
    coll.objects.link(obj)
    return obj


def set_active(obj):
    for o in bpy.context.scene.objects:
        if o is not None:
            o.select_set(False)
    bpy.context.view_layer.update()
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)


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
# Metaball sculpting
# --------------------------------------------------------------------------
def _surface_factor(stiff, thresh=0.6):
    # Blender ball field = s * (1 - d^2/r^2)^3, surface where field == thresh
    return math.sqrt(1.0 - (thresh / stiff) ** (1.0 / 3.0))


class Sculpt:
    """Metaball primitives specified by their *visible* surface size (metres)."""

    def __init__(self, name, resolution=0.005):
        self.mb = bpy.data.metaballs.new(name + "MB")
        self.mb.resolution = resolution
        self.mb.render_resolution = resolution
        self.mb.threshold = 0.6
        self.obj = bpy.data.objects.new(name + "MB", self.mb)
        bpy.context.scene.collection.objects.link(self.obj)

    def ellipsoid(self, c, axes, semi, s=8.0, neg=False):
        k = _surface_factor(s)
        m = max(semi)
        e = self.mb.elements.new(type='ELLIPSOID')
        e.co, e.radius, e.stiffness = c, m / k, s
        e.size_x, e.size_y, e.size_z = semi[0] / m, semi[1] / m, semi[2] / m
        e.rotation = axes_mat(*axes).to_quaternion()
        e.use_negative = neg
        return e

    def ball(self, c, R, s=8.0, neg=False):
        e = self.mb.elements.new(type='BALL')
        e.co, e.radius, e.stiffness, e.use_negative = c, R / _surface_factor(s), s, neg
        return e

    def capsule(self, a, b, R, s=8.0, neg=False):
        e = self.mb.elements.new(type='CAPSULE')
        d = b - a
        e.co, e.radius, e.stiffness = (a + b) / 2, R / _surface_factor(s), s
        e.size_x = max(d.length / 2, 1e-4)
        e.rotation = X.rotation_difference(d.normalized())
        e.use_negative = neg
        return e

    def limb(self, a, b, r0, r1, s=8.0, n=None):
        """Tapered limb as a chain of short capsules."""
        n = n or max(2, int((b - a).length / 0.05))
        for i in range(n):
            t0, t1 = i / n, (i + 1) / n
            self.capsule(a.lerp(b, t0), a.lerp(b, t1), r0 + (r1 - r0) * (t0 + t1) / 2, s)

    def chain(self, pts, r0, r1, s=9.0):
        n = len(pts) - 1
        for i in range(n):
            self.capsule(pts[i], pts[i + 1], r0 + (r1 - r0) * (i + 0.5) / n, s)

    def to_mesh(self, name):
        dg = bpy.context.evaluated_depsgraph_get()
        me = bpy.data.meshes.new_from_object(self.obj.evaluated_get(dg))
        me.name = name
        bpy.data.objects.remove(self.obj)
        obj = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(obj)
        return obj


def retopo(obj, faces, symmetry=True, voxel=0.004):
    """Metaball mesh -> manifold voxel mesh -> symmetric all-quad topology (QuadriFlow)."""
    set_active(obj)
    obj.data.remesh_voxel_size = voxel          # guarantees a closed manifold input
    obj.data.use_remesh_preserve_volume = True
    bpy.ops.object.voxel_remesh()
    # QuadriFlow rejects edges shorter than 0.1 mm: work at 10x scale.
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.transform(Matrix.Scale(10, 4))
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=2e-4)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(obj.data)
    bm.free()
    res = {'CANCELLED'}
    for sym in ((True, False) if symmetry else (False,)) if not FAST else ():
        res = bpy.ops.object.quadriflow_remesh(
            target_faces=faces, use_mesh_symmetry=sym, use_preserve_sharp=False,
            use_preserve_boundary=False, smooth_normals=False, seed=3)
        if 'FINISHED' in res:
            break
    if 'FINISHED' not in res:
        print("QuadriFlow failed for", obj.name, "- keeping voxel topology")
    obj.data.transform(Matrix.Scale(0.1, 4))
    for p in obj.data.polygons:
        p.use_smooth = True
    print("retopo:", obj.name, len(obj.data.polygons), "faces")
    return obj


# --------------------------------------------------------------------------
# REST skeleton (A-pose).  World: Z up, character faces -Y, its left is +X.
# --------------------------------------------------------------------------
RL, RU, RF = X, Z, -Y                 # rest lateral(left) / up / forward
T_REST = (RL, RU, RF)
PR = V((0.0, 0.0, 0.975))             # pelvis centre in rest pose


def Lr(lat, up, fwd):
    return PR + RL * lat + RU * up + RF * fwd


def Dr(lat, up, fwd):
    return (RL * lat + RU * up + RF * fwd).normalized()


SIDES = (("L", 1), ("R", -1))
LEN = dict(upper_arm=0.28, forearm=0.255, thigh=0.42, shin=0.44, foot=0.17)
HAND_GRIP = 0.075   # wrist -> grip centre (along the hand)

RJ = {
    "pelvis": PR, "root": Lr(0, -0.03, 0), "waist": Lr(0, 0.17, 0),
    "chest": Lr(0, 0.34, 0), "neck": Lr(0, 0.50, -0.015),
    "head_base": Lr(0, 0.62, 0.0), "head": Lr(0, 0.69, 0.025),
    "head_top": Lr(0, 0.80, 0.03),
}
for _sd, _s in SIDES:
    sj = Lr(_s * 0.185, 0.465, -0.015)
    el = sj + Dr(_s * 0.62, -0.78, -0.03) * LEN["upper_arm"]
    wr = el + Dr(_s * 0.50, -0.86, 0.08) * LEN["forearm"]
    hp = Lr(_s * 0.092, -0.025, 0.0)
    kn = hp + Dr(_s * 0.03, -1.0, 0.0) * LEN["thigh"]
    an = kn + Dr(0.0, -1.0, -0.01) * LEN["shin"]
    RJ.update({
        "clav." + _sd: Lr(_s * 0.025, 0.475, 0.02), "shoulder." + _sd: sj,
        "elbow." + _sd: el, "wrist." + _sd: wr,
        "hand_tip." + _sd: wr + (wr - el).normalized() * 0.11,
        "hip." + _sd: hp, "knee." + _sd: kn, "ankle." + _sd: an,
        "toe." + _sd: an + Dr(_s * 0.02, -0.36, 1.0) * LEN["foot"],
    })


def hand_frame(sd, s):
    """(y along hand, t = handle/thumb axis, m = palm normal, grip centre) in rest."""
    w = RJ["wrist." + sd]
    y = (RJ["hand_tip." + sd] - w).normalized()
    t = perp(RF, y)
    m = s * y.cross(t)
    grip = w + y * HAND_GRIP + m * 0.016
    return y, t, m, grip


# --------------------------------------------------------------------------
# Body sculpt (in rest pose)
# --------------------------------------------------------------------------
def sculpt_hand(sc, sd, s):
    y, t, m, G = hand_frame(sd, s)
    E = sc.ellipsoid
    w = RJ["wrist." + sd]
    rf = 0.028                                         # finger wrap radius

    def ring(theta, off):
        th = math.radians(theta)
        return G + t * off + rf * (math.cos(th) * y + math.sin(th) * m)

    knuckle = ring(-55, 0.0)
    E((w + knuckle) / 2 + m * 0.004, frame(knuckle - w, m), (0.052, 0.043, 0.017), 8)  # palm
    E(G - y * 0.03 + m * 0.008 - t * 0.026, (y, t, m), (0.03, 0.015, 0.013), 9)  # hypothenar
    E(G - y * 0.037 + m * 0.01 + t * 0.026, (y, t, m), (0.03, 0.018, 0.016), 9)  # thenar
    sc.limb(w - y * 0.03, w + y * 0.02, 0.027, 0.026, 8, n=2)                   # wrist
    # four fingers curled around the handle (index next to the thumb)
    for off, r, span in ((0.027, 0.0098, 1.0), (0.008, 0.0102, 1.06),
                         (-0.011, 0.0096, 1.0), (-0.028, 0.0084, 0.88)):
        pts = [ring(a, off) for a in (-55, -55 + 75 * span, -55 + 150 * span, -55 + 215 * span)]
        sc.ball(pts[0], r * 1.15, 9)                                  # knuckle
        sc.chain(pts, r, r * 0.85, 9)
    # thumb wraps over the index finger
    sc.chain([G - y * 0.035 + t * 0.034 + m * 0.006,
              G - y * 0.004 + t * 0.043 + m * 0.028,
              G + y * 0.014 + t * 0.03 + m * 0.04,
              G + y * 0.02 + t * 0.012 + m * 0.043], 0.012, 0.0095, 9)


def build_body():
    sc = Sculpt("Body")
    E = sc.ellipsoid
    T = T_REST

    # --- torso core
    E(Lr(0, 0.02, -0.005), T, (0.165, 0.11, 0.105), 6)            # pelvis
    E(Lr(0, 0.16, 0.0), T, (0.135, 0.12, 0.095), 6)               # abdomen
    E(Lr(0, 0.32, -0.01), T, (0.158, 0.15, 0.112), 6)             # rib cage
    E(Lr(0, 0.445, -0.015), T, (0.19, 0.065, 0.095), 6)           # shoulder girdle
    E(Lr(0, 0.0, 0.06), T, (0.09, 0.06, 0.045), 6)                # lower abdomen
    for s in (1, -1):
        pa = frame(RL * s * 0.9 + RU * 0.25, RF)
        E(Lr(s * 0.07, 0.385, 0.072), pa, (0.098, 0.074, 0.034), 7)   # pec major
        E(Lr(s * 0.05, 0.35, 0.07), T, (0.06, 0.04, 0.03), 7)          # pec lower edge
        E(Lr(s * 0.125, 0.40, 0.035), T, (0.045, 0.06, 0.05), 8)       # pec -> armpit
        E(Lr(s * 0.125, 0.29, -0.04), T, (0.055, 0.12, 0.075), 8)      # lats
        E(Lr(s * 0.09, 0.34, -0.085), T, (0.06, 0.09, 0.04), 8)        # mid back / scapula
        for i in range(3):                                            # serratus
            E(Lr(s * 0.128, 0.25 + i * 0.033, 0.035), T, (0.022, 0.013, 0.022), 6)
        E(Lr(s * 0.112, 0.13, 0.03), T, (0.045, 0.085, 0.06), 8)       # obliques
        E(Lr(s * 0.075, 0.495, -0.04), frame(RL * s + RU * 0.6, RF),
          (0.08, 0.035, 0.045), 8)                                    # traps
        E(Lr(s * 0.08, 0.485, 0.045), frame(RL * s, RF), (0.07, 0.012, 0.012), 9)  # clavicle
        E(Lr(s * 0.08, -0.02, -0.06), T, (0.09, 0.09, 0.075), 7)       # glutes
        E(Lr(s * 0.04, 0.12, -0.10), T, (0.03, 0.13, 0.025), 8)        # spinal erectors
        for i in range(3):                                            # six pack
            E(Lr(s * 0.034, 0.085 + i * 0.066, 0.083), T, (0.032, 0.03, 0.014), 6)
    # grooves: linea alba, spine, navel
    sc.capsule(Lr(0, 0.06, 0.108), Lr(0, 0.27, 0.108), 0.006, 3, neg=True)
    sc.capsule(Lr(0, 0.02, -0.118), Lr(0, 0.44, -0.13), 0.009, 3, neg=True)
    sc.ball(Lr(0, 0.035, 0.105), 0.008, 3, neg=True)

    # --- neck & head
    sc.limb(Lr(0, 0.46, -0.02), Lr(0, 0.64, 0.01), 0.058, 0.05, 6)
    for s in (1, -1):  # sternocleidomastoid
        sc.capsule(Lr(s * 0.045, 0.62, 0.0), Lr(s * 0.018, 0.49, 0.04), 0.015, 6)
    E(Lr(0, 0.555, 0.05), T, (0.012, 0.015, 0.01), 9)                # larynx
    H = RJ["head"]
    E(H, T, (0.079, 0.102, 0.093), 6)                                 # cranium
    E(H - RU * 0.055 + RF * 0.025, T, (0.062, 0.05, 0.065), 6)        # jaw
    E(H - RU * 0.10 + RF * 0.055, T, (0.03, 0.022, 0.03), 7)          # chin
    E(H + RF * 0.086 - RU * 0.012, T, (0.011, 0.024, 0.016), 7)       # nose
    E(H + RF * 0.072 + RU * 0.028, T, (0.05, 0.013, 0.014), 6)        # brow
    for s in (1, -1):
        E(H + RL * s * 0.076 - RU * 0.005 - RF * 0.005, T, (0.012, 0.03, 0.02), 9)  # ear
        E(H + RL * s * 0.045 + RF * 0.055 - RU * 0.03, T, (0.022, 0.02, 0.018), 6)  # cheek
        sc.ball(H + RL * s * 0.032 + RF * 0.088 + RU * 0.012, 0.009, 2.5, neg=True)  # eye socket

    # --- arms
    for sd, s in SIDES:
        sj, el, wr = RJ["shoulder." + sd], RJ["elbow." + sd], RJ["wrist." + sd]
        u = (el - sj).normalized()
        ax = frame(u, RF)                      # w = front of the arm (biceps)
        front, out = ax[2], perp(RL * s, u)
        sc.limb(sj, el, 0.047, 0.037, 7)
        E(sj + RL * s * 0.015 + RU * 0.012, frame(u, RF), (0.068, 0.062, 0.066), 7)  # delt cap
        E(sj + RF * 0.042 + RL * s * 0.02 - RU * 0.02, frame(u, RF), (0.065, 0.045, 0.035), 8)  # ant.
        E(sj + RL * s * 0.048 - RU * 0.03, frame(u, out), (0.07, 0.035, 0.04), 8)   # lateral
        E(sj - RF * 0.04 + RL * s * 0.02 - RU * 0.02, frame(u, -RF), (0.06, 0.04, 0.03), 8)  # post.
        E(sj.lerp(el, 0.33) + out * 0.012, ax, (0.07, 0.04, 0.04), 8)      # delt insertion
        E(sj.lerp(el, 0.56) + front * 0.024, ax, (0.085, 0.036, 0.038), 8)  # biceps
        E(sj.lerp(el, 0.75) + front * 0.012 + out * 0.012, ax, (0.06, 0.03, 0.03), 8)  # brachialis
        E(sj.lerp(el, 0.48) - front * 0.025, ax, (0.10, 0.042, 0.04), 8)   # triceps long
        E(sj.lerp(el, 0.45) - front * 0.018 + out * 0.022, ax, (0.08, 0.03, 0.03), 8)  # lateral head
        sc.ball(el - front * 0.01, 0.035, 8)                                 # elbow
        fu = (wr - el).normalized()
        fax = frame(fu, RF)
        fout = perp(RL * s, fu)
        sc.limb(el, wr, 0.037, 0.026, 7)
        E(el.lerp(wr, 0.28) + fax[2] * 0.012 - fout * 0.008, fax, (0.075, 0.035, 0.032), 8)  # flexors
        E(el.lerp(wr, 0.22) + fout * 0.018 + fax[2] * 0.012, fax, (0.075, 0.025, 0.028), 8)  # brachiorad.
        E(el.lerp(wr, 0.3) - fax[2] * 0.012 + fout * 0.01, fax, (0.07, 0.028, 0.026), 8)    # extensors
        sculpt_hand(sc, sd, s)

    # --- legs
    for sd, s in SIDES:
        hp, kn, an, toe = (RJ["hip." + sd], RJ["knee." + sd],
                           RJ["ankle." + sd], RJ["toe." + sd])
        tu = (kn - hp).normalized()
        tax = frame(tu, RF)                     # w = front of thigh
        top, outer = tax[2], perp(RL * s, tu)
        sc.limb(hp, kn, 0.082, 0.05, 6)
        E(hp.lerp(kn, 0.45) + top * 0.04, tax, (0.2, 0.06, 0.05), 7)                # rectus fem.
        E(hp.lerp(kn, 0.5) + outer * 0.04 + top * 0.01, tax, (0.2, 0.05, 0.06), 7)  # vastus lat.
        E(hp.lerp(kn, 0.78) - outer * 0.035 + top * 0.02, tax, (0.08, 0.045, 0.045), 8)  # VMO
        E(hp.lerp(kn, 0.5) - top * 0.035, tax, (0.19, 0.06, 0.05), 7)               # hamstrings
        E(hp.lerp(kn, 0.25) - outer * 0.04, tax, (0.13, 0.05, 0.05), 7)             # adductors
        E(hp.lerp(kn, 0.15) + outer * 0.045 + top * 0.02, tax, (0.07, 0.035, 0.035), 8)  # TFL
        sc.ball(kn + top * 0.012, 0.047, 8)                                         # knee
        E(kn + top * 0.045 - tu * 0.005, tax, (0.03, 0.03, 0.015), 9)              # patella
        su = (an - kn).normalized()
        sax = frame(su, RF)
        sfront, sout = sax[2], perp(RL * s, su)
        sc.limb(kn, an, 0.046, 0.03, 7)
        E(kn.lerp(an, 0.28) - sfront * 0.03 + sout * 0.018, sax, (0.11, 0.035, 0.04), 8)  # gastroc lat
        E(kn.lerp(an, 0.32) - sfront * 0.03 - sout * 0.02, sax, (0.12, 0.04, 0.042), 8)   # gastroc med
        E(kn.lerp(an, 0.55) - sfront * 0.015, sax, (0.14, 0.04, 0.03), 8)           # soleus
        E(kn.lerp(an, 0.3) + sfront * 0.02 + sout * 0.012, sax, (0.12, 0.022, 0.02), 8)  # tibialis
        sc.capsule(kn.lerp(an, 0.75) - sfront * 0.02, an - sfront * 0.03, 0.014, 9)  # achilles
        sc.ball(an, 0.036, 8)
        for o in (0.025, -0.025):                                                    # malleoli
            sc.ball(an + sout * o, 0.016, 9)
        sc.capsule(an + RF * 0.02 - RU * 0.03, toe, 0.03, 8)                         # foot (in shoe)
        sc.ball(an - RF * 0.035 - RU * 0.04, 0.032, 8)                               # heel

    return sc.to_mesh("GymCharacter")


# --------------------------------------------------------------------------
# Muscle heat map (orange = primary target, blue = secondary)
# --------------------------------------------------------------------------
BASE_COL = np.array([0.80, 0.82, 0.85])
BLUE = np.array([0.02, 0.12, 1.0])
ORANGE = np.array([1.0, 0.23, 0.02])


def heat_sources():
    src = []  # (centre, axes, semi-axes, peak)
    for sd, s in SIDES:
        sj, el = RJ["shoulder." + sd], RJ["elbow." + sd]
        ax = frame(el - sj, RF)
        src += [
            (Lr(s * 0.07, 0.395, 0.11), T_REST, (0.11, 0.075, 0.09), 1.0),     # pec core
            (Lr(s * 0.075, 0.37, 0.10), T_REST, (0.13, 0.105, 0.10), 0.45),   # pec edge
            (sj + RF * 0.06 + RL * s * 0.025 - RU * 0.02, T_REST, (0.05, 0.065, 0.05), 1.0),  # front delt
            (sj + RL * s * 0.06 - RU * 0.02, T_REST, (0.06, 0.08, 0.06), 0.4),  # side delt
            (sj.lerp(el, 0.5) - ax[2] * 0.035, ax, (0.13, 0.07, 0.06), 0.38),   # triceps
        ]
    return src


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def vert_co(obj):
    co = np.empty(len(obj.data.vertices) * 3)
    obj.data.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def paint_heat(obj):
    co = vert_co(obj)
    w = np.zeros(len(co))
    for c, axes, semi, peak in heat_sources():
        R = np.array([list(a) for a in axes])
        q2 = ((((co - np.array(c)) @ R.T) / np.array(semi)) ** 2).sum(1)
        w = np.maximum(w, peak * np.exp(-1.4 * q2))
    a = smoothstep(0.06, 0.22, w)[:, None]          # base -> blue
    b = smoothstep(0.40, 0.70, w)[:, None]          # blue -> orange
    col = BASE_COL * (1 - a) + (BLUE * (1 - b) + ORANGE * b) * a
    rgba = np.hstack([col, np.ones((len(co), 1))]).astype(np.float32)
    attr = obj.data.color_attributes.new("Heat", 'FLOAT_COLOR', 'POINT')
    attr.data.foreach_set("color", rgba.ravel())
    obj.data.color_attributes.active_color = attr


# --------------------------------------------------------------------------
# Shorts (cut from the body surface, then inflated)
# --------------------------------------------------------------------------
def shorts_mask(co):
    mask = (co[:, 2] - PR.z < 0.09) & (np.abs(co[:, 0]) < 0.26)
    for sd, s in SIDES:
        hp, kn = np.array(RJ["hip." + sd]), np.array(RJ["knee." + sd])
        d = kn - hp
        t = ((co - hp) @ d) / d.dot(d)
        mask &= ~(((co[:, 0] * s) > 0) & (t > 0.5))
    return mask


def build_shorts(body, mat):
    me = body.data.copy()
    me.name = "Shorts"
    bm = bmesh.new()
    bm.from_mesh(me)
    centers = np.array([f.calc_center_median() for f in bm.faces])
    keep = shorts_mask(centers)
    bmesh.ops.delete(bm, geom=[f for f, k in zip(bm.faces, keep) if not k], context='FACES')
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS')
    for _ in range(3):  # straighten the hem
        bmesh.ops.smooth_vert(bm, verts=[v for v in bm.verts if v.is_boundary], factor=0.5,
                              use_axis_x=True, use_axis_y=True, use_axis_z=True)
    bm.to_mesh(me)
    bm.free()
    for a in list(me.color_attributes):
        me.color_attributes.remove(a)
    me.materials.clear()
    me.materials.append(mat)
    obj = bpy.data.objects.new("Shorts", me)
    bpy.context.scene.collection.objects.link(obj)
    sm = obj.modifiers.new("Drape", 'SMOOTH')         # hide the anatomy underneath
    sm.factor, sm.iterations = 1.0, 25
    d = obj.modifiers.new("Inflate", 'DISPLACE')
    d.strength, d.mid_level = 0.016, 0.0
    so = obj.modifiers.new("Thickness", 'SOLIDIFY')
    so.thickness, so.offset = 0.005, 1
    return obj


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
    for s in (1, -1):
        def at(off):
            return center + axis * s * off
        parts += [
            cylinder("Collar", at(0.075), at(0.095), 0.03, chrome, bevel=0.003),
            cylinder("Hub", at(0.0949), at(0.1785), 0.04, chrome),
            cylinder("PlateA", at(0.095), at(0.128), 0.105, plate, bevel=0.008),
            cylinder("PlateB", at(0.128), at(0.156), 0.088, plate, bevel=0.007),
            cylinder("PlateC", at(0.156), at(0.178), 0.07, plate, bevel=0.006),
            cylinder("Nut", at(0.178), at(0.198), 0.032, chrome, bevel=0.004),
        ]
    return join(parts, name)


def build_shoe(sd, s, mat_upper, mat_sole):
    sc = Sculpt("Shoe" + sd, resolution=0.005)
    an, toe = RJ["ankle." + sd], RJ["toe." + sd]
    fwd = perp(toe - an, RU)
    ax = frame(fwd, RU)
    base = V((an.x, an.y, 0.0))
    sc.ellipsoid(base + RU * 0.062, ax, (0.075, 0.048, 0.052), 6)                 # heel counter
    sc.ellipsoid(base + fwd * 0.11 + RU * 0.045, ax, (0.105, 0.052, 0.04), 6)    # vamp / toe box
    sc.capsule(an, an + RU * 0.035, 0.044, 6)                                   # collar
    sc.ellipsoid(base + fwd * 0.075 + RU * 0.078, ax, (0.07, 0.033, 0.024), 8)   # tongue
    sc.ellipsoid(base - fwd * 0.055 + RU * 0.085, ax, (0.02, 0.025, 0.03), 8)    # pull tab
    upper = sc.to_mesh("ShoeUpper")
    retopo(upper, 2500, voxel=0.004)
    upper.data.materials.append(mat_upper)
    sole = box("Sole", base + fwd * 0.045 + RU * 0.016, (0.30, 0.115, 0.032),
               frame(fwd, RU), 0.014, mat_sole)
    parts = [upper, sole]
    for i in range(4):  # lace ridges
        p = base + fwd * (0.05 + i * 0.022) + RU * (0.098 - i * 0.008)
        parts.append(box("Lace", p, (0.008, 0.05, 0.006), frame(fwd, RU), 0.002, mat_sole, 2))
    shoe = join(parts, "Shoe." + sd)
    for p in shoe.data.polygons:
        p.use_smooth = True
    return shoe


def build_bench(TJ, mats):
    pad, frame_m, rubber = mats
    P, UP, FWD = TJ["P"], TJ["UP"], TJ["FWD"]
    T = (Y, UP, FWD)
    objs = []
    back = 0.118                                   # torso half-depth behind spine
    c = P + UP * 0.47 - FWD * (back + 0.04)
    objs.append(box("BackPad", c, (0.27, 0.88, 0.075), T, 0.03, pad, 6))
    objs.append(box("BackBoard", c - FWD * 0.048, (0.24, 0.84, 0.02), T, 0.004, frame_m))
    sa = (X, Y, Z)
    seat_c = V((0.21, 0, TJ["seat_top"] - 0.04))
    objs.append(box("SeatPad", seat_c, (0.40, 0.30, 0.08), sa, 0.03, pad, 6))
    objs.append(box("SeatBoard", seat_c - Z * 0.05, (0.36, 0.26, 0.02), sa, 0.004, frame_m))
    objs.append(box("Rail", V((0.05, 0, 0.31)), (1.05, 0.07, 0.07), sa, 0.008, frame_m))
    objs.append(box("SeatPost", V((0.21, 0, 0.36)), (0.06, 0.06, 0.12), sa, 0.006, frame_m))
    a, b = V((-0.25, 0, 0.31)), P + UP * 0.55 - FWD * (back + 0.10)
    d = b - a
    objs.append(box("BackStrut", (a + b) / 2, (d.length, 0.06, 0.06), frame(d, Y.cross(d)),
                    0.006, frame_m))
    hb = P + UP * 0.08 - FWD * (back + 0.10)
    objs.append(box("Hinge", (hb + V((hb.x, 0, 0.31))) / 2, (0.08, 0.08, abs(hb.z - 0.31) + 0.06),
                    sa, 0.006, frame_m))
    for x0, x1, nm in ((0.52, 0.6, "Front"), (-0.42, -0.56, "Rear")):
        a, b = V((x0, 0, 0.31)), V((x1, 0, 0.05))
        d = b - a
        objs.append(box(nm + "Leg", (a + b) / 2, (d.length, 0.06, 0.06), frame(d, Y.cross(d)),
                        0.006, frame_m))
        objs.append(box(nm + "Base", V((x1, 0, 0.035)), (0.07, 0.50, 0.06), sa, 0.008, frame_m))
        for s in (1, -1):
            objs.append(box(nm + "Foot", V((x1, s * 0.24, 0.012)), (0.08, 0.06, 0.024),
                            sa, 0.006, rubber))
    for i in range(5):
        objs.append(box("Ladder", V((-0.10 - i * 0.07, 0, 0.35)), (0.025, 0.09, 0.03), sa,
                        0.004, frame_m))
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
# Rig
# --------------------------------------------------------------------------
# name, head, tail, parent, roll-reference (bone Z), flesh radius (weighting)
BONES = [
    ("hips", RJ["root"], RJ["waist"], None, RF, 0.12),
    ("spine", RJ["waist"], RJ["chest"], "hips", RF, 0.12),
    ("chest", RJ["chest"], RJ["neck"], "spine", RF, 0.13),
    ("neck", RJ["neck"], RJ["head_base"], "chest", RF, 0.05),
    ("head", RJ["head_base"], RJ["head_top"], "neck", RF, 0.09),
]
for _sd, _s in SIDES:
    BONES += [
        ("shoulder." + _sd, RJ["clav." + _sd], RJ["shoulder." + _sd], "chest", RF, 0.06),
        ("upper_arm." + _sd, RJ["shoulder." + _sd], RJ["elbow." + _sd], "shoulder." + _sd, RF, 0.045),
        ("forearm." + _sd, RJ["elbow." + _sd], RJ["wrist." + _sd], "upper_arm." + _sd, RF, 0.034),
        ("hand." + _sd, RJ["wrist." + _sd], RJ["hand_tip." + _sd], "forearm." + _sd, RF, 0.03),
        ("thigh." + _sd, RJ["hip." + _sd], RJ["knee." + _sd], "hips", RF, 0.075),
        ("shin." + _sd, RJ["knee." + _sd], RJ["ankle." + _sd], "thigh." + _sd, RF, 0.045),
        ("foot." + _sd, RJ["ankle." + _sd], RJ["toe." + _sd], "shin." + _sd, RU, 0.035),
    ]
BONE = {b[0]: b for b in BONES}


def build_rig():
    arm = bpy.data.armatures.new("Rig")
    arm.display_type = 'OCTAHEDRAL'
    rig = bpy.data.objects.new("Rig", arm)
    bpy.context.scene.collection.objects.link(rig)
    set_active(rig)
    bpy.ops.object.mode_set(mode='EDIT')
    eb = {}
    for name, h, t, parent, ref, _r in BONES:
        b = arm.edit_bones.new(name)
        b.head, b.tail = h, t
        b.align_roll(ref)
        if parent:
            b.parent = eb[parent]
            b.use_connect = (eb[parent].tail - h).length < 1e-5
        eb[name] = b
    bpy.ops.object.mode_set(mode='OBJECT')
    rig.show_in_front = True
    for pb in rig.pose.bones:
        pb.rotation_mode = 'QUATERNION'
    return rig


def seg_dist(p, a, b):
    ab = b - a
    t = np.clip(((p - a) @ ab) / ab.dot(ab), 0, 1)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)


def skin_to_rig(obj, rig, temp=0.016, topk=3, only=None):
    """Distance-to-bone-capsule skin weights (smooth soft-min over the 3 nearest)."""
    co = vert_co(obj)
    bones = [b for b in BONES if only is None or b[0] in only]
    names = [b[0] for b in bones]
    D = np.stack([seg_dist(co, np.array(h), np.array(t)) - r
                  for _, h, t, _, _, r in bones], axis=1)
    for j, nm in enumerate(names):      # keep limbs on their own side
        if nm.endswith(".L"):
            D[co[:, 0] < -0.01, j] += 1.0
        elif nm.endswith(".R"):
            D[co[:, 0] > 0.01, j] += 1.0
    k = min(topk, len(names))
    idx = np.argsort(D, axis=1)[:, :k]
    d = np.take_along_axis(D, idx, axis=1)
    w = np.exp(-(d - d[:, :1]) / temp)
    w /= w.sum(1, keepdims=True)
    groups = {nm: obj.vertex_groups.new(name=nm) for nm in names}
    for kk in range(k):
        for j, nm in enumerate(names):
            sel = np.nonzero((idx[:, kk] == j) & (w[:, kk] > 0.01))[0]
            g = groups[nm]
            for vi, wv in zip(sel.tolist(), w[sel, kk].tolist()):
                g.add([vi], wv, 'REPLACE')
    mod = obj.modifiers.new("Armature", 'ARMATURE')
    mod.object = rig
    mod.use_deform_preserve_volume = True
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
# Posing: incline dumbbell press
# --------------------------------------------------------------------------
INCLINE = math.radians(38)
UP_T = V((-math.cos(INCLINE), 0, math.sin(INCLINE)))   # spine direction on the bench
FWD_T = V((math.sin(INCLINE), 0, math.cos(INCLINE)))   # chest normal
P_T = V((0.03, 0.0, 0.585))                             # pelvis centre on the bench
SEAT_TOP = 0.47


def solve_press(phase):
    """Armature-space bone rotations for press phase 0 = bottom .. 1 = top.

    Returns ({bone: (R 3x3, head)}, {named target points}).
    """
    R0 = frame_mat(UP_T, FWD_T) @ frame_mat(RU, RF).transposed()   # torso rest -> bench
    out = {}

    def place(name, R):
        _, h, t, parent, _, _ = BONE[name]
        if parent is None:
            head = P_T + R0 @ (h - PR)
        else:
            Rp, hp = out[parent]
            head = hp + Rp @ (h - BONE[parent][1])
        out[name] = (R, head)
        return head, head + R @ (t - h)

    def aim(name, target_dir, ref_rest=None, ref_tgt=None, parent_R=None):
        _, h, t, _, _, _ = BONE[name]
        rest_dir = (t - h).normalized()
        if ref_rest is None:          # minimal rotation from the parent's frame (hinge)
            base = parent_R @ rest_dir
            R = base.rotation_difference(target_dir.normalized()).to_matrix() @ parent_R
        else:
            R = frame_mat(target_dir, ref_tgt) @ frame_mat(rest_dir, ref_rest).transposed()
        return place(name, R)

    place("hips", R0)
    place("spine", R0)
    place("chest", R0)
    aim("neck", UP_T + FWD_T * 0.05, parent_R=R0)
    aim("head", UP_T - FWD_T * 0.08, parent_R=out["neck"][0])
    tj = {"P": P_T, "UP": UP_T, "FWD": FWD_T, "seat_top": SEAT_TOP}

    a, b = LEN["upper_arm"], LEN["forearm"] + HAND_GRIP
    for sd, s in SIDES:
        _, sj = place("shoulder." + sd, R0)
        bottom = sj + V((-0.01, s * 0.225, 0.145))
        top = sj + V((0.03, s * 0.04, 0.49))   # dumbbells just apart at lockout
        grip = bottom.lerp(top, phase) + Y * s * 0.04 * math.sin(math.pi * phase)
        pole = (Y * s - Z * 0.6).lerp(Y * s + FWD_T * 0.2, phase)
        el = two_bone_ik(sj, grip, a, b, pole)
        aim("upper_arm." + sd, el - sj, RF, -perp(pole, el - sj))
        aim("forearm." + sd, grip - el, parent_R=out["upper_arm." + sd][0])
        aim("hand." + sd, grip - el, RF, -Y * s)       # thumbs point to the midline
        tj["grip." + sd] = grip

        hip = out["hips"][1] + R0 @ (RJ["hip." + sd] - RJ["root"])
        knee = hip + V((0.40, s * 0.13, -0.075)).normalized() * LEN["thigh"]
        aim("thigh." + sd, knee - hip, RF, Z)
        vert = knee.z - RJ["ankle." + sd].z
        horiz = math.sqrt(max(LEN["shin"] ** 2 - vert ** 2, 0.0))
        ankle = knee + V((0.88, s * 0.47, 0.0)).normalized() * horiz - Z * min(vert, LEN["shin"])
        aim("shin." + sd, ankle - knee, parent_R=out["thigh." + sd][0])
        rest_foot = RJ["toe." + sd] - RJ["ankle." + sd]
        hlen = math.hypot(rest_foot.x, rest_foot.y)
        aim("foot." + sd, V((hlen * 0.97, s * hlen * 0.24, rest_foot.z)), RU, Z)
    return out, tj


def apply_pose(rig, solved, frame_no=None):
    def pose_mat(name, bone):
        R, head = solved[name]
        M = (R @ bone.matrix_local.to_3x3()).to_4x4()
        M.translation = head
        return M

    for pb in rig.pose.bones:
        M = pose_mat(pb.name, pb.bone)
        if pb.parent:
            Mp = pose_mat(pb.parent.name, pb.parent.bone)
            local_rest = pb.parent.bone.matrix_local.inverted() @ pb.bone.matrix_local
            basis = local_rest.inverted() @ Mp.inverted() @ M
        else:
            basis = pb.bone.matrix_local.inverted() @ M
        loc, rot, _ = basis.decompose()
        pb.rotation_quaternion = rot
        pb.location = loc if pb.parent is None else V()
        if frame_no is not None:
            pb.keyframe_insert("rotation_quaternion", frame=frame_no)
            if pb.parent is None:
                pb.keyframe_insert("location", frame=frame_no)


def animate_press(rig, length=48, step=2):
    scene = bpy.context.scene
    for f in range(1, length + 2, step):
        phase = 0.5 - 0.5 * math.cos(2 * math.pi * (f - 1) / length)
        apply_pose(rig, solve_press(phase)[0], frame_no=f)
    if rig.animation_data and rig.animation_data.action:
        rig.animation_data.action.name = "InclinePress"
    scene.frame_start, scene.frame_end = 1, length
    scene.render.fps = 24


# --------------------------------------------------------------------------
# Camera, lights, render settings
# --------------------------------------------------------------------------
def look_at(obj, target):
    obj.rotation_euler = (target - obj.location).to_track_quat('-Z', 'Y').to_euler()


def build_lights_camera(coll):
    def area(name, loc, target, energy, size, color=(1, 1, 1)):
        ld = bpy.data.lights.new(name, 'AREA')
        ld.energy, ld.size, ld.color = energy, size, color
        lo = bpy.data.objects.new(name, ld)
        lo.location = loc
        look_at(lo, target)
        coll.objects.link(lo)

    tgt = V((0.0, 0.0, 0.7))
    area("Key", V((2.2, -1.6, 3.2)), tgt, 420, 2.5)
    area("Fill", V((1.0, 2.6, 1.6)), tgt, 110, 3.0, (0.92, 0.95, 1.0))
    area("Rim", V((-2.2, -0.6, 2.6)), tgt, 260, 1.5)
    area("Top", V((0.0, 0.0, 4.0)), tgt, 120, 4.0)

    cd = bpy.data.cameras.new("Camera")
    cd.lens = 50
    cam = bpy.data.objects.new("Camera", cd)
    views = {
        "hero": (V((2.55, -2.35, 1.95)), V((0.02, 0.0, 0.72))),
        "front": (V((3.0, 0.0, 1.6)), V((-0.1, 0.0, 0.8))),
        "chest": (V((1.5, -0.5, 1.55)), V((-0.2, 0.0, 0.85))),
        "side": (V((0.1, -3.6, 0.9)), V((0.0, 0.0, 0.7))),
        "rest": (V((0.6, -4.2, 1.1)), V((0.0, 0.0, 0.92))),
        "torso": (V((0.35, -1.25, 1.35)), V((0.0, 0.0, 1.25))),
        "legs": (V((0.4, -1.8, 0.6)), V((0.0, 0.0, 0.5))),
        "head": (V((0.25, -0.75, 1.7)), RJ["head"] - V((0, 0, 0.02))),
        "fist": (RJ["wrist.L"] + V((0.25, -0.3, 0.02)), RJ["wrist.L"] + V((0.02, 0, -0.06))),
        "restback": (V((-0.6, 4.2, 1.1)), V((0.0, 0.0, 0.92))),
        "hand": (V((0.75, -0.75, 1.0)), RJ["wrist.L"] + V((0, 0, -0.07))),
    }
    cam.location, t = views.get(CAM_VIEW, views["hero"])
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


# --------------------------------------------------------------------------
# Build everything
# --------------------------------------------------------------------------
def main():
    clear_scene()
    scene = bpy.context.scene
    c_char = new_collection("Character")
    c_props = new_collection("Props")
    c_studio = new_collection("Studio")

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

    # --- character (rest pose)
    body = build_body()
    retopo(body, 60000)
    body.data.materials.append(m_skin)
    paint_heat(body)
    link(body, c_char)
    shorts = link(build_shorts(body, m_shorts), c_char)
    shoes = {sd: link(build_shoe(sd, s, m_shoe, m_sole), c_char) for sd, s in SIDES}

    rig = link(build_rig(), c_char)
    skin_to_rig(body, rig)
    skin_to_rig(shorts, rig, only={"hips", "spine", "thigh.L", "thigh.R"})
    for o in (body, shorts):
        sub = o.modifiers.new("Subdivision", 'SUBSURF')
        sub.levels, sub.render_levels = (0 if o is body else 1), 1
    for sd, s in SIDES:
        parent_to_bone(shoes[sd], rig, "foot." + sd)
        _y, t, _m, grip = hand_frame(sd, s)
        db = link(build_dumbbell("Dumbbell." + sd, grip, t, (m_plate, m_chrome, m_knurl)), c_props)
        parent_to_bone(db, rig, "hand." + sd)

    # --- pose / animate on the bench
    if DO_POSE:
        animate_press(rig)
        scene.frame_set(FRAME)
        link(build_bench(solve_press(0.0)[1], (m_pad, m_frame, m_rubber)), c_props)
    else:
        for o in list(c_props.objects):
            o.hide_render = o.hide_viewport = True

    link(build_studio(m_floor), c_studio)
    build_lights_camera(c_studio)
    print("Body: %d verts, %d faces" % (len(body.data.vertices), len(body.data.polygons)))

    if DO_SAVE:
        path = os.path.join(BASE_DIR, "gym_character.blend")
        bpy.ops.wm.save_as_mainfile(filepath=path, compress=True)
        print("Saved", path)
    if DO_FBX:
        path = os.path.join(BASE_DIR, "gym_character.fbx")
        for o in bpy.context.view_layer.objects:
            o.select_set(o.name in c_char.objects or o.name.startswith("Dumbbell"))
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
