# 3D Gym Character (Blender)

Karakter manekin anatomi bergaya ilustrasi aplikasi fitness: incline dumbbell press dengan otot yang dilatih disorot heat-map oranye/biru (pecs, front delts, triceps).

| Bawah (frame 1) | Atas (frame 25) |
|---|---|
| ![bottom](renders/incline_press_hero_f1.png) | ![top](renders/incline_press_hero_f25.png) |
| ![chest](renders/incline_press_chest_f1.png) | ![rest](renders/incline_press_afront_f1.png) |

## File

| File | Isi |
|---|---|
| `gym_character.blend` | Scene siap pakai: karakter, rig IK, animasi, bench, dumbbell, studio, kamera |
| `gym_character.fbx` | Karakter, rig dan animasi (baked) untuk Unity, Unreal atau Mixamo |
| `gym_character.py` | Script generator. Semua dibuat ulang dari aset di `assets/makehuman` |
| `assets/makehuman/` | Base mesh, target bentuk tubuh, rig dan skin weight MakeHuman (CC0) |

## Anatomi

- **Base mesh:** MakeHuman (CC0) dengan proporsi manusia yang benar. Tangan punya lima jari lengkap dengan ruas dan kuku, kaki punya jari kaki, dan topologinya quad bersih.
- **Bentuk tubuh:** pria muda **berotot tapi proporsional**, seperti model fitness, bukan bodybuilder kartun. Dibentuk dengan target MakeHuman:
  - macro: male, max muscle, berat rata-rata, ideal proportions
  - torso: dada atletis (tidak berlebihan), lats dan V-taper moderat, pinggang natural, perut kencang
  - lengan: deltoid, biceps/triceps dan forearm diperbesar, lemak dikurangi
  - kaki: quads (sweep dan teardrop VMO), hamstring dan betis berotot, lemak dikurangi
- **Proporsi** (diukur dari mesh, dalam satuan tinggi kepala): tinggi 1,79 m (7,7 kepala), lebar deltoid sekitar 2,75 kepala, pinggang sekitar 1,2 kepala, leher lebih kecil dari kepala.
- **Definisi otot:** di-sculpt di atasnya lewat script, meliputi:
  - batas bawah dada, garis delto-pectoral dan klavikula
  - six-pack (linea alba dan tendinous lines), serratus, obliques dan V-line
  - tiga kepala deltoid, biceps/triceps dan brachioradialis
  - quads (teardrop VMO, garis sartorius) dan gastrocnemius
  - alur tulang belakang

## Rig

- **61 bone.** 53 di antaranya bone deform bergaya game engine/UE:
  - torso: `pelvis`, `spine_01..03`, `neck_01`, `head`
  - lengan: `clavicle`, `upperarm`, `lowerarm`, `hand`
  - jari: `thumb`, `index`, `middle`, `ring`, `pinky`, masing-masing `_01..03`
  - kaki: `thigh`, `calf`, `foot`, `ball`
  - semuanya punya versi `_l` dan `_r`
- **Kontrol IK:**
  - `ik_hand_l/r` dengan `pole_elbow_l/r`
  - `ik_foot_l/r` dengan `pole_knee_l/r`
  - Pole angle sudah dikalibrasi supaya rest pose tidak bergeser.
- **IK/FK switch:** custom property `ik_arm_l`, `ik_arm_r`, `ik_leg_l`, `ik_leg_r` di objek **Rig** (panel Object Properties, Custom Properties). Nilai 1 berarti IK, 0 berarti FK.
- **Bone collections:** Controls, Torso, Arms, Fingers, Legs. Kontrol memakai custom shape (ring dan sphere).
- **Skin weight:** dari MakeHuman, plus Preserve Volume.
- **Grip:** genggaman dumbbell dipose dengan tulang jari. Sudut tiap ruas dihitung supaya jari melingkari handle tanpa menembus.
- **Animasi `InclinePress`:** loop 48 frame @24fps, di-key pada kontrol IK. Frame 1 posisi bawah, frame 25 lockout.

## Membuat ulang

Di Blender: buka workspace **Scripting**, buka `gym_character.py`, lalu klik **Run Script**.

Dari command line:

```bash
blender --background --python gym_character.py -- --save --fbx --render
```

Flag yang tersedia: `--render`, `--save`, `--fbx`, `--view hero|front|side|chest|gripl|afront|aside|aback|atorso|ahand`, `--frame N`, `--samples N`, `--res WxH`, `--no-pose` (rest pose).

Parameter yang mudah diubah di script:

- **Bentuk tubuh:** `BODY_TARGETS`
- **Kekuatan definisi otot:** `DEFINITION`
- **Detail otot:** `sculpt_definition()`
- **Otot yang disorot:** `paint_heat()`
- **Gerakan:** `pose_static()` dan `pose_arms()`

## Lisensi aset

Base mesh, target, rig dan weights berasal dari [MakeHuman / MPFB](https://github.com/makehumancommunity/mpfb2) dan dirilis di bawah **CC0 1.0** (lihat `assets/makehuman/LICENSE.ASSETS.md`).
