# 3D Gym Character (Blender)

Karakter manekin anatomi bergaya ilustrasi aplikasi fitness: incline dumbbell press dengan otot yang dilatih disorot heat-map oranye/biru (pecs, front delts, triceps).

| Bawah (frame 1) | Atas (frame 25) |
|---|---|
| ![bottom](renders/incline_press_hero_f1.png) | ![top](renders/incline_press_hero_f25.png) |

## File

| File | Isi |
|---|---|
| `gym_character.blend` | Scene siap pakai: karakter + rig + animasi, bench, dumbbell, studio, kamera |
| `gym_character.fbx` | Karakter + rig + animasi untuk Unity / Unreal / engine lain |
| `gym_character.py` | Script generator (semua dibuat secara prosedural, bisa diubah dan dijalankan ulang) |

## Siap dianimasikan

- **Rest pose A-pose:** body di-sculpt dalam posisi berdiri netral. Posisi di bench sepenuhnya hasil pose rig, jadi karakter yang sama bisa dipakai untuk gerakan gym apa pun (squat, deadlift, curl, dll).
- **Topologi quad:** 45k quad simetris (QuadriFlow) + modifier Subdivision. Deform-nya bersih.
- **Rig `Rig`:** 19 deform bone: `hips, spine, chest, neck, head`, lalu `shoulder / upper_arm / forearm / hand` dan `thigh / shin / foot` untuk `.L/.R`.
  - Penamaan `.L/.R` membuat Blender **X-Mirror** dan **Copy/Paste Pose Flipped** langsung bisa dipakai.
  - Bone roll seragam: sumbu Z mengarah ke depan tubuh, jadi tekuk siku/lutut = rotasi pada sumbu X lokal.
  - Skin weight otomatis, dengan Armature modifier *Preserve Volume*.
- **Props:** dumbbell di-parent ke bone `hand`, sepatu ke bone `foot`.
- **Animasi `InclinePress`:** loop 48 frame @24fps. Lintasan tangan dihitung dengan IK, siku keluar ke samping.

## Membuat ulang / mengubah

Di Blender: buka workspace **Scripting**, buka `gym_character.py`, lalu klik **Run Script**.

Dari command line:

```bash
blender --background --python gym_character.py -- --save --fbx --render
```

Flag yang tersedia: `--render`, `--save`, `--fbx`, `--view hero|front|side|chest|rest|head|fist`, `--frame N`, `--samples N`, `--res WxH`, `--no-pose` (tetap di A-pose), `--fast` (lewati retopologi untuk preview cepat).

Parameter yang mudah diubah di script:

- **Proporsi:** `LEN` dan joint di `RJ`
- **Bentuk otot:** `build_body()`, satu baris per otot
- **Otot yang disorot:** `heat_sources()`
- **Gerakan:** `solve_press()`, posisi tangan `bottom` / `top`
