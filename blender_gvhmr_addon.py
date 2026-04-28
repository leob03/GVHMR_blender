bl_info = {
    "name": "GVHMR Scene Importer",
    "author": "ComfyUI-MotionCapture",
    "version": (0, 1, 0),
    "blender": (4, 0, 0),
    "location": "View3D > Sidebar > GVHMR",
    "description": "Import GVHMR ComfyUI outputs and export a Maya-friendly scene.",
    "category": "Import-Export",
}

import math
import os
import json
from pathlib import Path

import bpy
from bpy.props import BoolProperty, FloatProperty, IntProperty, PointerProperty, StringProperty
from bpy.types import Operator, Panel, PropertyGroup


TEMP_EXPORT_COLLECTION = "_TEMP_GVHMR_MAYA_EXPORT"


def _print_header(msg):
    print(f"\n=== {msg} ===")


def _is_file(path):
    return bool(path and os.path.isfile(bpy.path.abspath(path)))


def _abspath(path):
    return bpy.path.abspath(path) if path else ""


def _manifest_path_from_bundle(path):
    if not path:
        return ""
    abs_path = Path(_abspath(path))
    return str(abs_path / "manifest.json")


def _resolve_manifest_file(bundle_dir, value):
    if not value:
        return ""
    path = Path(value).expanduser()
    if path.is_absolute():
        return str(path)
    return str((bundle_dir / value).resolve())


def load_bundle_settings(settings):
    manifest_path = _manifest_path_from_bundle(settings.bundle_path)
    if not manifest_path or not os.path.isfile(manifest_path):
        raise FileNotFoundError(f"GVHMR manifest not found: {manifest_path or settings.bundle_path}")

    bundle_dir = Path(manifest_path).parent
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    files = manifest.get("files", {})
    scene = manifest.get("scene", {})

    settings.bundle_path = str(bundle_dir)

    settings.npz_path = _resolve_manifest_file(bundle_dir, files.get("npz", ""))
    settings.camera_npz_path = _resolve_manifest_file(bundle_dir, files.get("camera_npz", ""))
    settings.smpc_bin_path = _resolve_manifest_file(bundle_dir, files.get("smpc_bin", ""))
    settings.fbx_path = _resolve_manifest_file(bundle_dir, files.get("fbx", ""))
    settings.glb_path = _resolve_manifest_file(bundle_dir, files.get("glb", ""))
    settings.bvh_path = _resolve_manifest_file(bundle_dir, files.get("bvh", ""))
    settings.smplx_model_path = _resolve_manifest_file(bundle_dir, files.get("smplx_model", ""))

    if scene.get("fps"):
        settings.fps = int(scene["fps"])
    if scene.get("sensor_width_mm"):
        settings.sensor_width_mm = float(scene["sensor_width_mm"])
    if "flip_camera_y" in scene:
        settings.flip_camera_y = bool(scene["flip_camera_y"])
    if scene.get("camera_name"):
        settings.camera_name = str(scene["camera_name"])

    return manifest_path


def _load_camera_from_smpc_bin(bin_path):
    import struct
    import numpy as np

    with open(bin_path, "rb") as f:
        magic = f.read(4)
        if magic != b"SMPC":
            raise ValueError(f"Not an SMPC file: {bin_path}")
        num_frames = struct.unpack("<I", f.read(4))[0]
        num_verts = struct.unpack("<I", f.read(4))[0]
        num_faces = struct.unpack("<I", f.read(4))[0]
        fps = struct.unpack("<f", f.read(4))[0]
        f.read(64)
        has_camera = struct.unpack("<I", f.read(4))[0]
        img_w = struct.unpack("<I", f.read(4))[0]
        img_h = struct.unpack("<I", f.read(4))[0]
        f.read(num_frames * num_verts * 3 * 4)
        f.read(num_faces * 3 * 4)
        if not has_camera:
            return None, None, None, img_w, img_h, fps
        r = np.frombuffer(f.read(num_frames * 9 * 4), dtype=np.float32).reshape(num_frames, 3, 3).astype(np.float64)
        t = np.frombuffer(f.read(num_frames * 3 * 4), dtype=np.float32).reshape(num_frames, 3).astype(np.float64)
        k = np.frombuffer(f.read(num_frames * 9 * 4), dtype=np.float32).reshape(num_frames, 3, 3).astype(np.float64)
    return r, t, k, img_w, img_h, fps


def _load_camera_data(npz_path, camera_npz_path):
    import numpy as np

    r, t, k, img_w, img_h = None, None, None, 1920, 1080

    def _try_extract(src):
        nonlocal img_w, img_h
        if "R_cam2world" in src and "t_cam2world" in src and "K_fullimg" in src:
            out_r = src["R_cam2world"].astype(np.float64)
            out_t = src["t_cam2world"].astype(np.float64)
            out_k = src["K_fullimg"].astype(np.float64)
        elif "R_w2c" in src and "t_w2c" in src and "K_fullimg" in src:
            r_w2c = src["R_w2c"].astype(np.float64)
            t_w2c = src["t_w2c"].astype(np.float64)
            out_r = r_w2c.transpose(0, 2, 1)
            out_t = -np.einsum("fij,fj->fi", out_r, t_w2c)
            out_k = src["K_fullimg"].astype(np.float64)
            print("  [warning] Using old R_w2c/t_w2c format.")
        else:
            return None, None, None

        if "img_width" in src:
            img_w = int(src["img_width"].flat[0])
        if "img_height" in src:
            img_h = int(src["img_height"].flat[0])
        return out_r, out_t, out_k

    if _is_file(camera_npz_path):
        cam_data = np.load(_abspath(camera_npz_path))
        r, t, k = _try_extract(cam_data)
        if r is not None:
            print(f"  Loaded camera data from: {_abspath(camera_npz_path)}")

    if r is None and _is_file(npz_path):
        main_data = np.load(_abspath(npz_path))
        r, t, k = _try_extract(main_data)
        if r is not None:
            print(f"  Loaded camera data embedded in: {_abspath(npz_path)}")

    return r, t, k, img_w, img_h


def _world_y_up_to_blender_z_up(r_c2w, t_c2w, flip_camera_y):
    import numpy as np

    r_y2z = np.array(
        [
            [1, 0, 0],
            [0, 0, -1],
            [0, 1, 0],
        ],
        dtype=np.float64,
    )
    r_flip = np.array(
        [
            [1, 0, 0],
            [0, -1, 0],
            [0, 0, -1],
        ],
        dtype=np.float64,
    )
    cam_flip = r_flip if flip_camera_y else np.eye(3)
    r_out = np.zeros_like(r_c2w)
    t_out = np.zeros_like(t_c2w)
    for frame in range(r_c2w.shape[0]):
        r_out[frame] = r_y2z @ r_c2w[frame] @ cam_flip
        t_out[frame] = r_y2z @ t_c2w[frame]
    return r_out, t_out


def _matrix_from_rt(rotation, translation):
    from mathutils import Matrix

    return Matrix(
        [
            [rotation[0, 0], rotation[0, 1], rotation[0, 2], translation[0]],
            [rotation[1, 0], rotation[1, 1], rotation[1, 2], translation[1]],
            [rotation[2, 0], rotation[2, 1], rotation[2, 2], translation[2]],
            [0, 0, 0, 1],
        ]
    )


def _compute_bvh_z_offset(npz_path, smplx_model_path):
    import numpy as np

    data = np.load(_abspath(smplx_model_path), allow_pickle=True)
    v_template = data["v_template"].astype(np.float64)
    shapedirs = data["shapedirs"][:, :, :10].astype(np.float64)
    j_reg = data["J_regressor"]
    if isinstance(j_reg, np.ndarray) and j_reg.ndim == 0:
        j_reg = j_reg.item()
    if hasattr(j_reg, "toarray"):
        j_reg = j_reg.toarray()
    j_reg = np.asarray(j_reg, dtype=np.float64)

    betas = np.zeros(10, dtype=np.float64)
    if _is_file(npz_path):
        try:
            subj = np.load(_abspath(npz_path))
            if "betas" in subj:
                b = subj["betas"]
                if b.ndim == 2:
                    b = b[0]
                betas = b[:10].astype(np.float64)
        except Exception:
            pass

    v_shaped = v_template + np.einsum("vck,k->vc", shapedirs, betas)
    j0 = (j_reg @ v_shaped)[0]
    return float(j0[1])


def _set_linear_interpolation(obj):
    if obj.animation_data and obj.animation_data.action:
        for fc in obj.animation_data.action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"


def _clear_scene():
    bpy.ops.object.mode_set(mode="OBJECT") if bpy.context.object else None
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()


def import_gvhmr_scene(settings):
    _print_header("GVHMR Import")

    if settings.bundle_path:
        load_bundle_settings(settings)

    if settings.clear_scene:
        _clear_scene()

    r_c2w = t_c2w = k = None
    img_w, img_h = settings.resolution_x, settings.resolution_y
    bin_fps = None

    if _is_file(settings.smpc_bin_path):
        r_c2w, t_c2w, k, img_w, img_h, bin_fps = _load_camera_from_smpc_bin(_abspath(settings.smpc_bin_path))
        print(f"  Loaded camera from SMPC bin: {_abspath(settings.smpc_bin_path)}")
    else:
        r_c2w, t_c2w, k, img_w, img_h = _load_camera_data(settings.npz_path, settings.camera_npz_path)

    scene = bpy.context.scene
    effective_fps = bin_fps if bin_fps and bin_fps > 0 else settings.fps
    scene.render.fps = max(1, int(round(effective_fps)))
    scene.render.fps_base = scene.render.fps / effective_fps

    num_frames = r_c2w.shape[0] if r_c2w is not None else 0
    if num_frames:
        scene.frame_start = 1
        scene.frame_end = num_frames
    if img_w > 0:
        scene.render.resolution_x = img_w
    if img_h > 0:
        scene.render.resolution_y = img_h

    if _is_file(settings.fbx_path):
        bpy.ops.import_scene.fbx(filepath=_abspath(settings.fbx_path), automatic_bone_orientation=True)
        print(f"  Imported FBX: {_abspath(settings.fbx_path)}")
    elif _is_file(settings.glb_path):
        before = set(bpy.data.objects.keys())
        bpy.ops.import_scene.gltf(filepath=_abspath(settings.glb_path))
        print(f"  Imported GLB: {_abspath(settings.glb_path)}")
        new_objs = [bpy.data.objects[name] for name in bpy.data.objects.keys() if name not in before]
        for arm in [obj for obj in new_objs if obj.type == "ARMATURE"]:
            arm.data.display_type = "OCTAHEDRAL"
            for pb in arm.pose.bones:
                pb.custom_shape = None
    else:
        print("  No FBX or GLB body path set.")

    if _is_file(settings.bvh_path):
        before = set(bpy.data.objects.keys())
        bpy.ops.import_anim.bvh(
            filepath=_abspath(settings.bvh_path),
            use_fps_scale=False,
            update_scene_fps=False,
            update_scene_duration=False,
        )
        new_objs = [bpy.data.objects[name] for name in bpy.data.objects.keys() if name not in before]
        bvh_armatures = [obj for obj in new_objs if obj.type == "ARMATURE"]
        z_offset = settings.bvh_z_offset
        if _is_file(settings.smplx_model_path):
            try:
                z_offset = _compute_bvh_z_offset(settings.npz_path, settings.smplx_model_path)
            except Exception as exc:
                print(f"  [warning] Could not compute BVH Z offset: {exc}")
        for arm in bvh_armatures:
            arm.location.z += z_offset
        print(f"  Imported BVH: {_abspath(settings.bvh_path)}")

    base_name = settings.camera_name.strip() or "GVHMR_Camera"
    camera_name = base_name
    index = 1
    while camera_name in bpy.data.objects:
        camera_name = f"{base_name}.{index:03d}"
        index += 1

    cam_data = bpy.data.cameras.new(name=camera_name)
    cam_data.sensor_width = settings.sensor_width_mm
    cam_obj = bpy.data.objects.new(camera_name, cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    if r_c2w is not None:
        r_bl, t_bl = _world_y_up_to_blender_z_up(r_c2w, t_c2w, settings.flip_camera_y)
        for frame in range(num_frames):
            frame_idx = frame + 1
            cam_obj.matrix_world = _matrix_from_rt(r_bl[frame], t_bl[frame])
            cam_obj.keyframe_insert(data_path="location", frame=frame_idx)
            cam_obj.keyframe_insert(data_path="rotation_euler", frame=frame_idx)
            if k is not None and img_w > 0:
                fx = float(k[frame][0, 0])
                cam_data.lens = fx * settings.sensor_width_mm / img_w
                cam_data.keyframe_insert(data_path="lens", frame=frame_idx)

        _set_linear_interpolation(cam_obj)
        _set_linear_interpolation(cam_data)
        print(f"  Camera '{camera_name}' animated over {num_frames} frames.")
    else:
        print(f"  Camera '{camera_name}' created without animation.")

    scene.frame_set(1)
    return camera_name, num_frames


def _remove_collection_and_contents(collection):
    if collection is None:
        return
    for obj in list(collection.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.data.collections.remove(collection)


def _duplicate_for_export(objects, collection_name):
    old = bpy.data.collections.get(collection_name)
    if old is not None:
        _remove_collection_and_contents(old)

    temp_col = bpy.data.collections.new(collection_name)
    bpy.context.scene.collection.children.link(temp_col)

    obj_map = {}
    for obj in objects:
        obj_copy = obj.copy()
        if obj.data is not None:
            obj_copy.data = obj.data.copy()
        temp_col.objects.link(obj_copy)
        obj_map[obj] = obj_copy

    for src, dst in obj_map.items():
        if src.parent in obj_map:
            dst.parent = obj_map[src.parent]
            dst.parent_type = src.parent_type
            dst.parent_bone = src.parent_bone
            dst.matrix_parent_inverse = src.matrix_parent_inverse.copy()

    for dst in obj_map.values():
        if dst.type != "MESH":
            continue
        for mod in dst.modifiers:
            if mod.type == "ARMATURE" and getattr(mod, "object", None) in obj_map:
                mod.object = obj_map[mod.object]

    return temp_col, obj_map


def _clear_animation_data(obj):
    if obj.animation_data:
        obj.animation_data_clear()
    if obj.data and hasattr(obj.data, "animation_data") and obj.data.animation_data:
        obj.data.animation_data_clear()


def _ensure_animation_data(obj):
    if obj.animation_data is None:
        obj.animation_data_create()


def _bake_armature_evaluated_pose(scene, src_arm_obj, dst_arm_obj, frame_start, frame_end):
    _ensure_animation_data(dst_arm_obj)
    dst_arm_obj.animation_data.action = bpy.data.actions.new(name=f"{dst_arm_obj.name}_GVHMR_BAKE")

    depsgraph = bpy.context.evaluated_depsgraph_get()
    baked = {}

    for frame in range(frame_start, frame_end + 1):
        scene.frame_set(frame)
        bpy.context.view_layer.update()
        src_eval = src_arm_obj.evaluated_get(depsgraph)
        baked[frame] = {}

        for src_pb in src_eval.pose.bones:
            mat_pose = src_pb.matrix.copy()
            parent = src_pb.parent
            mat_local_pose = parent.matrix.inverted() @ mat_pose if parent else mat_pose.copy()
            rest_local = src_pb.bone.matrix_local.copy()
            if parent:
                rest_parent = parent.bone.matrix_local.copy()
                rest_rel = rest_parent.inverted() @ rest_local
            else:
                rest_rel = rest_local
            mat_basis = rest_rel.inverted() @ mat_local_pose
            loc, rot_q, scale = mat_basis.decompose()
            baked[frame][src_pb.name] = (loc.copy(), rot_q.copy(), scale.copy())

    for frame, bone_data in baked.items():
        for bone_name, (loc, rot_q, scale) in bone_data.items():
            dst_pb = dst_arm_obj.pose.bones.get(bone_name)
            if dst_pb is None:
                continue
            dst_pb.rotation_mode = "XYZ"
            dst_pb.location = loc
            dst_pb.rotation_euler = rot_q.to_euler("XYZ")
            dst_pb.scale = scale
            dst_pb.keyframe_insert(data_path="location", frame=frame)
            dst_pb.keyframe_insert(data_path="rotation_euler", frame=frame)
            dst_pb.keyframe_insert(data_path="scale", frame=frame)


def _copy_camera_animation(scene, src_cam, dst_cam, frame_start, frame_end):
    _clear_animation_data(dst_cam)
    _ensure_animation_data(dst_cam)
    dst_cam.animation_data.action = bpy.data.actions.new(name=f"{dst_cam.name}_GVHMR_BAKE")

    if dst_cam.data and hasattr(dst_cam.data, "animation_data_create"):
        dst_cam.data.animation_data_create()
        dst_cam.data.animation_data.action = bpy.data.actions.new(name=f"{dst_cam.data.name}_GVHMR_BAKE")

    for frame in range(frame_start, frame_end + 1):
        scene.frame_set(frame)
        bpy.context.view_layer.update()
        dst_cam.matrix_world = src_cam.matrix_world.copy()
        dst_cam.keyframe_insert(data_path="location", frame=frame)
        dst_cam.keyframe_insert(data_path="rotation_euler", frame=frame)
        dst_cam.keyframe_insert(data_path="scale", frame=frame)
        if src_cam.data and dst_cam.data and hasattr(src_cam.data, "lens"):
            dst_cam.data.lens = src_cam.data.lens
            dst_cam.data.keyframe_insert(data_path="lens", frame=frame)


def _select_only(objects):
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)


def export_maya_scene(settings):
    _print_header("GVHMR Maya Export")

    scene = bpy.context.scene
    frame_start = scene.frame_start
    frame_end = scene.frame_end

    output_dir = Path(_abspath(settings.output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)
    export_name = settings.export_name.strip() or "gvhmr_scene"

    cameras = [obj for obj in bpy.data.objects if obj.type == "CAMERA" and obj.visible_get()]
    armatures = [obj for obj in bpy.data.objects if obj.type == "ARMATURE" and obj.visible_get()]
    meshes = [obj for obj in bpy.data.objects if obj.type == "MESH" and obj.visible_get()]
    export_objects = cameras + armatures + meshes
    if not export_objects:
        raise RuntimeError("No visible cameras, armatures, or meshes found to export.")

    temp_col, obj_map = _duplicate_for_export(export_objects, TEMP_EXPORT_COLLECTION)
    dup_cameras = [obj_map[obj] for obj in cameras if obj in obj_map]
    dup_armatures = [obj_map[obj] for obj in armatures if obj in obj_map]
    dup_meshes = [obj_map[obj] for obj in meshes if obj in obj_map]

    for obj in temp_col.objects:
        _clear_animation_data(obj)

    for src_arm in armatures:
        _bake_armature_evaluated_pose(scene, src_arm, obj_map[src_arm], frame_start, frame_end)

    for src_cam in cameras:
        _copy_camera_animation(scene, src_cam, obj_map[src_cam], frame_start, frame_end)

    scene.frame_set(frame_start)
    bpy.context.view_layer.update()

    written = []

    if settings.export_alembic:
        abc_path = output_dir / f"{export_name}.abc"
        _select_only(list(temp_col.objects))
        if dup_armatures:
            bpy.context.view_layer.objects.active = dup_armatures[0]
        elif dup_cameras:
            bpy.context.view_layer.objects.active = dup_cameras[0]
        elif dup_meshes:
            bpy.context.view_layer.objects.active = dup_meshes[0]

        bpy.ops.wm.alembic_export(
            filepath=str(abc_path),
            start=frame_start,
            end=frame_end,
            xsamples=1,
            gsamples=1,
            selected=True,
            visible_objects_only=False,
            flatten=False,
            uvs=True,
            normals=True,
            global_scale=1.0,
            export_custom_properties=True,
            as_background_job=False,
            init_scene_frame_range=False,
        )
        written.append(str(abc_path))

    if settings.export_fbx:
        fbx_path = output_dir / f"{export_name}.fbx"
        _select_only(list(temp_col.objects))
        if dup_armatures:
            bpy.context.view_layer.objects.active = dup_armatures[0]
        elif dup_cameras:
            bpy.context.view_layer.objects.active = dup_cameras[0]
        elif dup_meshes:
            bpy.context.view_layer.objects.active = dup_meshes[0]

        bpy.ops.export_scene.fbx(
            filepath=str(fbx_path),
            use_selection=True,
            use_visible=False,
            global_scale=1.0,
            apply_unit_scale=True,
            apply_scale_options="FBX_SCALE_NONE",
            use_space_transform=True,
            bake_space_transform=False,
            object_types={"ARMATURE", "CAMERA", "MESH"},
            use_mesh_modifiers=True,
            use_armature_deform_only=True,
            add_leaf_bones=False,
            primary_bone_axis="Y",
            secondary_bone_axis="X",
            armature_nodetype="ROOT",
            bake_anim=True,
            bake_anim_use_all_bones=True,
            bake_anim_use_nla_strips=False,
            bake_anim_use_all_actions=False,
            bake_anim_force_startend_keying=True,
            bake_anim_step=1.0,
            bake_anim_simplify_factor=0.0,
            path_mode="AUTO",
            embed_textures=False,
            batch_mode="OFF",
            axis_forward="-Z",
            axis_up="Y",
        )
        written.append(str(fbx_path))

    return written


class GVHMRAddonSettings(PropertyGroup):
    bundle_path: StringProperty(name="Bundle Folder", subtype="DIR_PATH")
    npz_path: StringProperty(name="SMPL NPZ", subtype="FILE_PATH")
    camera_npz_path: StringProperty(name="Camera NPZ", subtype="FILE_PATH")
    smpc_bin_path: StringProperty(name="SMPC Bin", subtype="FILE_PATH")
    fbx_path: StringProperty(name="Body FBX", subtype="FILE_PATH")
    glb_path: StringProperty(name="Body GLB", subtype="FILE_PATH")
    bvh_path: StringProperty(name="BVH", subtype="FILE_PATH")
    smplx_model_path: StringProperty(name="SMPLX Model", subtype="FILE_PATH")
    output_dir: StringProperty(name="Output Dir", subtype="DIR_PATH", default="//maya_export")
    export_name: StringProperty(name="Export Name", default="gvhmr_scene")
    camera_name: StringProperty(name="Camera Name", default="GVHMR_Camera")
    fps: IntProperty(name="FPS", default=24, min=1, max=240)
    resolution_x: IntProperty(name="Resolution X", default=1920, min=1)
    resolution_y: IntProperty(name="Resolution Y", default=1080, min=1)
    sensor_width_mm: FloatProperty(name="Sensor Width", default=36.0, min=1.0, precision=2)
    bvh_z_offset: FloatProperty(name="BVH Z Offset", default=0.0, precision=4)
    flip_camera_y: BoolProperty(name="Flip Camera Y", default=True)
    clear_scene: BoolProperty(name="Clear Scene Before Import", default=False)
    export_fbx: BoolProperty(name="Export FBX", default=True)
    export_alembic: BoolProperty(name="Export Alembic", default=True)
    show_advanced: BoolProperty(name="Manual Overrides", default=False)


class GVHMR_OT_load_bundle(Operator):
    bl_idname = "gvhmr.load_bundle"
    bl_label = "Load Bundle"
    bl_options = {"REGISTER"}

    def execute(self, context):
        try:
            manifest_path = load_bundle_settings(context.scene.gvhmr_addon)
            self.report({"INFO"}, f"Loaded GVHMR bundle: {manifest_path}")
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class GVHMR_OT_import_scene(Operator):
    bl_idname = "gvhmr.import_scene"
    bl_label = "Import GVHMR Scene"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        try:
            camera_name, frame_count = import_gvhmr_scene(context.scene.gvhmr_addon)
            self.report({"INFO"}, f"Imported GVHMR scene: {camera_name}, {frame_count} frames")
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class GVHMR_OT_export_maya(Operator):
    bl_idname = "gvhmr.export_maya"
    bl_label = "Export Maya FBX/ABC"
    bl_options = {"REGISTER"}

    def execute(self, context):
        try:
            written = export_maya_scene(context.scene.gvhmr_addon)
            self.report({"INFO"}, f"Exported {len(written)} file(s)")
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class GVHMR_OT_import_and_export(Operator):
    bl_idname = "gvhmr.import_and_export"
    bl_label = "Import Then Export Maya"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        try:
            import_gvhmr_scene(context.scene.gvhmr_addon)
            written = export_maya_scene(context.scene.gvhmr_addon)
            self.report({"INFO"}, f"Imported and exported {len(written)} file(s)")
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class GVHMR_PT_scene_panel(Panel):
    bl_label = "GVHMR Scene"
    bl_idname = "GVHMR_PT_scene_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "GVHMR"

    def draw(self, context):
        layout = self.layout
        settings = context.scene.gvhmr_addon

        bundle_box = layout.box()
        bundle_box.label(text="ComfyUI Bundle")
        bundle_box.prop(settings, "bundle_path")
        bundle_box.operator("gvhmr.load_bundle", icon="FILE_REFRESH")

        layout.operator("gvhmr.import_scene", icon="IMPORT")

        settings_box = layout.box()
        settings_box.prop(settings, "show_advanced", toggle=True)

        if settings.show_advanced:
            body_box = settings_box.box()
            body_box.label(text="Resolved Paths")
            body_box.prop(settings, "npz_path")
            body_box.prop(settings, "camera_npz_path")
            body_box.prop(settings, "smpc_bin_path")
            body_box.prop(settings, "fbx_path")
            body_box.prop(settings, "glb_path")
            body_box.prop(settings, "bvh_path")

            scene_box = settings_box.box()
            scene_box.label(text="Scene")
            scene_box.prop(settings, "fps")
            row = scene_box.row(align=True)
            row.prop(settings, "resolution_x")
            row.prop(settings, "resolution_y")
            scene_box.prop(settings, "sensor_width_mm")
            scene_box.prop(settings, "camera_name")
            scene_box.prop(settings, "flip_camera_y")
            scene_box.prop(settings, "clear_scene")

            bvh_box = settings_box.box()
            bvh_box.label(text="BVH Alignment")
            bvh_box.prop(settings, "smplx_model_path")
            bvh_box.prop(settings, "bvh_z_offset")

        export_box = layout.box()
        export_box.label(text="Maya Export")
        export_box.prop(settings, "output_dir")
        export_box.prop(settings, "export_name")
        row = export_box.row(align=True)
        row.prop(settings, "export_fbx")
        row.prop(settings, "export_alembic")

        layout.operator("gvhmr.export_maya", icon="EXPORT")
        layout.operator("gvhmr.import_and_export", icon="PLAY")


classes = (
    GVHMRAddonSettings,
    GVHMR_OT_load_bundle,
    GVHMR_OT_import_scene,
    GVHMR_OT_export_maya,
    GVHMR_OT_import_and_export,
    GVHMR_PT_scene_panel,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.gvhmr_addon = PointerProperty(type=GVHMRAddonSettings)


def unregister():
    del bpy.types.Scene.gvhmr_addon
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
