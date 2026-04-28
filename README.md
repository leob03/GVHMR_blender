# GVHMR Blender

Blender add-on for importing GVHMR / ComfyUI-MotionCapture outputs into a
Blender scene and exporting a Maya-friendly FBX or Alembic.

## Install

1. Open Blender.
2. Go to `Edit > Preferences > Add-ons > Install...`.
3. Select `blender_gvhmr_addon.py` from this repository.
4. Enable `GVHMR Scene Importer`.
5. Open the 3D View sidebar and use the `GVHMR` tab.

## Inputs

The easiest workflow is to use the `GVHMR Bundle for Blender` node in
ComfyUI-MotionCapture, then select the generated bundle folder in this add-on.

The add-on can also consume the files produced by ComfyUI-MotionCapture
manually:

- SMPL `.npz`
- camera trajectory `.npz`
- SMPC `.bin`
- animated body `.fbx`
- animated body `.glb`
- optional `.bvh`

SMPC camera data takes priority over camera NPZ data when both are provided.

## Actions

- `Load Bundle`: reads `manifest.json` from the selected bundle folder and
  fills the manual override paths for you.
- `Import GVHMR Scene`: imports the body, creates the animated camera, and sets
  frame range, FPS, resolution, and focal length keys.
- `Export Maya FBX/ABC`: exports visible cameras, armatures, and meshes to a
  Maya-friendly FBX and/or Alembic.
- `Import Then Export Maya`: runs import and export in one step.

## Notes

This add-on runs inside Blender and uses Blender's `bpy` API. It does not need
to be installed in ComfyUI.
