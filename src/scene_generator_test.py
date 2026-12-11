import argparse
import copy

import open3d as o3d
from scene_generator import generate_scene

parser = argparse.ArgumentParser(description="Display a generated scene.")
parser.add_argument(
    "--use-textures",
    action="store_true",
    help="Use Open3D's textured legacy viewer (may crash on some Open3D builds).",
)
args = parser.parse_args()

scene = generate_scene({
    'seed': 1,
    'objects': { 'count': 8 },
    'texture': { 'style': 'natural_speckle' },
    'scan': { 'omniscient_scan': True }
})

if args.use_textures:
    meshes = [part.mesh for part in scene.parts]
else:
    # Some Open3D legacy Visualizer builds crash as soon as a textured mesh is
    # submitted.  apply_disparity_texture also provides vertex-colour fallback
    # data, so use that path by default to keep this diagnostic viewer usable.
    meshes = []
    for part in scene.parts:
        mesh = copy.deepcopy(part.mesh)
        mesh.textures = []
        mesh.triangle_uvs = o3d.utility.Vector2dVector()
        mesh.triangle_material_ids = o3d.utility.IntVector()
        meshes.append(mesh)

o3d.visualization.draw_geometries(meshes)
