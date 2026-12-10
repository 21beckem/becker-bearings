import open3d as o3d
from scene_generator import generate_scene

# Try "random_blocks" to keep the original black/white texture.
TEXTURE_STYLE = "natural_speckle"

scene = generate_scene({
    'seed': 1,
    'objects': { 'count': 8 },
    'texture': { 'style': TEXTURE_STYLE },
    'scan': { 'omniscient_scan': True }
})

o3d.visualization.draw_geometries([part.mesh for part in scene.parts])
