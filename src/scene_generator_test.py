import open3d as o3d
from scene_generator import generate_scene

scene = generate_scene({
    'seed': 1,
    'objects': { 'count': 8 },
    'scan': { 'omniscient_scan': True }
})

o3d.visualization.draw_geometries([part.mesh for part in scene.parts])
