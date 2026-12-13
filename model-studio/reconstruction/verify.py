"""Generate a sample from the included illustration and reopen it without sidecars."""

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import bpy
import numpy as np
from PIL import Image

from build import geometry, run

base = Path(__file__).resolve().parent
with TemporaryDirectory(dir=base, prefix=".test-") as work:
    project = Path(work)
    out = project / "result"
    out.mkdir()
    shutil.copyfile(base.parent / "intake/public/sample.webp", project / "sample.webp")
    (project / "project.json").write_text(
        json.dumps(
            {
                "files": [{"type": "image/webp", "path": "sample.webp"}],
                "prompt": "精细，湿润",
            }
        )
    )
    (out / "plan.json").write_text(
        json.dumps(
            {
                "parameters": {
                    "detail": True,
                    "amplitude": 0.32,
                    "roughness": 0.27,
                    "fusion": False,
                }
            }
        )
    )
    run(project, out, 0, "auto")
    report = json.loads((out / "result.json").read_text())
    assert report["used"] == 1 and report["faces"] > 5000
    assert report["roughness"] == 0.27
    assert all(report["quality"]["checks"].values())
    assert (out / "tissue.glb").read_bytes()[:4] == b"glTF"
    assert report["sculpt"]["shape"] == "rounded"
    assert report["sculpt"]["sideRatio"] > 0
    with Image.open(out / "views.jpg") as views:
        assert views.width == 3 * views.height
    (out / "closure.png").rename(out / "moved.png")
    (out / "texture.png").rename(out / "standalone.png")
    bpy.ops.wm.open_mainfile(filepath=str(out / "tissue.blend"))
    obj = bpy.context.scene.objects[0]
    assert len(obj.data.uv_layers) == 1 and len(obj.data.materials) == 2
    assert bpy.data.images["texture.png"].packed_file.size > 0
    assert bpy.data.images["closure.png"].packed_file.size > 0
    assert len(obj.data.polygons) == report["faces"]
    import bmesh

    mesh = bmesh.new()
    mesh.from_mesh(obj.data)
    assert all(v.is_manifold for v in mesh.verts)
    assert all(e.is_manifold for e in mesh.edges)
    assert mesh.calc_volume(signed=True) > 0
    mesh.free()

    # Force a flattened silhouette so the render-feedback pass must actually edit the mesh.
    from render_views import inspect_views

    for vertex in obj.data.vertices:
        vertex.co.y *= 0.4
    obj.data.update()
    trial = {"shape": "rounded", "scale": 1.0}
    inspect_views(obj, out, trial)
    assert trial["renders"] == 2 and trial["sideRatio"] > trial["beforeRatio"]
    print("Verified second render and measured correction", trial)

    print(
        "Verified standalone Blender mesh, UVs, materials and packed texture",
        report["faces"],
    )

# Brush footprint is limited to the requested UV circle. A full-frame image stays flat-backed.
y, x = np.mgrid[-1:1:128j, -1:1:128j]
mask = (x * x + y * y < 0.83).astype("uint8")
depth = (0.2 + 0.2 * x).astype("float32")
base, _, uv, _, _ = geometry(mask, depth, False, 0.3, [])
n = len(uv)
assert np.ptp(base[n:, 1]) > 0.2
for tool, sign in (("inflate", -1), ("press", 1)):
    edit = geometry(
        mask, depth, False, 0.3, [{"tool": tool, "x": 0.5, "y": 0.5, "radius": 0.15}]
    )[0]
    delta = edit[:n, 1] - base[:n, 1]
    assert (delta * sign).max() > 0.005
    assert (delta[np.linalg.norm(uv - 0.5, axis=1) > 0.16] == 0).all()
flat = geometry(np.ones_like(mask), depth, False, 0.3, [{"tool": "rounded"}])
assert flat[-1]["shape"] == "surface" and flat[-1]["fallback"]
print("Verified curved closure, bounded brush footprint, and fallback")

# A central excluded object remains a hole, even though the backing closes the shell.
from exclusions import select_target, tissue_mask
from imaging import depth_input

all_pixels = np.ones((128, 128), dtype=np.uint8)
tool = np.zeros_like(all_pixels)
tool[48:80, 48:80] = 1
outline = [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]
selected, _ = select_target(all_pixels, outline, "auto", "完整视野")
assert not selected[3, 3] and selected[64, 64]
for mode, label in [("full", "完整视野"), ("auto", "透明通道")]:
    assert select_target(all_pixels, outline, mode, label)[0].all()
kept, stats = tissue_mask(all_pixels, tool, [[[0, 0.93], [1, 0.93], [1, 1], [0, 1]]])
assert not kept[64, 64] and not kept[-1, :].any() and kept[25, 25]
assert stats["localPixels"] == 1024 and stats["visionPixels"] > 0
example = np.full((128, 128, 3), 60, np.uint8)
example[kept == 0] = 240
assert np.all(depth_input(example, kept) == 60)
_, faces, uv, n, info = geometry(
    kept, depth, False, 0.32, [], filtered=True, open_view=True
)
centres = uv[faces[:n]].mean(1)
assert not np.any(np.max(np.abs(centres - 0.5), axis=1) < 0.1)
assert info["shape"] == "sheet"
try:
    tissue_mask(all_pixels, all_pixels, [])
    raise AssertionError("Empty tissue mask silently accepted")
except ValueError:
    pass
print("Verified exclusions, manual selection priority and masked depth inputs")
