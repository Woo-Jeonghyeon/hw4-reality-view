"""Run a deterministic, CPU-only consistency check. No camera footage needed."""
from pathlib import Path
import ast
import sys
import numpy as np
import hw4_approved_road as road

ROOT = Path(__file__).resolve().parent
ORDER = ('front', 'left_pillar', 'right_pillar', 'left_repeater', 'right_repeater', 'back')


def main():
    sources = (ROOT.parent / 'tools/sources.txt').read_text(encoding='utf8').splitlines()
    modules = {Path(name).stem for name in sources if name.endswith('.py')}
    external = set("PIL cv2 duckdb imageio_ffmpeg moderngl numpy onnx onnxruntime pycolmap scipy torch".split())
    for path in sources:
        if path.endswith('.py'):
            tree = ast.parse((ROOT / path).read_text(encoding='utf-8-sig'), filename=path)
            imports = {a.name.split('.')[0] for n in ast.walk(tree)
                       if isinstance(n, ast.Import) for a in n.names}
            # Resolve local subpackages from the importing script's directory,
            # including the namespace package used by the joint scene exporter.
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    local = Path(path).parent.joinpath(*node.module.split('.'))
                    if local.with_suffix('.py').as_posix() not in sources:
                        imports.add(node.module.split('.')[0])
            missing = imports - sys.stdlib_module_names - external - modules
            if missing:
                raise ValueError(f'{path} imports unlisted modules {sorted(missing)}')
    for name in ('measure', 'plane', 'radix', 'splat'):
        kernel = f'.orbit-review/rigfit/{name}.cu'
        if kernel not in sources or not (ROOT / kernel).is_file():
            raise FileNotFoundError(kernel)
    if set(road.INVERSE) != set(ORDER) or set(road.CAMERAS) != set(ORDER):
        raise ValueError('unexpected camera set')
    xx, yy = np.meshgrid(np.linspace(-9., 9., 181), np.linspace(-5., 26., 63))
    points = np.stack((xx, yy), axis=-1)
    for cam in ORDER:
        support = road.ground_support(cam, np.array([[320., 320.], [320., 150.]]),
                                      np.full(2, 4.), np.full(2, 4.))
        np.testing.assert_array_equal(support, [True, False])
        projected = road.camera_from_ground(cam, points)
        restored = road.ground_from_camera(cam, projected)
        if not np.all(np.isfinite(restored)):
            raise ValueError('invalid reconstructed coordinates')
        np.testing.assert_allclose(restored, points, atol=1e-8, rtol=0)
        if cam in {'front', 'back'}:
            np.testing.assert_allclose(projected, points, atol=1e-12)
        print(f'{cam:16s} max round-trip error {np.max(abs(restored-points)):.2e} m')
    x = np.linspace(-1., 5., 6001)
    delta = road._delta(x)
    if np.any(np.diff(x+delta)<=0):
        raise ValueError('right repeater lookup would fold the ground')
    np.testing.assert_allclose(delta[x>=2.9], 0)
    np.testing.assert_allclose(delta[x<=1.5], .4867)
    print('OK | 6 cameras | CPU consistency only |', road.IDENTITY[:12])


if __name__ == '__main__':
    main()
