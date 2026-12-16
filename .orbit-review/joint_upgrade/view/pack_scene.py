"""Create a read-only test copy of the viewer and optionally replace just its learned splats.

Run from the project root with:
python -B .orbit-review/joint_upgrade/view/pack_scene.py --name baseline
python -B .orbit-review/joint_upgrade/view/pack_scene.py --name trial --candidate PATH_TO_MODEL.npy
"""
import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path
import re
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]
VIEW = BASE/'tesla_hw4/gs_drive_comparison/hw4_colmap_rig_20s/gpu_road_view'
JOINT = VIEW/'fixed_calibration/joint_fit'
CLEAN = BASE/'.orbit-review/rigfit/clean07.npy'
FORMAT = np.dtype([('xyz','<f4',(3,)), ('ab','<f2',(6,)), ('rgba','u1',(4,))])


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_scene(file):
    text = file.read_text(encoding='utf-8-sig').strip()
    if not text.startswith('window.roadScene='):
        raise ValueError('Expected a packed joint viewer asset')
    scene = json.loads(text.split('=',1)[1].rstrip(';'))
    raw = gzip.decompress(base64.b64decode(scene.pop('packed'),validate=True))
    return scene, raw


def pack(model, n):
    if model.shape != (n,13) or not np.isfinite(model).all():
        raise ValueError(f'Expected ({n},13) finite values, got {model.shape}')
    if not (model[:,2] > .16).all():
        raise ValueError('Elevated points only. Keep all ground splats from the existing model.')
    out = np.empty(n,dtype=FORMAT)
    out['xyz'] = model[:,:3]
    out['ab'] = model[:,3:9]
    out['rgba'] = np.rint(model[:,9:13]*255).clip(0,255).astype('u1')
    if not np.isfinite(out['ab']).all():
        raise ValueError('Unrepresentable float16 axis')
    return out.tobytes()


def prepare(name, file):
    if re.fullmatch(r'[A-Za-z0-9_-]{1,64}',name) is None:
        raise ValueError('Tag must be a simple ASCII directory name')
    work = HERE/name
    if work.resolve().parent != HERE:
        raise ValueError('Output path must be a direct child of the isolated test directory')
    work.mkdir(exist_ok=True)
    conf = json.loads((JOINT/'final_ground.json').read_text(encoding='utf-8-sig'))
    n = conf['background_unchanged']
    assert n == 886592 and FORMAT.itemsize == conf['stride'] == 28
    source = JOINT/'scene.js'
    scene, raw = read_scene(source)
    assert len(raw)==conf['count']*28 and len(scene['route'])==360
    assert len(raw)==scene['route'][-1][3]*28
    assert np.all(np.diff(np.array(scene['route'])[:,3])>=0)
    registered = n*28
    gold = pack(np.load(CLEAN, allow_pickle=False), n)
    if raw[:registered] != gold:
        raise ValueError('Active viewer background no longer matches clean07.npy')
    print('Verified exact clean07 baseline, %d splats. SHA-256 %s' % (n,sha(gold)), flush=True)
    asset = source
    candidate = gold
    if file:
        candidate = pack(np.load(file, allow_pickle=False),n)
        asset = work/'scene.js'
        temp = work/'scene.js.part'
        payload = dict(scene)
        payload['packed'] = base64.b64encode(gzip.compress(candidate+raw[registered:],compresslevel=2,mtime=0)).decode('ascii')
        temp.write_text('window.roadScene='+json.dumps(payload,separators=(',',':'))+';',encoding='utf-8')
        check, data = read_scene(temp)
        if scene != check or candidate != data[:registered] or raw[registered:] != data[registered:]:
            raise ValueError('Round trip changed scene, floor, or route data')
        temp.replace(asset)
    # Freeze the same review controls used for baseline screenshots. The user
    # can continue changing the live viewer while the candidate is evaluated.
    frozen = HERE/'frozen'
    source_html = (frozen/'joint_fit.html').read_text(encoding='utf-8-sig')
    expected=json.loads((HERE/'baseline'/'manifest.json').read_text(encoding='utf-8')) if (HERE/'baseline'/'manifest.json').is_file() else None
    if expected:
        assert sha(source_html.encode('utf-8'))==expected['source_html']
    token = 'name="fixed_calibration/joint_fit/scene.js"'
    assert source_html.count(token)==1
    assert '<base ' not in source_html
    # One exact script URL swap. Base resolves the unchanged scripts, calibration, and images.
    html = source_html.replace('<script ',f'<base href="{VIEW.as_uri()}/">\n<script ',1)
    html = html.replace(token, 'name='+json.dumps(asset.as_uri()))
    ui='fixed_calibration/joint_fit/viewer_ui.js'
    assert html.count(f'src="{ui}"')==1
    html=html.replace(f'src="{ui}"',f'src="{(frozen/ui).as_uri()}"')
    page = work/'viewer.html'
    page.write_text(html, encoding='utf-8')
    manifest = {
      'name':name,'path':asset.as_uri(),'candidate':str(file) if file else None,
      'source_html':sha(source_html.encode('utf-8')), 'calibration':conf['calibration'],
      'baseline':sha(gold), 'background':sha(candidate), 'ground':sha(raw[registered:]),
      'route':sha(json.dumps(scene['route'],separators=(',',':')).encode('utf-8')),
      'registered_ground':sha((JOINT/'final_ground.js').read_bytes()),
      'scene_file':sha(asset.read_bytes()), 'total':len(raw)//FORMAT.itemsize,
      'frozen_ui':sha((frozen/ui).read_bytes()),
      'changed_rows':int(np.count_nonzero(np.frombuffer(gold,dtype='V28')!=np.frombuffer(candidate,dtype='V28')))
    }
    (work/'manifest.json').write_text(json.dumps(manifest,indent=2), encoding='utf-8')
    print('Changed rows:',manifest['changed_rows'], 'of',n)
    print('Background',manifest['background'])
    print('Candidate ready:',page)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name',required=True)
    parser.add_argument('--candidate',type=Path)
    args = parser.parse_args()
    prepare(args.name,args.candidate)
