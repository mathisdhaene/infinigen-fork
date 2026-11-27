"""Versioned, stdlib-only planner geometry. No Unreal, Blender or file writes.

Legacy root-v2 / skeleton-v1 values are *normalized source XZ/Y*, not world
positions. Their recorded rotation/subtraction is undone before BEDLAM's import
map (X,Y,Z)->(X,Z,Y). Roots here mean NPZ translation, never anatomical pelvis.
"""
import ast
import bisect
import functools
import json
import math
from pathlib import Path
import struct
import zipfile

CONTRACT = "BEDLAM360-planner-proxy-v1"


def f32(x):
    return struct.unpack('<f', struct.pack('<f', float(x)))[0]


def rotate(xy, angle):
    c, s = math.cos(angle), math.sin(angle)
    return [c*xy[0]-s*xy[1], s*xy[0]+c*xy[1]]


@functools.lru_cache(maxsize=256)
def _first_translation(path, size, mtime):
    # Read only trans.npy. Unreal's embedded Python need not provide NumPy.
    with zipfile.ZipFile(path) as archive:
        with archive.open('trans.npy') as stream:
            if stream.read(6) != b'\x93NUMPY':
                raise ValueError('Invalid NPZ trans header')
            version = stream.read(2)
            width = 2 if version[0] == 1 else 4 if version[0] in (2, 3) else 0
            if not width:
                raise ValueError('Unsupported NPY version')
            length = int.from_bytes(stream.read(width), 'little')
            header = ast.literal_eval(stream.read(length).decode('latin1').strip())
            shape = header['shape']
            if header['fortran_order'] or len(shape) != 2 or shape[1] != 3 or shape[0] < 1:
                raise ValueError('Expected C-order source translations [N,3]')
            fmt = {'<f4': '<3f', '<f8': '<3d'}.get(header['descr'])
            if fmt is None:
                raise ValueError('Unsupported translation dtype')
            first = struct.unpack(fmt, stream.read(struct.calcsize(fmt)))
    if not all(math.isfinite(x) for x in first):
        raise ValueError('Non-finite source reference')
    return list(first), int(shape[0])


def reference(payload):
    if payload.get('trans_ground_axes') != 'xz':
        raise ValueError('Only validated SMPL-X Y-up / XZ-ground proxies are supported')
    if payload.get('root_export_schema_version') not in (None, 2, 3) or payload.get('schema_version') not in (None, 1, 2):
        raise ValueError('Unknown source sidecar schema')
    norm = payload.get('normalization', {})
    if norm.get('first_frame_translation_subtracted') is not True or norm.get('first_frame_yaw_neutralized') is not True:
        raise ValueError('Explicit source normalization required')
    ref = payload.get('source_reference')
    if ref is None:
        path = Path(payload['source']['npz_path'])
        st = path.stat()
        first, count = _first_translation(str(path), st.st_size, st.st_mtime_ns)
    else:
        if ref.get('semantics') != 'unnormalized_source_smplx_y_up_metres':
            raise ValueError('Unknown source reference semantics')
        first, count = ref['first_translation_xyz_m'], int(ref['frame_count'])
    if len(first) != 3 or not all(math.isfinite(float(x)) for x in first) or not math.isfinite(float(norm['initial_root_yaw_rad'])):
        raise ValueError('Invalid recorded normalization reference')
    fps = float(payload['mocap_frame_rate'])
    if not math.isfinite(fps) or fps < 30 or not fps.is_integer():
        raise ValueError('Unvalidated source FPS')
    stride = int(fps/30)
    if count != len(payload['frames']) or count//stride < 2:
        raise ValueError('Source/cache sample count unsupported')
    return {'first': first, 'count': count, 'stride': stride, 'fps': fps,
            'cache_count': count//stride, 'initial_yaw': float(norm['initial_root_yaw_rad'])}


def source_reference(first, count):
    return {'semantics': 'unnormalized_source_smplx_y_up_metres',
            'first_translation_xyz_m': list(map(float, first)), 'frame_count': int(count)}


@functools.lru_cache(maxsize=256)
def _cache_times(count):
    return tuple(f32(i/30) for i in range(count))


def sample(payload, frame_index=0, playback=None, cache_time=None, native_query=None):
    """Match the existing 30Hz selected-asset importer and manual pingpong legs.

    A native query, when supplied, overrides inferred brackets and must support
    interpolation. Predicted timing is a preflight model, never runtime evidence.
    """
    ref = reference(payload)
    opt = dict(payload.get('_proxy_playback') or {})
    opt.update(playback or {})
    if opt.get('use_natural_timing', True) is not True:
        raise ValueError('Duration-rescaled playback is not validated')
    if opt.get('cache_fps', 30) != 30 or opt.get('import_start_frame', 1) != 1 or opt.get('blender_first_frame', 1) != 1 or opt.get('source_stride', ref['stride']) != ref['stride']:
        raise ValueError('Only the verified frame1-origin selected-asset import is supported')
    count = ref['cache_count']
    if opt.get('cache_frame_count', count) != count:
        raise ValueError('Actual GeometryCache sample count differs from source import contract')
    offset = int(opt.get('source_start_frame', 0))
    if offset != opt.get('source_start_frame', 0):
        raise ValueError('Fractional source phase offsets unsupported')
    if not 0 <= offset < count-1:
        raise ValueError('Unsupported source offset')
    if cache_time is None:
        frame = int(frame_index)
        if frame != frame_index or frame < 0:
            raise ValueError('Integer nonnegative timeline frames required')
        mode = opt.get('motion_loop_mode', 'pingpong')
        length = count-offset
        if mode == 'pingpong' and frame >= length:
            leg, local = divmod(frame-length, length-1)
            index = count-1-local if leg % 2 == 0 else offset+local
        elif mode in ('pingpong', 'none'):
            index = offset+frame
        else:
            raise ValueError('Unknown motion loop mode')
        duration = float(opt.get('cache_duration_seconds', f32((count-1)/30)))
        if abs(duration-f32((count-1)/30)) > 1e-5:
            raise ValueError('Actual GeometryCache duration differs from verified 30Hz cache')
        cache_time = f32(max(0., min(index/30, max(0., duration-1e-4))))
    time = f32(cache_time)
    times = _cache_times(count)
    if not math.isfinite(time) or time < 0 or time > times[-1]+1e-6:
        raise ValueError('Cache time outside source import')
    lo = min(count-1, max(0, bisect.bisect_right(times, time)-1))
    hi = min(count-1, lo+1)
    alpha = (time-times[lo])/(times[hi]-times[lo]) if hi > lo else 0.
    if native_query is not None:
        if abs(float(native_query['native_float_time_s'])-time) > 1e-6:
            raise ValueError('Native query/time mismatch')
        lo, hi, alpha = int(native_query['lower']), int(native_query['upper']), float(native_query['alpha'])
        if not (0 <= lo <= hi < count and hi <= lo+1 and 0 <= alpha <= 1):
            raise ValueError('Invalid native brackets')
        if hi == lo and alpha != 0:
            raise ValueError('Invalid interpolation on a single native sample')
        if hi > lo:
            expected = (time-times[lo])/(times[hi]-times[lo])
            if expected < -1e-5 or expected > 1+1e-5 or abs(expected-alpha) > 2e-4:
                raise ValueError('Native brackets/weight do not match cache time')
        if alpha > 1e-8 and native_query.get('topology_compatible') is not True:
            raise ValueError('Unsupported native interpolation topology')
    lower, upper = lo*ref['stride'], hi*ref['stride']
    if alpha <= 1e-8:
        alpha, upper = 0., lower
    return {'lower': lower, 'upper': upper, 'alpha': alpha,
            'cache_time_seconds': time, 'source_time_seconds': (lower+alpha*(upper-lower))/ref['fps'],
            'contract': CONTRACT, 'reference': ref}


def _lerp(a, b, alpha):
    return [float(x)*(1-alpha)+float(y)*alpha for x, y in zip(a, b)]


def source_point(payload, mapping, joint=None):
    def point(index):
        row = payload['frames'][index]
        return row['joints_m'][joint] if joint is not None else [row['root_x_m'], row['root_y_m'], row.get('root_z_m', 0.)]
    p = _lerp(point(mapping['lower']), point(mapping['upper']), mapping['alpha'])
    if len(p) != 3 or not all(math.isfinite(x) for x in p):
        raise ValueError('Invalid sampled proxy coordinates')
    ref = mapping['reference']
    xz = rotate(p[:2], ref['initial_yaw'])
    t = ref['first']
    return [xz[0]+t[0], p[2]+t[1], xz[1]+t[2]]


def _matrix(m):
    if len(m) != 4 or any(len(r) != 4 for r in m) or not all(math.isfinite(float(x)) for r in m for x in r):
        raise ValueError('Invalid affine transform')
    if any(abs(float(a)-b) > 1e-7 for a,b in zip(m[3], [0,0,0,1])):
        raise ValueError('Invalid affine last row')
    return m


def _rigid_matrix(m):
    _matrix(m)
    columns = [[float(m[i][k]) for i in range(3)] for k in range(3)]
    for i in range(3):
        for j in range(3):
            if abs(sum(a*b for a, b in zip(columns[i], columns[j])) - (1. if i == j else 0.)) > 1e-5:
                raise ValueError('Scaled/sheared body or track transform unsupported by strict GT')
    a, b, c = columns
    determinant = a[0]*(b[1]*c[2]-b[2]*c[1])-b[0]*(a[1]*c[2]-a[2]*c[1])+c[0]*(a[1]*b[2]-a[2]*b[1])
    if abs(determinant-1.) > 1e-5:
        raise ValueError('Reflected body or track transform unsupported by strict GT')
    return m


def _apply(m, p):
    _matrix(m)
    return [sum(float(m[i][k])*p[k] for k in range(3))+float(m[i][3]) for i in range(3)]


def _inverse_point(m, p):
    # Infinigen->UE has uniform scale 100, reflection and rotation.
    _matrix(m)
    columns = [[float(m[i][k]) for i in range(3)] for k in range(3)]
    lengths = [sum(x*x for x in c) for c in columns]
    if min(lengths) <= 0 or any(abs(sum(a*b for a,b in zip(columns[i], columns[j]))) > 1e-5 for i in range(3) for j in range(i)):
        raise ValueError('Nonorthogonal scene mapping unsupported')
    d = [p[i]-float(m[i][3]) for i in range(3)]
    return [sum(a*b for a,b in zip(c,d))/lengths[k] for k,c in enumerate(columns)]


def place_source(point, spawn_xyz, yaw, runtime=None, scene_to_unreal_cm=None):
    if runtime is not None:
        if scene_to_unreal_cm is None or len(runtime.get('tracks', [])) != 1:
            raise ValueError('Runtime component, single track and scene mapping required')
        if not runtime.get('component_to_world_cm'):
            raise ValueError('Component world transform required (actor must not be applied twice)')
        q = runtime['tracks'][0]['query']
        _rigid_matrix(runtime['component_to_world_cm'])
        _rigid_matrix(q['track_to_component_column_matrix'])
        cache = [point[0]*100, point[2]*100, point[1]*100]
        ue = _apply(runtime['component_to_world_cm'], _apply(q['track_to_component_column_matrix'], cache))
        return _inverse_point(scene_to_unreal_cm, ue)
    xy = rotate([point[0], -point[2]], yaw)
    return [spawn_xyz[0]+xy[0], spawn_xyz[1]+xy[1], spawn_xyz[2]+point[1]]


def mapping_for(payload, frame, playback=None, runtime=None):
    if runtime is None:
        return sample(payload, frame, playback)
    if len(runtime.get('tracks', [])) != 1:
        raise ValueError('Only one native track supported')
    q = runtime['tracks'][0]['query']
    if q['alpha'] > 1e-8 and runtime.get('interpolate_frames_cvar') != 1:
        raise ValueError('Native interpolation disabled')
    return sample(payload, frame, playback, runtime['cache_time_seconds'], q)


def root_at(payload, frame, spawn_xyz, yaw, playback=None, runtime=None, scene_to_unreal_cm=None):
    m = mapping_for(payload, frame, playback, runtime)
    p = source_point(payload, m)
    world = place_source(p, spawn_xyz, yaw, runtime, scene_to_unreal_cm)
    # Ground anchor is deliberately not the source translation Y or a pelvis.
    ground_source = list(p)
    ground_source[1] -= m['reference']['first'][1]
    ground = place_source(ground_source, spawn_xyz, yaw, runtime, scene_to_unreal_cm)
    return {'source_translation_world_m': world, 'ground_anchor_world_m': ground,
            'reference_point': 'NPZ_translation_XZ__initial_translation_Y_ground_anchor',
            'sampling': {k:v for k,v in m.items() if k != 'reference'}, 'proxy_contract': CONTRACT}


def skeleton_at(payload, frame, spawn_xyz, yaw, playback=None, runtime=None, scene_to_unreal_cm=None):
    m = mapping_for(payload, frame, playback, runtime)
    return {name: place_source(source_point(payload, m, name), spawn_xyz, yaw, runtime, scene_to_unreal_cm)
            for name in payload['joint_names']}


def timeline_frames(payload):
    opt = payload.get('_proxy_playback') or {}
    start = int(opt.get('frame_start', 0))
    end = int(opt.get('frame_end', reference(payload)['cache_count']-1))
    if start < 0 or end < start:
        raise ValueError('Invalid proxy timeline range')
    return range(start, end+1)


def world_root_frames(payload, spawn_xyz, yaw):
    out = []
    for frame in timeline_frames(payload):
        result = root_at(payload, frame, spawn_xyz, yaw)
        p = result['ground_anchor_world_m']
        out.append({'frame_index': frame, 'time_sec': frame/30, 'timeline_time_seconds': frame/30,
                    'world_x_m': p[0], 'world_y_m': p[1], 'world_z_m': p[2]-spawn_xyz[2],
                    'world_yaw_rad': yaw, 'proxy_contract': CONTRACT, 'sampling': result['sampling']})
    return out


def world_skeleton_frames(payload, spawn_xyz, yaw):
    return [{'frame_index': f, 'time_sec': f/30, 'timeline_time_seconds': f/30,
             'joints_m': skeleton_at(payload, f, spawn_xyz, yaw), 'proxy_contract': CONTRACT}
            for f in timeline_frames(payload)]
