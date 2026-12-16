"""Experimental single-rig repair for trusted Mesh Jig exports.

The original source and clips define all checks. Nothing is installed into a
project. Keep the candidate separate even when all sampled checks pass.
"""
import copy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import glb, rig, rig_look, rig_read, skin


def graph(doc, blob):
    """Weld seams inside one mesh node only. Keep the map back to exported vertices."""
    xyz, rows, faces, mapping = [], [], [], []
    names = rig_look.joint_names(doc)
    if not names or any(s['joints'] != doc['skins'][0]['joints'] for s in doc['skins']):
        raise ValueError('expected the shared joint order of a Mesh Jig export')
    offset = 0
    for node, world in glb.mesh_nodes(doc):
        vertex, dense, triangles, start = [], [], [], 0
        for p in doc['meshes'][doc['nodes'][node]['mesh']]['primitives']:
            a = p['attributes']
            v = glb.accessor(doc, blob, a['POSITION'])
            vertex.append(v @ world[:3, :3].T + world[:3, 3])
            j = glb.accessor(doc, blob, a['JOINTS_0']).astype(int)
            w = np.zeros((len(v), len(names)))
            np.add.at(w, (np.arange(len(v))[:, None], j), glb.accessor(doc, blob, a['WEIGHTS_0']))
            dense.append(w)
            idx = glb.accessor(doc, blob, p['indices']).astype(int) if 'indices' in p else np.arange(len(v))
            triangles.append(idx.reshape(-1, 3) + start)
            start += len(v)
        pts, weights = np.concatenate(vertex), np.concatenate(dense)
        _, first, ids = np.unique(pts.round(6), axis=0, return_index=True, return_inverse=True)
        ids = ids.ravel()
        if not np.allclose(weights[first][ids], weights, atol=1e-6):
            raise ValueError('seam copies have different weights')
        xyz.append(pts[first])
        rows.append(weights[first])
        faces.append(ids[np.concatenate(triangles)] + offset)
        mapping.extend(np.split(ids + offset, np.cumsum([len(v) for v in vertex])[:-1]))
        offset += len(first)
    tri = np.concatenate(faces)
    edges = np.stack([tri.ravel(), np.roll(tri, 1, axis=1).ravel()], axis=1)
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    return np.concatenate(xyz), np.concatenate(rows), edges[edges[:, 0] != edges[:, 1]], mapping


def pack(w, limit):
    """Stable tie break, with the same four slots as the GLB."""
    take = min(limit, w.shape[1])
    j = np.argsort(-w, axis=1, kind='stable')[:, :take]
    v = np.take_along_axis(w, j, 1)
    v = v / v.sum(axis=1, keepdims=True)
    return tuple(np.pad(x, ((0, 0), (0, 4-take))) for x in (j, v))


def truncate(w, limit):
    j, v = pack(w, limit)
    out = np.zeros_like(w)
    np.add.at(out, (np.arange(len(w))[:, None], j), v)
    return out


def export(asset, dest, weights, mapping, limit):
    if dest.exists():
        raise FileExistsError(dest)
    doc, raw = glb.read_glb(asset)
    before = copy.deepcopy(doc)
    data = bytearray(raw)
    j, w = pack(weights, limit)
    prims = [p for ni, _ in glb.mesh_nodes(doc) for p in doc['meshes'][doc['nodes'][ni]['mesh']]['primitives']]
    for p, ids in zip(prims, mapping, strict=True):
        a = p['attributes']
        a['JOINTS_0'] = rig.append_accessor(doc, data, j[ids], 'VEC4', 5123)
        a['WEIGHTS_0'] = rig.append_accessor(doc, data, w[ids], 'VEC4')
    rig.write_glb(dest, doc, data)
    saved, binary = glb.read_glb(dest)
    for key in ('animations', 'skins', 'nodes', 'scenes'):
        if saved[key] != before[key]:
            raise ValueError('changed animation or skeleton')
    if not binary.startswith(raw) or saved['accessors'][:len(before['accessors'])] != before['accessors']:
        raise ValueError('changed original data')


def transforms(doc, blob, spec, *, midpoints=False):
    """Root-relative motion on contract keys, or separately between them."""
    joints = doc['skins'][0]['joints']
    root = doc['skins'][0]['skeleton']
    bind = skin.worlds(doc)
    inverse = np.linalg.inv(np.stack([bind[j] for j in joints]))
    for clip, c in spec['clips'].items():
        count = round(c['seconds'] * spec.get('fps', 30))
        mats = []
        times = np.linspace(0, c['seconds'], count+1)
        if midpoints:
            times = (times[:-1]+times[1:])/2
        for t in times:
            pose = skin.sample(doc, blob, clip, t)
            relative = bind[root] @ np.linalg.inv(pose[root])
            mats.append((relative @ np.stack([pose[j] for j in joints]) @ inverse)[:, :3])
        yield clip, np.stack(mats)


def matrix(mats):
    return mats.transpose(1, 3, 0, 2).reshape(-1, len(mats)*3).copy()


def posed(pts, weights, mat):
    xyz = np.column_stack([pts, np.ones(len(pts))])
    basis = (weights[:, :, None]*xyz[:, None, :]).reshape(len(pts), -1)
    return (basis @ mat).reshape(len(pts), -1, 3)


def relax(pts, weights, edges, mats, target, limit, rounds=35, minimum=None):
    """On overlong edges, blend endpoint assignments toward each other.

    With identical weights at the two ends, a blend of rigid transforms
    cannot lengthen an edge. Update both ends together and average competing
    proposals at shared vertices. Recheck incident edges after each update.
    """
    w = weights.copy()
    a, b = edges.T
    base = np.linalg.norm(pts[a]-pts[b], axis=1)
    targets = np.broadcast_to(target, base.shape)
    active = np.flatnonzero((base > 1e-8) & (abs(w[a]-w[b]).max(axis=1) > 1e-6))
    mat = matrix(mats)
    for _ in range(rounds):
        if not len(active):
            break
        use, ends = np.unique(edges[active], return_inverse=True)
        x, y = ends.reshape(-1, 2).T
        p = posed(pts[use], w[use], mat)
        delta = p[x]-p[y]
        squared = np.einsum('ijk,ijk->ij', delta, delta)
        peak = np.sqrt(squared.max(axis=1))/base[active]
        cap = targets[active]
        blend = np.maximum(peak-cap, 0)/np.maximum(peak-1., 1e-8)
        if minimum is not None:
            # The same two weights on both ends approximate a rigid connection.
            # Re-evaluate each iteration, as a blended rotation can still compress.
            least = np.sqrt(squared.min(axis=1))/base[active]
            short = np.maximum(minimum[active]-least, 0)/np.maximum(1.-least, 1e-8)
            blend = np.maximum(blend, short)
        bad = (peak > cap + .001)
        if minimum is not None:
            bad |= least < minimum[active] - .001
        if not bad.any():
            break
        u, v = edges[active[bad]].T
        factor = .48*blend[bad]
        change = (w[v]-w[u])*factor[:, None]
        update = np.zeros_like(w)
        np.add.at(update, u, change)
        np.add.at(update, v, -change)
        degree = np.bincount(np.r_[u, v], minlength=len(w))
        hit = degree > 0
        w[hit] = truncate(w[hit]+update[hit]/degree[hit, None], limit)
        active = np.flatnonzero((hit[a] | hit[b]) & (base > 1e-8))
    return w


def close_pairs(pts, edges, w):
    """Collapse weight differences on tiny connected bevels, never across a gap."""
    lengths = np.linalg.norm(pts[edges[:, 0]]-pts[edges[:, 1]], axis=1)
    if not len(edges):
        return w
    small = edges[lengths < .04*np.median(lengths)]
    group = rig_read.labels(len(pts), *small.T)
    _, ids, count = np.unique(group, return_inverse=True, return_counts=True)
    average = np.zeros((len(count), w.shape[1]))
    np.add.at(average, ids, w)
    return (average/count[:, None])[ids]


def jaw_branches(pts, edges, weights, names, hinge):
    """Optional two-layer jaw heuristic. Model faces glTF -Z and the lower branch opens down."""
    depth = hinge[2]-pts[:, 2]
    reach = depth.max()
    front = depth > .12*reach
    pairs = edges[front[edges].all(axis=1)]
    if reach <= 0 or not len(pairs):
        return weights
    groups = rig_read.labels(len(pts), *pairs.T)
    ids, counts = np.unique(groups[pairs.ravel()], return_counts=True)
    if len(ids) < 2:
        return weights
    big = ids[np.argsort(-counts, kind='stable')[:2]]
    lower, upper = sorted(big, key=lambda k: pts[groups == k, 1].mean())
    jaw, head = names.index('Jaw'), names.index('Head')
    assign = np.full(len(pts), -1)
    for group, bone in ((lower, jaw), (upper, head)):
        mask = groups == group
        if weights[mask][:, [jaw, head]].sum(axis=1).mean() < .7:
            return weights
        assign[mask] = bone
    # Small tooth pieces should follow a single jaw, without bridging the mouth.
    skin_points = np.flatnonzero(assign >= 0)
    for group in ids:
        if group in big:
            continue
        mask = groups == group
        if weights[mask][:, [jaw, head]].sum(axis=1).mean() < .95:
            continue
        center = pts[mask].mean(axis=0)
        nearest = skin_points[np.linalg.norm(pts[skin_points]-center, axis=1).argmin()]
        assign[mask] = assign[nearest]
    hit = assign >= 0
    mix = np.clip((depth[hit]/reach-.12)/.4, 0, 1)[:, None]
    result = weights.copy()
    result[hit] = weights[hit]*(1-mix) + np.eye(len(names))[assign[hit]]*mix
    return result


def travel(pts, old, new, names, motion):
    """RMS excursion in original dominant-bone regions, independent of world travel."""
    owner = old.argmax(axis=1)
    floor = .005*np.linalg.norm(np.ptp(pts, axis=0))
    regions = [(n, owner == k) for k, n in enumerate(names) if (owner == k).sum() >= 4]
    flags = []
    for clip, mats in motion.items():
        mat = matrix(mats)
        def rms(w):
            delta = posed(pts, w, mat)-pts[:, None, :]
            return np.einsum('ijk,ijk->i', delta, delta)/len(mats)
        before, after = rms(old), rms(new)
        for name, mask in regions:
            x, y = np.sqrt([before[mask].mean(), after[mask].mean()])
            if x >= floor and y < .90*x:
                flags.append([clip, name, round(1000*x, 2), round(1000*y, 2)])
    return flags


def node_ids(doc, mapping, count):
    owners = np.empty(count, int)
    prim = 0
    for ni, _ in glb.mesh_nodes(doc):
        for _ in doc['meshes'][doc['nodes'][ni]['mesh']]['primitives']:
            owners[mapping[prim]] = ni
            prim += 1
    return owners


def tethers(doc, mapping, pts, w, probes, seed=None):
    """Budget additional movement in metres across separate mesh nodes.

    Skip pairs that were already sliding. Preserve the original range of
    motion and allow a 4 mm margin above the original maximum distance.
    """
    from scipy.spatial import cKDTree
    owner = node_ids(doc, mapping, len(pts))
    pairs = cKDTree(pts).query_pairs(.035, output_type='ndarray')
    pairs = np.unique(pairs[owner[pairs[:, 0]] != owner[pairs[:, 1]]], axis=0)
    if not len(pairs):
        return pairs, np.empty(0), np.empty(0)
    use, idx = np.unique(pairs, return_inverse=True)
    a, b = idx.reshape(-1, 2).T
    sample = posed(pts[use], w[use], matrix(probes))
    base = np.linalg.norm(pts[use[a]]-pts[use[b]], axis=1)
    lengths = np.linalg.norm(sample[a]-sample[b], axis=2)
    keep = (abs(lengths-base[:, None]).max(axis=1) < .015) & (base > 1e-8)
    if seed is not None and seed is not w:
        # Layers close at rest can belong to opposite branches after a split.
        changed = abs(seed-w).sum(axis=1) > 1e-6
        opposite = abs(seed[use[a]]-seed[use[b]]).sum(axis=1) > 1.
        keep &= ~(opposite & (changed[use[a]] | changed[use[b]]))
    cap = np.maximum(base, lengths.max(axis=1)) + .004
    floor = np.maximum(0, np.minimum(base, lengths.min(axis=1)) - .006)
    return pairs[keep], cap[keep]/base[keep], floor[keep]/base[keep]


def jaw_at_risk(pts, edges, w, names, probes, target):
    region = w[:, [names.index('Head'), names.index('Jaw')]].sum(axis=1) > .9
    pairs = edges[region[edges].all(axis=1)]
    if not len(pairs):
        return False
    use, idx = np.unique(pairs, return_inverse=True)
    a, b = idx.reshape(-1, 2).T
    sample = posed(pts[use], w[use], matrix(probes))
    d0 = np.linalg.norm(pts[use[a]]-pts[use[b]], axis=1)
    return bool((np.linalg.norm(sample[a]-sample[b], axis=2).max(axis=1) > target*d0).any())


def attachments(doc, blob, candidate, motion):
    """Independent warning for new separation at existing rig_read contact probes."""
    sampling = skin.TriangleSampler(doc, blob)
    rest = sampling.triangles()
    nodes = rig_read.triangle_nodes(doc)
    old = rig_look.corner_weights(doc, blob)
    new = rig_look.corner_weights(*glb.read_glb(candidate))
    probes = rig_read.resting(rest, nodes)
    for pair, group in rig_read.touching(rest, nodes).items():
        probes['/'.join(pair)] = group
    distances = {}
    for part, (a, b, d0) in probes.items():
        ids = np.vstack((a, b)).T
        key = tuple(ids)
        pts = rest[key]
        for clip, mats in motion.items():
            mat = matrix(mats)
            def gap(w):
                pa, pb = np.split(posed(pts, w[key], mat), 2)
                dist = np.linalg.norm(pa-pb, axis=2)
                return round(float(abs(dist-d0[:, None]).max()*1000), 2)
            distances.setdefault(part, {})[clip] = [gap(old), gap(new)]
    return distances


def new_gaps(distances):
    return [(part, clip, old, new) for part, clips in distances.items()
            for clip, (old, new) in clips.items()
            if new >= rig_read.WORN_SLIDES_MM and (old < rig_read.WORN_SLIDES_MM
                                                   or new-old >= rig_read.WORN_SLIDES_MM)]


def nearby_audit(doc, mapping, pts, original, repaired, motion):
    """All layers: report greater peak drift of initially co-moving contact pairs."""
    from scipy.spatial import cKDTree
    owner = node_ids(doc, mapping, len(pts))
    pairs = cKDTree(pts).query_pairs(.030, output_type='ndarray')
    pairs = pairs[owner[pairs[:, 0]] != owner[pairs[:, 1]]]
    if not len(pairs):
        return {}
    labels, groups = np.unique(np.sort(owner[pairs], axis=1), axis=0, return_inverse=True)
    groups = groups.ravel()
    stats = {}
    for n, (i, j) in enumerate(labels):
        sample = pairs[groups == n]
        indices, lookup = np.unique(sample, return_inverse=True)
        a, b = lookup.reshape(-1, 2).T
        dist = np.linalg.norm(pts[sample[:, 0]]-pts[sample[:, 1]], axis=1)
        peaks = np.zeros((2, len(sample)))
        for mats in motion.values():
            mat = matrix(mats)
            for k, w in enumerate([original, repaired]):
                frame = posed(pts[indices], w[indices], mat)
                for start in range(0, len(sample), 1024):
                    sl = slice(start, start+1024)
                    d = np.linalg.norm(frame[a[sl]]-frame[b[sl]], axis=2)
                    peaks[k, sl] = np.maximum(peaks[k, sl], abs(d-dist[sl, None]).max(axis=1))
        old, new = peaks*1000
        stable = old < rig_read.WORN_SLIDES_MM
        warning = stable & (new-old >= rig_read.WORN_SLIDES_MM)
        label = '/'.join(doc['nodes'][k].get('name', str(k)) for k in (i, j))
        if label in stats:
            label += f' ({i}, {j})'
        stats[label] = dict(pairs=len(old), stable=int(stable.sum()), flagged=int(warning.sum()),
                            max_rise_mm=round(float((new-old)[stable].max(initial=0)), 2))
    return stats


def evaluate(before, after, flags):
    lost = [k for k, c in before['clips'].items()
            if after['clips'][k]['max_displacement_mm'] < .95*c['max_displacement_mm']]
    return dict(stretch_clear=not any('stretch' in i for i in after['issues']),
                contract_clear=not after['issues'], lost=lost, regions=flags,
                screened=not (lost or flags or after['issues']))


def diagnose(doc, blob, asset, candidate, spec, baseline):
    """Track the original worst edge on the failed clip, in the builder's axes."""
    clip = max(baseline['clips'], key=lambda k: baseline['clips'][k]['max_edge_ratio'])
    duration = spec['clips'][clip]['seconds']
    count = round(duration*spec.get('fps', 30))
    from . import render
    rest = render.load(asset).tris
    base = np.linalg.norm(rest-np.roll(rest, 1, axis=1), axis=2)
    sampler = skin.TriangleSampler(doc, blob)
    best = -1.
    for t in np.linspace(0, duration, count+1):
        frame = sampler.triangles(clip, t)
        lengths = np.linalg.norm(frame-np.roll(frame, 1, axis=1), axis=2)
        ratio = np.divide(lengths, base, out=np.ones_like(base), where=base > 1e-8)
        if ratio.max() > best:
            best = float(ratio.max())
            i, j = map(int, np.unravel_index(ratio.argmax(), ratio.shape))
            when = float(t)
    if not np.isclose(best, baseline['clips'][clip]['max_edge_ratio'], atol=1e-8, rtol=0):
        raise ValueError('recorded stretch does not match the supplied file')
    ids = [(j-1) % 3, j]
    after = skin.TriangleSampler(*glb.read_glb(candidate))
    points = after.triangles(clip, when)[i, ids]
    names = rig_look.joint_names(doc)

    def describe(s):
        rows = rig_look.corner_weights(s.doc, s.blob)[i, ids]
        return [{name: float(v) for name, v in zip(names, row) if v > 0} for row in rows]

    return dict(clip=clip, seconds=when, node=str(rig_read.triangle_nodes(doc)[i]),
                triangle=i, corners=ids, rest_xyz_m=rig.to_blender(rest[i, ids]).tolist(),
                rest_mm=float(base[i, j]*1000), before_mm=float(best*base[i, j]*1000),
                after_mm=float(np.linalg.norm(points[0]-points[1])*1000),
                before_weights=describe(sampler), after_weights=describe(after))


def midpoint_audit(doc, blob, spec, candidate):
    """Check intermediate poses on the candidate. Only floor fitting uses half poses."""
    pts, old, _, mapping = graph(doc, blob)
    geometry = skin.TriangleSampler(*glb.read_glb(candidate))
    _, new, _, _ = graph(geometry.doc, geometry.blob)
    motion = dict(transforms(doc, blob, spec, midpoints=True))
    near = nearby_audit(doc, mapping, pts, old, new, motion)
    gaps = attachments(doc, blob, candidate, motion)
    rest = geometry.triangles()
    base = np.linalg.norm(rest-np.roll(rest, 1, axis=1), axis=2)
    area = np.linalg.norm(np.cross(rest[:, 1]-rest[:, 0], rest[:, 2]-rest[:, 0]), axis=1)
    ground = float(rest[:, :, 1].min())
    warnings = []
    for clip, c in spec['clips'].items():
        ratio, share, drop = 0., 0., 0.
        count = len(motion[clip])
        for t in (np.arange(count)+.5)*c['seconds']/count:
            frame = geometry.triangles(clip, t)
            lengths = np.linalg.norm(frame-np.roll(frame, 1, axis=1), axis=2)
            scale = np.divide(lengths, base, out=np.ones_like(base), where=base > 1e-8)
            ratio = max(ratio, float(scale.max()))
            share = max(share, float(area[(scale > 1.5).any(axis=1)].sum()/max(area.sum(), 1e-12)))
            drop = max(drop, 1000*(ground-float(frame[:, :, 1].min())))
        for key, value in [('max_edge_ratio', ratio), ('stretch_area_max', share), ('ground_drop_mm_max', drop)]:
            if key in c and value > c[key]:
                warnings.append([clip, key, value])
    return dict(frames=sum(map(len, motion.values())), proximity=near, gaps=new_gaps(gaps),
                excursions=warnings, flagged=sum(v['flagged'] for v in near.values()))


def sample_floor(path, spec, subdivisions=4):
    """Signed millimetres below the rest surface. Positive means penetration."""
    geo = skin.TriangleSampler(*glb.read_glb(path))
    floor = geo.triangles()[:, :, 1].min()
    result = {}
    for name, c in spec['clips'].items():
        if 'ground_drop_mm_max' in c:
            count = round(c['seconds']*spec.get('fps', 30))
            times = np.linspace(0, c['seconds'], subdivisions*count+1)
            result[name] = np.array([1000*(floor-geo.triangles(name, t)[:, :, 1].min())
                                     for t in times])
    return result


def sole_weights(pts, weights, edges, heads):
    """Find connected soles with a clear local driver. Preserve ankle blends."""
    level = pts[:, 1].min()
    height = np.ptp(pts[:, 1])
    if height < 1e-6:
        return weights.copy()
    low = pts[:, 1] <= level + .10*height
    pairs = edges[low[edges].all(axis=1)]
    labels = rig_read.labels(len(pts), *pairs.T)
    high = heads[:, 1] > level + .40*height
    new = weights.copy()
    for group in np.unique(labels[pts[:, 1] <= level + .005*height]):
        ids = np.flatnonzero(labels == group)
        if len(ids) < 4:
            continue
        mean = weights[ids].mean(axis=0)
        driver = mean.argmax()
        if mean[driver] < .75 or heads[driver, 1] > level + .15*height:
            continue
        distant = np.ix_(ids, high)
        new[ids, driver] += weights[distant].sum(axis=1)
        new[distant] = 0
    return new


def arc_keys(times, values, drops, limit):
    """Fit the arc through end, middle and end. Leave every authored key intact."""
    if len(drops) != 2*len(times)-1 or np.any(drops[::2] > limit):
        raise ValueError('expected passing keys and one intermediate sample per interval')
    out_t, out_v = [], []
    for i, t in enumerate(times):
        out_t.append(t)
        out_v.append(values[i])
        if i == len(times)-1 or drops[2*i+1] <= limit:
            continue
        a, mid, b = drops[2*i:2*i+3]
        for u in np.arange(1, 8)/8:
            chord = (1-u)*a + u*b
            depth = chord + 4*u*(1-u)*(mid-(a+b)/2)
            # If either endpoint already sinks, leave its share unchanged.
            lift = max(0., depth - (1-u)*max(a, 0.) - u*max(b, 0.))
            pos = (1-u)*values[i] + u*values[i+1]
            pos[1] += lift/1000
            out_t.append((1-u)*t + u*times[i+1])
            out_v.append(pos)
    return np.array(out_t), np.array(out_v)


def ground_pass(asset, dest, spec, fit):
    """fit contains only keys and half poses. Do not combine the two interventions."""
    if dest.exists():
        raise FileExistsError(dest)
    limits = {k: spec['clips'][k]['ground_drop_mm_max'] for k in fit}
    failing = [k for k, d in fit.items() if d.max() > limits[k]]
    if not failing:
        dest.write_bytes(asset.read_bytes())
        return 'unchanged'
    doc, blob = glb.read_glb(asset)
    if any(fit[k][::2].max() > limits[k] for k in failing):
        pts, weights, edges, mapping = graph(doc, blob)
        bind = skin.worlds(doc)
        heads = np.array([bind[j][:3, 3] for j in doc['skins'][0]['joints']])
        new = sole_weights(pts, weights, edges, heads)
        export(asset, dest, new, mapping, spec.get('max_influences', 4))
        return 'sole'

    root = doc['skins'][0]['skeleton']
    if (root not in doc['scenes'][doc.get('scene', 0)]['nodes']
            or any(s['skeleton'] != root for s in doc['skins'])):
        raise ValueError('expected one top-level skeleton')
    data = bytearray(blob)
    for k in failing:
        anim = next(a for a in doc['animations'] if a['name'] == k)
        target = {'node': root, 'path': 'translation'}
        channel, = [ch for ch in anim['channels'] if ch['target'] == target]
        sampler = anim['samplers'][channel['sampler']]
        times = glb.accessor(doc, blob, sampler['input']).ravel()
        values = glb.accessor(doc, blob, sampler['output'])
        expected = np.linspace(0, spec['clips'][k]['seconds'], len(fit[k])//2+1)
        if (sampler.get('interpolation', 'LINEAR') != 'LINEAR' or len(times) != len(expected)
                or not np.allclose(times, expected, rtol=0, atol=1e-6)):
            raise ValueError('expected uniform LINEAR root translation')
        t, v = arc_keys(times, values, fit[k], limits[k])
        channel['sampler'] = len(anim['samplers'])
        anim['samplers'].append(dict(input=rig.append_accessor(doc, data, t, 'SCALAR'),
                                     output=rig.append_accessor(doc, data, v, 'VEC3'),
                                     interpolation='LINEAR'))
    rig.write_glb(dest, doc, data)
    return 'arc'


def stretch_pass(asset, dest, spec, baseline, split_jaw):
    """Bind nearby moving layers while relaxing overlong edges, then prioritize real edges."""
    doc, blob = glb.read_glb(asset)
    pts, original, edges, mapping = graph(doc, blob)
    names = rig_look.joint_names(doc)
    motion = dict(transforms(doc, blob, spec))
    limit = spec.get('max_influences', 4)
    probes = np.concatenate([v[np.unique(np.r_[0:len(v):5, len(v)-1])] for v in motion.values()])
    area = any('surface area' in i for i in baseline['issues'])
    ceiling = min(c.get('max_edge_ratio', float('inf')) for c in spec['clips'].values())
    target = 1.43 if area else max(1., .91*ceiling)
    seed = original
    if split_jaw and 'Head' in names and 'Jaw' in names and any(
            jaw_at_risk(pts, edges, original, names, mats[::5],
                        spec['clips'][k].get('max_edge_ratio', float('inf')))
            for k, mats in motion.items()):
        joint = doc['skins'][0]['joints'][names.index('Jaw')]
        seed = jaw_branches(pts, edges, original, names, skin.worlds(doc)[joint][:3, 3])
    links, bounds, lows = tethers(doc, mapping, pts, original, probes, seed)
    constraints = np.vstack([edges, links])
    caps = np.r_[np.full(len(edges), 1.43 if seed is not original else target), bounds]
    floors = np.r_[np.zeros(len(edges)), lows]
    w = relax(pts, truncate(seed, limit), constraints, probes, caps, limit, rounds=55, minimum=floors)
    w = truncate(close_pairs(pts, edges, w), limit)
    if np.isfinite(ceiling):
        w = relax(pts, w, edges, probes, max(1., .94*ceiling), limit)
    export(asset, dest, w, mapping, limit)
    return seed is not original


def inspect_candidate(source, asset, candidate, spec, before, floor_before):
    """Recheck the written GLB against the original contract, including unfitted poses."""
    after = rig.check(source, candidate, spec)
    doc, blob = glb.read_glb(asset)
    pts, old, _, mapping = graph(doc, blob)
    _, new, _, _ = graph(*glb.read_glb(candidate))
    # Corrections to root translation cancel in root-relative comparisons.
    motion = dict(transforms(doc, blob, spec))
    flags = travel(pts, old, new, rig_look.joint_names(doc), motion)
    checks = evaluate(before, after, flags)
    near = nearby_audit(doc, mapping, pts, old, new, motion)
    gaps = new_gaps(attachments(doc, blob, candidate, motion))
    mid = midpoint_audit(doc, blob, spec, candidate)
    floor = {}
    warnings = []
    for k, d in sample_floor(candidate, spec).items():
        limit = spec['clips'][k]['ground_drop_mm_max']
        extra = float(np.max(np.maximum(-d, 0) - np.maximum(-floor_before[k], 0)))
        floor[k] = dict(before_mm=float(floor_before[k].max()), after_mm=float(d.max()),
                        quarter_mm=float(d[1::2].max()), extra_clearance_mm=extra, limit_mm=limit)
        if d.max() > limit:
            warnings.append(f'{k} exceeds the floor limit')
        if extra > 5:
            warnings.append(f'{k} gained over 5 mm clearance')
    if after['issues']:
        warnings.append('contract failed')
    if checks['lost'] or flags:
        warnings.append('reduced motion')
    if gaps or any(v['flagged'] for v in near.values()) or mid['flagged'] or mid['gaps']:
        warnings.append('possible attachment drift')
    if mid['excursions']:
        warnings.append('between-frame excursions')
    if len(list(glb.mesh_nodes(doc))) > 1 and not all(
            any(v['stable'] for v in pairs.values()) for pairs in (near, mid['proximity'])):
        warnings.append('no stable cross-node pair to check')
    return dict(before=before, after=after, motion=checks, proximity=near,
                contact_warnings=gaps, midpoints=mid, floor=floor, warnings=warnings,
                changed_vertices=int((abs(old-new).max(axis=1) > 1e-5).sum()),
                original_peak=diagnose(doc, blob, asset, candidate, spec, before))


def run(source, asset, spec, out, *, split_jaw=False):
    """Write a new directory only after all checks have run. Never replace a delivery."""
    if out.exists():
        raise ValueError('choose a new repair output directory')
    try:
        from scipy.spatial import cKDTree  # noqa: F401
    except ImportError as exc:
        raise ValueError('rig-repair requires SciPy. Install the repair extra with pip install ".[repair]"') from exc
    rig.contract(spec)
    if any(round(c["seconds"] * spec.get("fps", 30)) < 1 for c in spec["clips"].values()):
        raise ValueError("each repair clip must span at least one frame")
    if spec.get('rigid'):
        raise ValueError('rig-repair requires a blended rig contract')
    before = rig.check(source, asset, spec)
    eligible = ('excessive edge stretching', 'too much surface area stretches', 'pose sinks below its rest ground')
    other = [s for s in before['issues'] if not s.partition(': ')[2].startswith(eligible)]
    if other:
        raise ValueError('resolve unsupported issues first: ' + ' / '.join(other))
    stretch = any('stretch' in s.partition(': ')[2] for s in before['issues'])
    floor_before = sample_floor(asset, spec)
    with TemporaryDirectory(dir=out.parent) as folder:
        intermediate = asset
        split = False
        if stretch:
            intermediate = Path(folder)/'weights.glb'
            split = stretch_pass(asset, intermediate, spec, before, split_jaw)
        drops = sample_floor(intermediate, spec, 2) if stretch else {k: d[::2] for k, d in floor_before.items()}
        candidate = Path(folder)/'candidate.glb'
        ground = ground_pass(intermediate, candidate, spec, drops)
        result = inspect_candidate(source, asset, candidate, spec, before, floor_before)
        data = candidate.read_bytes()
        result.update(stretch_pass=stretch, jaw_split=split, ground_pass=ground,
                      input_sha256=hashlib.sha256(asset.read_bytes()).hexdigest(),
                      output_sha256=hashlib.sha256(data).hexdigest())
        report = json.dumps(result, indent=2, allow_nan=False)
    out.mkdir()
    with (out/'candidate.glb').open('xb') as stream:
        stream.write(data)
    with (out/'report.json').open('x', encoding='utf-8') as stream:
        stream.write(report + '\n')
    return result


def command(a):
    try:
        spec = json.loads(a.contract.read_bytes())
        result = run(a.source, a.rig, spec, a.out, split_jaw=a.split_jaw)
    except (OSError, KeyError, IndexError, TypeError, np.linalg.LinAlgError) as exc:
        raise ValueError(f'cannot repair this export: {exc}') from exc
    print(f"Candidate for visual review in {a.out}. Check report.json before using it.")
    print(f"Changed vertices {result['changed_vertices']}, ground pass {result['ground_pass']}")
    for issue in result['warnings'] + result['after']['issues']:
        print('- ' + issue)
    return int(bool(result['warnings']))


def add_command(subs):
    parser = subs.add_parser('rig-repair', help='experimental repair of a trusted Mesh Jig rig')
    for name in ('source', 'rig', 'contract', 'out'):
        parser.add_argument('--'+name, type=Path, required=True,
                            help='new output directory' if name == 'out' else None)
    parser.add_argument('--split-jaw', action='store_true',
                        help='allow the two-layer Head/Jaw heuristic for forward-facing snouts')
    parser.set_defaults(fn=command)
