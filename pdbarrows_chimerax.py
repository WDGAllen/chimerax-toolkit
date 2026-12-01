"""ChimeraX command for drawing sequence-matched displacement arrows.

Install in a ChimeraX session with::

    runscript /path/to/pdbarrows_chimerax.py

Then use, for example::

    pdbarrows #1/A #2/A start 1247 end 1345 maxdistance 12 output arrows.bild
"""

from chimerax.core.commands import CmdDesc, StringArg, IntArg, FloatArg, register, run
import csv
import math
import numpy as np


AA = {
    'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C','GLN':'Q','GLU':'E',
    'GLY':'G','HIS':'H','ILE':'I','LEU':'L','LYS':'K','MET':'M','PHE':'F',
    'PRO':'P','SER':'S','THR':'T','TRP':'W','TYR':'Y','VAL':'V',
}

# Default scheme from the notebook. Ranges refer to source-chain residue numbers.
DEFAULT_COLOR_MAP = (
    (1000, 1650, '#b75f8f'), (1651, 1932, '#445d89'),
    (1933, 2245, '#71bcd6'), (2246, 2569, '#9ac28c'),
    (2570, 3244, '#f9cc77'), (3245, 3706, '#e59658'),
    (3707, 3998, '#d7634c'), (3999, 4308, '#999999'),
)


def _chain(session, spec):
    """Resolve one #model/chain without depending on selection state."""
    try:
        model_id, chain_id = spec.rsplit('/', 1)
        model_id = tuple(int(x) for x in model_id.lstrip('#').split('.'))
    except Exception:
        raise ValueError("chain must look like #1/A")
    models = [m for m in session.models.list() if tuple(m.id) == model_id]
    if not models:
        raise ValueError("no open model %s" % model_id)
    for chain in getattr(models[0], 'chains', []):
        if chain.chain_id == chain_id:
            return chain
    raise ValueError("model %s has no chain %s" % (model_id, chain_id))


def _split_selector(value):
    """Expand A,B and A-B syntax (used for model IDs or chain IDs)."""
    result = []
    for part in value.split(','):
        if '-' in part:
            left, right = part.split('-', 1)
            if left.isdigit() and right.isdigit():
                result.extend(str(x) for x in range(int(left), int(right) + 1))
            elif len(left) == len(right) == 1:
                result.extend(chr(x) for x in range(ord(left), ord(right) + 1))
            else:
                result.append(part)
        else:
            result.append(part)
    return result


def _chains(session, spec):
    """Resolve #1/A,B, #1/A-B, #1-3/A, and combinations thereof."""
    try:
        model_part, chain_part = spec.lstrip('#').split('/', 1)
    except ValueError:
        raise ValueError("chain must look like #1/A or #1/A,B")
    chains = []
    for model_id in _split_selector(model_part):
        for chain_id in _split_selector(chain_part):
            chains.append(_chain(session, '#%s/%s' % (model_id, chain_id)))
    return chains


def _ca_residues(chain):
    out = []
    for residue in chain.residues:
        # Some ChimeraX models contain None placeholders for unresolved or
        # otherwise incomplete residues.
        if residue is None:
            continue
        ca = next((a for a in residue.atoms if a.name == 'CA'), None)
        if ca is not None:
            out.append((residue, ca, AA.get(residue.name.upper(), 'X')))
    return out


def _hex_color(color):
    """Convert ChimeraX Color/array color values to a BILD RGB hex string."""
    try:
        values = list(color.rgba)[:3]
    except AttributeError:
        try:
            values = list(color)[:3]
        except TypeError:
            return '#ffffff'
    if not values:
        return '#ffffff'
    # ChimeraX colors are normally uint8, but tolerate normalized floats too.
    if max(values) <= 1:
        values = [round(v * 255) for v in values]
    return '#%02x%02x%02x' % tuple(max(0, min(255, round(v))) for v in values)


def _average_atom_color(a1, a2):
    """Average the visible RGB colors of two matched C-alpha atoms."""
    try:
        c1 = list(a1.color.rgba)[:3]
        c2 = list(a2.color.rgba)[:3]
    except AttributeError:
        c1 = list(a1.color)[:3]
        c2 = list(a2.color)[:3]
    # Color arrays may be normalized floats or 8-bit integers.
    if max(c1 + c2) <= 1:
        c1 = [v * 255 for v in c1]
        c2 = [v * 255 for v in c2]
    return _hex_color([(x + y) / 2 for x, y in zip(c1, c2)])


def _mean_atom_color(pairs):
    """Average RGB across both C-alpha atoms in a residue-pair block."""
    colors = []
    for a1, a2 in pairs:
        for atom in (a1, a2):
            try:
                rgb = list(atom.color.rgba)[:3]
            except AttributeError:
                rgb = list(atom.color)[:3]
            if max(rgb) <= 1:
                rgb = [v * 255 for v in rgb]
            colors.append(rgb)
    return _hex_color(np.mean(colors, axis=0))


def _align(a, b):
    """Global Needleman-Wunsch alignment; returns aligned index pairs."""
    n, m = len(a), len(b)
    gap, match, mismatch = -2, 2, -1
    score = [[0]*(m+1) for _ in range(n+1)]
    for i in range(1, n+1): score[i][0] = score[i-1][0] + gap
    for j in range(1, m+1): score[0][j] = score[0][j-1] + gap
    for i in range(1, n+1):
        for j in range(1, m+1):
            score[i][j] = max(score[i-1][j-1] + (match if a[i-1][2] == b[j-1][2] else mismatch),
                              score[i-1][j] + gap, score[i][j-1] + gap)
    pairs = []
    i, j = n, m
    while i or j:
        if i and j and score[i][j] == score[i-1][j-1] + (match if a[i-1][2] == b[j-1][2] else mismatch):
            if a[i-1][2] != 'X' and b[j-1][2] != 'X': pairs.append((i-1, j-1))
            i -= 1; j -= 1
        elif i and score[i][j] == score[i-1][j] + gap:
            i -= 1
        else:
            j -= 1
    return reversed(pairs)


def pdbarrows(session, source, target, start=None, end=None, maxdistance=12.0,
              color=None, radius=0.2, head_radius=0.4, rho=0.5,
              scale=1.0, every=1, large=1.0,
              output='pdbarrows.bild'):
    try:
        if every < 1:
            raise ValueError('every must be a positive integer')
        if large <= 0:
            raise ValueError('large must be greater than zero')
        radius *= large
        head_radius *= large
        sources, targets = _chains(session, source), _chains(session, target)
        if len(sources) != len(targets):
            raise ValueError('source and target selectors expand to different numbers '
                             'of chains (%d versus %d)' % (len(sources), len(targets)))
        arrow_blocks = []
        qualifying_count = 0
        for c1, c2 in zip(sources, targets):
            r1, r2 = _ca_residues(c1), _ca_residues(c2)
            matched = []
            for i, j in _align(r1, r2):
                res1, a1, _ = r1[i]
                res2, a2, _ = r2[j]
                number = res1.number
                if (start is None or number >= start) and (end is None or number <= end):
                    p, q = a1.scene_coord, a2.scene_coord
                    d = ((p[0]-q[0])**2 + (p[1]-q[1])**2 + (p[2]-q[2])**2) ** 0.5
                    if d <= maxdistance:
                        matched.append((res1.number, res2.number, p, q, a1, a2))
            qualifying_count += len(matched)
            runs, current = [], []
            for item in matched:
                if current and (item[0] != current[-1][0] + 1 or
                                item[1] != current[-1][1] + 1):
                    runs.append(current)
                    current = []
                current.append(item)
            if current:
                runs.append(current)
            arrow_blocks.extend(block for sequence_run in runs
                                for i in range(0, len(sequence_run) - every + 1, every)
                                for block in (sequence_run[i:i + every],))
    except ValueError as e:
        session.logger.error(str(e)); return
    with open(output, 'w') as f:
        for block in arrow_blocks:
            p = np.mean([item[2] for item in block], axis=0)
            vector = np.mean([item[3] - item[2] for item in block], axis=0)
            q = p + scale * vector
            arrow_color = color if color else _mean_atom_color(
                [(item[4], item[5]) for item in block])
            f.write('.color %s\n' % arrow_color)
            f.write('.arrow %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f\n' %
                    (p[0], p[1], p[2], q[0], q[1], q[2], radius, head_radius, rho))
    run(session, 'open "%s"' % output.replace('"', '\\"'))
    session.logger.info('PDBArrows: wrote %d arrows from %d qualifying residues '
                        '(every %d) to %s' %
                        (len(arrow_blocks), qualifying_count, every, output))


def _volume(session, spec):
    """Resolve an open volume model by its ChimeraX model ID (for example #3)."""
    try:
        model_id = tuple(int(x) for x in spec.lstrip('#').split('.'))
    except Exception:
        raise ValueError("map must be an open volume model ID such as #3")
    matches = [m for m in session.models.list()
               if tuple(getattr(m, 'id', ())) == model_id and hasattr(m, 'data')
               and hasattr(m.data, 'matrix')]
    if not matches:
        raise ValueError("no open volume map %s" % spec)
    return matches[0]


def _sample_volume(volume, scene_point):
    """Trilinearly sample a volume at a scene-coordinate point; None if outside."""
    # Volume grid coordinates are local to the map model; scene coordinates
    # include its current placement, so invert that placement before sampling.
    point = volume.scene_position.inverse() * scene_point
    ijk = volume.data.xyz_to_ijk(point)
    size = volume.data.size  # i, j, k
    if any(float(ijk[a]) < 0 or float(ijk[a]) > size[a] - 1 for a in range(3)):
        return None
    i0, j0, k0 = (int(math.floor(float(v))) for v in ijk)
    i1, j1, k1 = (min(i0 + 1, size[0] - 1), min(j0 + 1, size[1] - 1),
                  min(k0 + 1, size[2] - 1))
    fi, fj, fk = (float(ijk[0]) - i0, float(ijk[1]) - j0, float(ijk[2]) - k0)
    matrix = volume.data.matrix((i0, j0, k0), (i1-i0+1, j1-j0+1, k1-k0+1))
    value = 0.0
    for dk, wk in ((0, 1-fk), (1, fk)):
        for dj, wj in ((0, 1-fj), (1, fj)):
            for di, wi in ((0, 1-fi), (1, fi)):
                value += float(matrix[min(dk, k1-k0), min(dj, j1-j0),
                                      min(di, i1-i0)]) * wi * wj * wk
    return value


def _sample_backbone_tube(volume, residue, radius):
    """Average grid voxels within radius of the residue's CA/C atoms."""
    atoms = [a for name in ('CA', 'C')
             for a in residue.atoms if a.name == name]
    if not atoms:
        return None, ''

    # Convert atom centers from scene coordinates to map-local xyz, then bound
    # their union of spheres in grid-index space. The inverse grid transform
    # gives the correct bounds even for rotated or skewed maps.
    scene_to_map = volume.scene_position.inverse()
    centers = [np.asarray(scene_to_map * a.scene_coord, dtype=float) for a in atoms]
    data = volume.data
    centers_ijk = [np.asarray(data.xyz_to_ijk(c), dtype=float) for c in centers]
    xyz_to_ijk = data.xyz_to_ijk_transform.matrix
    ijk_to_xyz = data.ijk_to_xyz_transform.matrix
    extent = radius * np.linalg.norm(xyz_to_ijk[:, :3], axis=1)
    size = data.size
    low = np.maximum(0, np.floor(np.min(centers_ijk, axis=0) - extent).astype(int))
    high = np.minimum(np.asarray(size) - 1,
                      np.ceil(np.max(centers_ijk, axis=0) + extent).astype(int))
    if np.any(high < low):
        return None, ','.join(a.name for a in atoms)

    i0, j0, k0 = (int(v) for v in low)
    ni, nj, nk = (int(high[a] - low[a] + 1) for a in range(3))
    values = data.matrix((i0, j0, k0), (ni, nj, nk))
    k, j, i = np.indices((nk, nj, ni), dtype=np.float32)
    ijk = np.stack((i + i0, j + j0, k + k0), axis=-1)
    xyz = np.matmul(ijk, ijk_to_xyz[:, :3].T) + ijk_to_xyz[:, 3]
    inside = np.zeros((nk, nj, ni), dtype=bool)
    radius_squared = radius * radius
    for center in centers:
        delta = xyz - center
        inside |= np.sum(delta * delta, axis=-1) <= radius_squared
    if not np.any(inside):
        return None, ','.join(a.name for a in atoms)
    return float(np.mean(values[inside])), ','.join(a.name for a in atoms)


def _moving_mean(values, window):
    """Centered mean, restricted to a contiguous run of matched residues."""
    radius = window // 2
    result = []
    for i, value in enumerate(values):
        if value is None:
            result.append(None)
            continue
        nearby = [v for v in values[max(0, i-radius):i+radius+1] if v is not None]
        result.append(sum(nearby) / len(nearby) if nearby else None)
    return result


def pdbarrows_density(session, source, target, source_map, target_map,
                      start=None, end=None, window=3,
                      method='tube', radius=2.0,
                      output='pdbarrows_density.csv'):
    """Write per-residue map samples and centered moving means."""
    try:
        if window < 1 or window % 2 != 1:
            raise ValueError('window must be a positive odd number (for example 3)')
        if method not in ('tube', 'ca'):
            raise ValueError("method must be 'tube' or 'ca'")
        if radius <= 0:
            raise ValueError('radius must be greater than zero')
        sources, targets = _chains(session, source), _chains(session, target)
        if len(sources) != len(targets):
            raise ValueError('source and target selectors expand to different numbers '
                             'of chains (%d versus %d)' % (len(sources), len(targets)))
        smap, tmap = _volume(session, source_map), _volume(session, target_map)
        rows = []
        for chain_index, (c1, c2) in enumerate(zip(sources, targets), 1):
            r1, r2 = _ca_residues(c1), _ca_residues(c2)
            matched = []
            for i, j in _align(r1, r2):
                res1, a1, _ = r1[i]
                res2, a2, _ = r2[j]
                number = res1.number
                if (start is not None and number < start) or (end is not None and number > end):
                    continue
                if method == 'tube':
                    v1, atoms1 = _sample_backbone_tube(smap, res1, radius)
                    v2, atoms2 = _sample_backbone_tube(tmap, res2, radius)
                else:
                    v1 = _sample_volume(smap, a1.scene_coord)
                    v2 = _sample_volume(tmap, a2.scene_coord)
                    atoms1 = atoms2 = 'CA'
                matched.append((res1, res2, v1, v2, atoms1, atoms2))
            # Split runs at source or target numbering gaps so smoothing does
            # not bridge unresolved residues or separate sequence segments.
            runs, current = [], []
            for item in matched:
                if current and (item[0].number != current[-1][0].number + 1 or
                                item[1].number != current[-1][1].number + 1):
                    runs.append(current); current = []
                current.append(item)
            if current:
                runs.append(current)
            for run_items in runs:
                av1 = _moving_mean([x[2] for x in run_items], window)
                av2 = _moving_mean([x[3] for x in run_items], window)
                for item, mean1, mean2 in zip(run_items, av1, av2):
                    res1, res2, v1, v2, atoms1, atoms2 = item
                    rows.append((chain_index, c1.chain_id, c2.chain_id,
                                 res1.number, res1.name, res2.number, res2.name,
                                 method, radius if method == 'tube' else '',
                                 atoms1, atoms2, v1, mean1, v2, mean2))
    except ValueError as e:
        session.logger.error(str(e)); return
    with open(output, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(('chain_pair', 'source_chain', 'target_chain',
                         'source_residue', 'source_name', 'target_residue', 'target_name',
                         'sampling_method', 'tube_radius_A', 'source_atoms', 'target_atoms',
                         'source_density', 'source_mean_%d' % window,
                         'target_density', 'target_mean_%d' % window))
        writer.writerows(rows)
    session.logger.info('PDBArrows density: wrote %d residue samples to %s' %
                        (len(rows), output))


desc = CmdDesc(required=[('source', StringArg), ('target', StringArg)],
               keyword=[('start', IntArg), ('end', IntArg), ('maxdistance', FloatArg),
                       ('color', StringArg), ('radius', FloatArg), ('head_radius', FloatArg),
                       ('rho', FloatArg), ('scale', FloatArg), ('every', IntArg),
                       ('large', FloatArg),
                       ('output', StringArg)],
               synopsis='draw sequence-matched displacement arrows between two chains')
register('pdbarrows', desc, pdbarrows)

density_desc = CmdDesc(required=[('source', StringArg), ('target', StringArg),
                                 ('source_map', StringArg), ('target_map', StringArg)],
                       keyword=[('start', IntArg), ('end', IntArg), ('window', IntArg),
                                ('method', StringArg), ('radius', FloatArg),
                                ('output', StringArg)],
                       synopsis='sample open maps at matched backbone residues')
register('pdbarrows_density', density_desc, pdbarrows_density)
