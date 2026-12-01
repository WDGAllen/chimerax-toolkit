"""ChimeraX command for plotting normalized two-map backbone density profiles.

Load in ChimeraX with::

    runscript /path/to/pdbarrows_density_plots.py

Then run, for example::

    pdbarrows_density_plot #2/A #1/A #3 #4 output density_profile.png

The first and second chain/map pairs are treated as before and after. Each
residue's density is the mean of map voxels within radius 2 Angstroms of its
backbone CA and C atoms (CA only if C is absent; never CB). The per-residue
values are smoothed with a centered 10-residue mean, then each trace is
normalized by its own maximum 10-residue mean.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import importlib.util
import os

from chimerax.core.commands import CmdDesc, StringArg, IntArg, FloatArg, register


# Make this the single entry point for the current plotting and arrow commands:
# load the sibling script that registers map-free `pdbarrows` as well as the
# CSV sampling command. ChimeraX runscript provides __file__ for this script.
_base_script = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            'pdbarrows_chimerax.py')
_base_spec = importlib.util.spec_from_file_location(
    'pdbarrows_chimerax', _base_script)
if _base_spec is None or _base_spec.loader is None:
    raise ImportError('could not load sibling script %s' % _base_script)
_base_module = importlib.util.module_from_spec(_base_spec)
_base_spec.loader.exec_module(_base_module)


AA = {
    'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C','GLN':'Q','GLU':'E',
    'GLY':'G','HIS':'H','ILE':'I','LEU':'L','LYS':'K','MET':'M','PHE':'F',
    'PRO':'P','SER':'S','THR':'T','TRP':'W','TYR':'Y','VAL':'V',
}
WINDOW = 10
MAP_GROUPS = (
    ('LN', 1, 1416), ('LB', 1417, 1650),
    ('AAA1L', 1651, 1820), ('AAA1S', 1821, 1932),
    ('AAA2L', 1933, 2120), ('AAA2S', 2121, 2245),
    ('AAA3L', 2246, 2432), ('AAA3S', 2433, 2569),
    ('AAA4L', 2570, 2826), ('AAA4S', 2827, 3244),
    ('AAA5L', 3245, 3394), ('AAA5S', 3395, 3706),
    ('AAA6L', 3707, 3832), ('AAA6S', 3833, 4000),
    ('CTD', 4001, 4307),
)


def _chain(session, spec):
    try:
        model_id, chain_id = spec.rsplit('/', 1)
        model_id = tuple(int(x) for x in model_id.lstrip('#').split('.'))
    except Exception:
        raise ValueError('chain must look like #1/A')
    models = [m for m in session.models.list() if tuple(m.id) == model_id]
    if not models:
        raise ValueError('no open model %s' % spec)
    for chain in getattr(models[0], 'chains', []):
        if chain.chain_id == chain_id:
            return chain
    raise ValueError('model %s has no chain %s' % (model_id, chain_id))


def _residues(chain):
    return [(r, next(a for a in r.atoms if a.name == 'CA'),
             AA.get(r.name.upper(), 'X'))
            for r in chain.residues if r is not None and
            any(a.name == 'CA' for a in r.atoms)]


def _align(a, b):
    n, m = len(a), len(b)
    gap, match, mismatch = -2, 2, -1
    score = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        score[i][0] = score[i - 1][0] + gap
    for j in range(1, m + 1):
        score[0][j] = score[0][j - 1] + gap
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            score[i][j] = max(
                score[i - 1][j - 1] + (match if a[i - 1][2] == b[j - 1][2] else mismatch),
                score[i - 1][j] + gap, score[i][j - 1] + gap)
    pairs = []
    i, j = n, m
    while i or j:
        if i and j and score[i][j] == score[i - 1][j - 1] + (
                match if a[i - 1][2] == b[j - 1][2] else mismatch):
            if a[i - 1][2] != 'X' and b[j - 1][2] != 'X':
                pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif i and score[i][j] == score[i - 1][j] + gap:
            i -= 1
        else:
            j -= 1
    return list(reversed(pairs))


def _volume(session, spec):
    try:
        model_id = tuple(int(x) for x in spec.lstrip('#').split('.'))
    except Exception:
        raise ValueError('map must be an open model ID such as #3')
    matches = [m for m in session.models.list()
               if tuple(getattr(m, 'id', ())) == model_id and
               hasattr(m, 'data') and hasattr(m.data, 'matrix')]
    if not matches:
        raise ValueError('no open volume map %s' % spec)
    return matches[0]


def _sample_tube(volume, residue, radius):
    atoms = [a for name in ('CA', 'C') for a in residue.atoms if a.name == name]
    if not atoms:
        return None
    data = volume.data
    to_map = volume.scene_position.inverse()
    centers = [np.asarray(to_map * a.scene_coord, dtype=float) for a in atoms]
    centers_ijk = [np.asarray(data.xyz_to_ijk(c), dtype=float) for c in centers]
    xyz_to_ijk = data.xyz_to_ijk_transform.matrix
    ijk_to_xyz = data.ijk_to_xyz_transform.matrix
    ext = radius * np.linalg.norm(xyz_to_ijk[:, :3], axis=1)
    low = np.maximum(0, np.floor(np.min(centers_ijk, axis=0) - ext).astype(int))
    high = np.minimum(np.asarray(data.size) - 1,
                      np.ceil(np.max(centers_ijk, axis=0) + ext).astype(int))
    if np.any(high < low):
        return None
    i0, j0, k0 = (int(v) for v in low)
    ni, nj, nk = (int(high[a] - low[a] + 1) for a in range(3))
    values = data.matrix((i0, j0, k0), (ni, nj, nk))
    k, j, i = np.indices((nk, nj, ni), dtype=np.float32)
    ijk = np.stack((i + i0, j + j0, k + k0), axis=-1)
    xyz = np.matmul(ijk, ijk_to_xyz[:, :3].T) + ijk_to_xyz[:, 3]
    inside = np.zeros((nk, nj, ni), dtype=bool)
    for center in centers:
        d = xyz - center
        inside |= np.sum(d * d, axis=-1) <= radius * radius
    return float(np.mean(values[inside])) if np.any(inside) else None


def _moving_average(values, window):
    """Centered window; even windows are centered halfway between residues."""
    result = []
    left = (window - 1) // 2
    for i in range(len(values)):
        start = max(0, i - left)
        end = min(len(values), start + window)
        start = max(0, end - window)
        result.append(sum(values[start:end]) / (end - start))
    return result


def _profile(chain1, chain2, volume, radius, sample_side):
    r1, r2 = _residues(chain1), _residues(chain2)
    profile = []
    run = []
    for i, j in _align(r1, r2):
        res1, _, _ = r1[i]
        res2, _, _ = r2[j]
        sampled_residue = res1 if sample_side == 0 else res2
        value = _sample_tube(volume, sampled_residue, radius)
        item = (res1.number, res2.number, value)
        if value is None:
            if run:
                profile.extend(_smooth_run(run))
                run = []
            continue
        if run and (item[0] != run[-1][0] + 1 or item[1] != run[-1][1] + 1):
            profile.extend(_smooth_run(run))
            run = []
        run.append(item)
    if run:
        profile.extend(_smooth_run(run))
    return profile


def _smooth_run(run):
    valid = [(x, y, v) for x, y, v in run if v is not None]
    if not valid:
        return []
    avg = _moving_average([v for _, _, v in valid], WINDOW)
    return [(x, y, value) for (x, y, _), value in zip(valid, avg)]


def _average_color(atom1, atom2):
    try:
        c1, c2 = list(atom1.color.rgba)[:3], list(atom2.color.rgba)[:3]
    except AttributeError:
        c1, c2 = list(atom1.color)[:3], list(atom2.color)[:3]
    if max(c1 + c2) <= 1:
        c1, c2 = [v * 255 for v in c1], [v * 255 for v in c2]
    return '#%02x%02x%02x' % tuple(
        max(0, min(255, round((a + b) / 2))) for a, b in zip(c1, c2))


def _mean_color(atom_pairs):
    """Mean RGB across both atoms of every threshold-qualified residue pair."""
    colors = []
    for atom1, atom2 in atom_pairs:
        for atom in (atom1, atom2):
            try:
                rgb = list(atom.color.rgba)[:3]
            except AttributeError:
                rgb = list(atom.color)[:3]
            if max(rgb) <= 1:
                rgb = [v * 255 for v in rgb]
            colors.append(rgb)
    mean = np.mean(colors, axis=0)
    return '#%02x%02x%02x' % tuple(
        max(0, min(255, round(v))) for v in mean)


def pdbarrows_density_plot(session, before, after, before_map, after_map,
                           radius=2.0, start=None, end=None,
                           output='pdbarrows_density_profile.png'):
    try:
        if radius <= 0:
            raise ValueError('radius must be greater than zero')
        c_before, c_after = _chain(session, before), _chain(session, after)
        m_before, m_after = _volume(session, before_map), _volume(session, after_map)
        p_before = _profile(c_before, c_after, m_before, radius, 0)
        p_after = _profile(c_before, c_after, m_after, radius, 1)
        max_before = max((p[2] for p in p_before), default=0)
        max_after = max((p[2] for p in p_after), default=0)
        if max_before <= 0 or max_after <= 0:
            raise ValueError('could not normalize: a map has no positive 10-residue average')
        if (start is not None) or (end is not None):
            p_before = [p for p in p_before if (start is None or p[0] >= start)
                        and (end is None or p[0] <= end)]
            p_after = [p for p in p_after if (start is None or p[0] >= start)
                       and (end is None or p[0] <= end)]
        p_before = [(x, y, v / max_before) for x, y, v in p_before]
        p_after = [(x, y, v / max_after) for x, y, v in p_after]
    except ValueError as e:
        session.logger.error(str(e))
        return

    fig, ax = plt.subplots(figsize=(12, 5.5), constrained_layout=True)
    ax.plot([p[0] for p in p_before], [p[2] for p in p_before],
            color='#3569a8', linewidth=1.5, label='Before model/map')
    ax.plot([p[0] for p in p_after], [p[2] for p in p_after],
            color='#bd5c38', linewidth=1.5, label='After model/map')
    ax.set_xlabel('Before-model residue number')
    ax.set_ylabel('Fraction of maximum 10-residue average')
    ax.set_ylim(0, 1.05)
    ax.grid(True, color='#d9dee7', alpha=.7, linewidth=.7)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(frameon=False)
    ax.set_title('2 Å backbone-tube density · 10-residue moving average')
    fig.savefig(output, dpi=180, bbox_inches='tight')
    plt.close(fig)
    session.logger.info('PDBArrows density plot: %d before and %d after residues; '
                        'normalization maxima %.5g and %.5g; saved %s' %
                        (len(p_before), len(p_after), max_before, max_after, output))


def pdbarrows_map(session, before, after, before_map, after_map,
                  before_threshold, after_threshold,
                  start=None, end=None, maxdistance=12.0,
                  tube_radius=2.0, radius=0.2, head_radius=0.4, rho=0.5,
                  scale=1.0, every=1, large=1.0,
                  output='pdbarrows_map.bild'):
    """Draw single-residue or grouped arrows where both maps pass threshold."""
    try:
        if not 0 <= before_threshold <= 1 or not 0 <= after_threshold <= 1:
            raise ValueError('before_threshold and after_threshold must be between 0 and 1')
        if tube_radius <= 0 or maxdistance < 0 or every < 1 or large <= 0:
            raise ValueError('tube_radius and large must be positive, maxdistance non-negative, and every at least 1')
        radius *= large
        head_radius *= large
        c_before, c_after = _chain(session, before), _chain(session, after)
        m_before, m_after = _volume(session, before_map), _volume(session, after_map)
        before_profile = _profile(c_before, c_after, m_before, tube_radius, 0)
        after_profile = _profile(c_before, c_after, m_after, tube_radius, 1)
        max_before = max((p[2] for p in before_profile), default=0)
        max_after = max((p[2] for p in after_profile), default=0)
        if max_before <= 0 or max_after <= 0:
            raise ValueError('could not normalize: a map has no positive 10-residue average')
        after_values = {(x, y): v / max_after for x, y, v in after_profile}
        before_values = {(x, y): v / max_before for x, y, v in before_profile}
        allowed = set(before_values) & set(after_values)
        qualified = []
        r_before, r_after = _residues(c_before), _residues(c_after)
        aligned = _align(r_before, r_after)
        for i, j in aligned:
            res1, ca1, _ = r_before[i]
            res2, ca2, _ = r_after[j]
            key = (res1.number, res2.number)
            if key not in allowed:
                continue
            if start is not None and res1.number < start:
                continue
            if end is not None and res1.number > end:
                continue
            if before_values[key] < before_threshold or after_values[key] < after_threshold:
                continue
            p, q = ca1.scene_coord, ca2.scene_coord
            distance = ((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 +
                        (p[2] - q[2]) ** 2) ** 0.5
            if distance <= maxdistance:
                qualified.append((res1.number, res2.number, p, q, ca1, ca2))
    except ValueError as e:
        session.logger.error(str(e))
        return

    # Split at unfiltered residues or numbering gaps, then aggregate complete,
    # non-overlapping blocks. This keeps a window from bridging low-density
    # residues or missing sequence positions.
    runs, run = [], []
    for item in qualified:
        if run and (item[0] != run[-1][0] + 1 or item[1] != run[-1][1] + 1):
            runs.append(run)
            run = []
        run.append(item)
    if run:
        runs.append(run)
    arrow_groups = [block for seq in runs
                    for i in range(0, len(seq) - every + 1, every)
                    for block in (seq[i:i + every],)]

    with open(output, 'w') as f:
        for group in arrow_groups:
            p = np.mean([item[2] for item in group], axis=0)
            vector = np.mean([item[3] - item[2] for item in group], axis=0)
            end_point = p + scale * vector
            color = _mean_color([(item[4], item[5]) for item in group])
            f.write('.color %s\n' % color)
            f.write('.arrow %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f\n' %
                    (p[0], p[1], p[2], end_point[0], end_point[1], end_point[2],
                     radius, head_radius, rho))
    from chimerax.core.commands import run
    run(session, 'open "%s"' % output.replace('"', '\\"'))
    session.logger.info(
        'PDBArrows map: wrote %d arrows from %d qualifying residues (every %d); '
        'thresholds before %.3f, after %.3f; '
        'normalization maxima %.5g, %.5g; saved %s' %
        (len(arrow_groups), len(qualified), every, before_threshold,
         after_threshold, max_before, max_after, output))


def pdbarrows_map_groups(session, before, after, before_map, after_map,
                         before_threshold, after_threshold,
                         start=None, end=None, maxdistance=12.0,
                         tube_radius=2.0, radius=0.2, head_radius=0.4,
                         rho=0.5, scale=1.0,
                         output='pdbarrows_map_groups.bild'):
    """Draw one mean-displacement arrow per named region passing thresholds."""
    try:
        if not 0 <= before_threshold <= 1 or not 0 <= after_threshold <= 1:
            raise ValueError('before_threshold and after_threshold must be between 0 and 1')
        if tube_radius <= 0 or maxdistance < 0:
            raise ValueError('tube_radius must be positive and maxdistance non-negative')
        c_before, c_after = _chain(session, before), _chain(session, after)
        m_before, m_after = _volume(session, before_map), _volume(session, after_map)
        before_profile = _profile(c_before, c_after, m_before, tube_radius, 0)
        after_profile = _profile(c_before, c_after, m_after, tube_radius, 1)
        max_before = max((p[2] for p in before_profile), default=0)
        max_after = max((p[2] for p in after_profile), default=0)
        if max_before <= 0 or max_after <= 0:
            raise ValueError('could not normalize: a map has no positive 10-residue average')
        before_values = {(x, y): v / max_before for x, y, v in before_profile}
        after_values = {(x, y): v / max_after for x, y, v in after_profile}
        allowed = set(before_values) & set(after_values)
        qualified = []
        r_before, r_after = _residues(c_before), _residues(c_after)
        for i, j in _align(r_before, r_after):
            res1, ca1, _ = r_before[i]
            res2, ca2, _ = r_after[j]
            key = (res1.number, res2.number)
            if key not in allowed:
                continue
            if start is not None and res1.number < start:
                continue
            if end is not None and res1.number > end:
                continue
            if before_values[key] < before_threshold or after_values[key] < after_threshold:
                continue
            p, q = np.asarray(ca1.scene_coord, dtype=float), np.asarray(ca2.scene_coord, dtype=float)
            if np.linalg.norm(q - p) <= maxdistance:
                qualified.append((res1.number, p, q, ca1, ca2))
    except ValueError as e:
        session.logger.error(str(e))
        return

    arrows = []
    for label, first, last in MAP_GROUPS:
        residues = [item for item in qualified if first <= item[0] <= last]
        if not residues:
            continue
        # Mean source position and mean displacement give the least-squares
        # representative translation for the qualifying residue pairs.
        origin = np.mean([item[1] for item in residues], axis=0)
        vector = np.mean([item[2] - item[1] for item in residues], axis=0)
        destination = origin + scale * vector
        color = _mean_color([(item[3], item[4]) for item in residues])
        arrows.append((label, origin, destination, color, len(residues)))

    with open(output, 'w') as f:
        for label, p, q, color, count in arrows:
            f.write('.color %s\n' % color)
            f.write('.arrow %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f\n' %
                    (p[0], p[1], p[2], q[0], q[1], q[2],
                     radius, head_radius, rho))
    from chimerax.core.commands import run
    run(session, 'open "%s"' % output.replace('"', '\\"'))
    session.logger.info(
        'PDBArrows grouped map: wrote %d region arrows from %d qualifying residues; '
        'regions [%s]; thresholds before %.3f, after %.3f; '
        'normalization maxima %.5g, %.5g; saved %s' %
        (len(arrows), len(qualified),
         ', '.join('%s:%d' % (label, count) for label, _, _, _, count in arrows),
         before_threshold, after_threshold,
         max_before, max_after, output))


plot_desc = CmdDesc(
    required=[('before', StringArg), ('after', StringArg),
              ('before_map', StringArg), ('after_map', StringArg)],
    keyword=[('radius', FloatArg), ('start', IntArg), ('end', IntArg),
             ('output', StringArg)],
    synopsis='plot normalized two-map backbone density profiles')
register('pdbarrows_density_plot', plot_desc, pdbarrows_density_plot)

map_desc = CmdDesc(
    required=[('before', StringArg), ('after', StringArg),
              ('before_map', StringArg), ('after_map', StringArg),
              ('before_threshold', FloatArg), ('after_threshold', FloatArg)],
    keyword=[('start', IntArg), ('end', IntArg), ('maxdistance', FloatArg),
             ('tube_radius', FloatArg), ('radius', FloatArg),
             ('head_radius', FloatArg), ('rho', FloatArg), ('scale', FloatArg),
             ('every', IntArg), ('large', FloatArg),
             ('output', StringArg)],
    synopsis='draw displacement arrows passing both map density thresholds')
register('pdbarrows_map', map_desc, pdbarrows_map)

map_groups_desc = CmdDesc(
    required=[('before', StringArg), ('after', StringArg),
              ('before_map', StringArg), ('after_map', StringArg),
              ('before_threshold', FloatArg), ('after_threshold', FloatArg)],
    keyword=[('start', IntArg), ('end', IntArg), ('maxdistance', FloatArg),
             ('tube_radius', FloatArg), ('radius', FloatArg),
             ('head_radius', FloatArg), ('rho', FloatArg), ('scale', FloatArg),
             ('output', StringArg)],
    synopsis='draw one mean displacement arrow per density-qualified region')
register('pdbarrows_map_groups', map_groups_desc, pdbarrows_map_groups)
