"""Synchronize volume morph #8 with model morph #5 and color-zone its surface.

Run in ChimeraX: runscript /Users/williamallen/codex/ChimeraX1.12/color_volume_morph_by_model_frames.py
Scroll the Map Morph slider. It selects the corresponding model coordinate set
and recolors the current #8 surface at each step; no map series is duplicated.
"""

from chimerax.core.errors import UserError
from chimerax.surface.colorzone import color_zone

MODEL_ID = '5'
VOLUME_ID = '8'
ZONE_DISTANCE = 5.0  # Angstroms
CONSTANT_VOLUME = True  # Keep the enclosed map volume steady through the morph
VOLUME_THRESHOLD = None  # Starting contour; None keeps the current frame-0 level


def find_model(model_id):
    return next((m for m in session.models.list()
                 if m.id_string == model_id), None)


model = find_model(MODEL_ID)
volume = find_model(VOLUME_ID)
if model is None or volume is None:
    raise UserError('Could not find model morph #5 and volume morph #8.')

coordset_ids = list(model.coordset_ids)
if len(coordset_ids) != 51:
    raise UserError('Expected 51 coordinate sets in #5; found %d.' % len(coordset_ids))

# Find the existing live volume-morph controller created by ChimeraX's slider.
sliders = session.tools.list()
map_slider = next((tool for tool in sliders
                   if tool.__class__.__name__ == 'MorphMapSlider'
                   and getattr(tool, '_interpolated_map', None) is not None
                   and tool._interpolated_map.result is volume), None)
if map_slider is None:
    # Some ChimeraX builds keep tool instances on the UI manager instead.
    candidates = []
    for value in vars(session.ui).values():
        if isinstance(value, (list, tuple, set)):
            candidates.extend(value)
        else:
            candidates.append(value)
    map_slider = next((tool for tool in candidates
                       if tool.__class__.__name__ == 'MorphMapSlider'
                       and getattr(tool, '_interpolated_map', None) is not None
                       and tool._interpolated_map.result is volume), None)
if map_slider is None:
    raise UserError('Could not locate the open Map Morph slider for #8.')

im = map_slider._interpolated_map
old_callback = im.f_changed_cb
if getattr(session, '_volume_morph_color_zone_sync', None):
    previous = session._volume_morph_color_zone_sync
    if previous.get('interpolator') is im:
        old_callback = previous['old_callback']

surfaces = list(volume.surfaces)
if not surfaces:
    level = volume.initial_surface_levels()[0][0]
    surfaces = [volume.add_surface(level, display=True)]
else:
    for surface in surfaces:
        surface.display = True
volume.display = True

# Establish a reference threshold at the first map frame. When a threshold is
# provided, it is the frame-0 level; otherwise preserve the map's current level.
# Reset the interpolator's cached ranks so constant-volume mode derives them
# from that chosen starting contour rather than stale slider state.
im.adjust_thresholds = False
im.interpolate(0.0)
if VOLUME_THRESHOLD is not None:
    for surface in surfaces:
        surface.level = VOLUME_THRESHOLD
im.surface_level_ranks = []
im.image_level_ranks = []
im.adjust_thresholds = CONSTANT_VOLUME
im.interpolate(0.0)

def recolor_at_fraction(fraction):
    # Map the volume's 0..1 morph fraction to all 51 coordinate sets.
    if not CONSTANT_VOLUME and VOLUME_THRESHOLD is not None:
        for surface in surfaces:
            surface.level = VOLUME_THRESHOLD
    ci = max(0, min(len(coordset_ids) - 1,
                    int(round(fraction * (len(coordset_ids) - 1)))))
    model.active_coordset_id = coordset_ids[ci]
    points = model.atoms.scene_coords
    colors = model.atoms.colors
    for surface in surfaces:
        color_zone(surface, points, colors, ZONE_DISTANCE,
                   sharp_edges=False, far_color=None, auto_update=False)

def synchronized_callback(fraction):
    recolor_at_fraction(fraction)
    if old_callback is not None:
        old_callback(fraction)

im.f_changed_cb = synchronized_callback
session._volume_morph_color_zone_sync = {
    'interpolator': im,
    'old_callback': old_callback,
    'callback': synchronized_callback,
    'model': model,
    'volume': volume,
    'surfaces': surfaces,
}

# Immediately color the frame currently displayed by the map-morph slider.
recolor_at_fraction(im.f)
session.logger.info('Attached frame-synchronized color zone: volume #%s, model #%s; '
                    'current model coordinate set %d of 51.' %
                    (volume.id_string, model.id_string,
                     int(round(im.f * 50)) + 1))
