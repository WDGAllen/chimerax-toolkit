"""Create paired model/map morph PNGs with frame-matched color zoning.

Open the two endpoint structures and maps in ChimeraX, color the structures,
edit the settings below, then run:
    runscript /path/to/chimerax_paired_colored_morph_frames.py

Frames include both endpoints. For N captures the map fractions are i/(N-1),
paired with coordinate set i of the generated model morph.
"""

import os
import shutil
import subprocess
import tempfile

from chimerax.core.errors import UserError
from chimerax.core.commands import run
from chimerax.map_filter.vopcommand import volume_morph

# Hide leftovers from prior runs before configuring the view or creating morphs.
run(session, 'hide all')

# Set the center of rotation before creating morphs or changing views.
run(session, 'cofr method centerOfView')

# ---- User settings ---------------------------------------------------------
STRUCTURE_A_ID = '3'       # First endpoint structure
STRUCTURE_B_ID = '4'       # Second endpoint structure
MAP_A_ID = '8'             # First endpoint map
MAP_B_ID = '9'             # Second endpoint map

FRAMES = 26                # Captures; map fractions are 0..25 inclusive
ZONE_DISTANCE = 10.0       # Angstroms
CONSTANT_VOLUME = True     # Adjust contour levels to keep enclosed volume steady
VOLUME_THRESHOLD = None    # Starting contour; None uses map A's current level
IMAGE_WIDTH = 1440         # Portrait 2K: 1440 x 2560
IMAGE_HEIGHT = 2560
OUTPUT_DIR = os.path.expanduser('~/Desktop/chimerax_paired_morph_frames')
MOVIE_FPS = 25
FFMPEG_PATH = '/opt/homebrew/bin/ffmpeg'  # Homebrew path; edit if installed elsewhere
VIEWS = {
    'front': ['view front'],
    'back': ['view front', 'turn y 180'],
    'top': ['view front', 'turn x 90'],
}

MODEL_MORPH_NAME = 'Paired model morph'
MAP_MORPH_NAME = 'Paired volume morph'

# These residue colors are applied to the generated structure morph before
# sampling. The initial all-red command gives unmapped residues a consistent
# base color. Edit/remove entries to suit the endpoint structures.
RESIDUE_COLORS = [
    ('1120-1650', '#b7b75f5f8f8f'),
    ('1651-1932', '#44445d5d8989'),
    ('1933-2245', '#7171bcbcd6d6'),
    ('2246-2569', '#9a9ac2c28c8c'),
    ('2570-3244', '#f9f9cccc7777'),
    ('3245-3706', '#e5e596965858'),
    ('3707-3998', '#d7d763634c4c'),
    ('3999-4308', '#999999'),
]
# ---------------------------------------------------------------------------


def get_model(model_id):
    matches = [m for m in session.models.list()
               if m.id_string == str(model_id)]
    if len(matches) != 1:
        raise UserError('Expected one model #%s; found %d.' %
                        (model_id, len(matches)))
    return matches[0]


structure_a = get_model(STRUCTURE_A_ID)
structure_b = get_model(STRUCTURE_B_ID)
map_a = get_model(MAP_A_ID)
map_b = get_model(MAP_B_ID)

if not hasattr(structure_a, 'coordset_ids') or not hasattr(structure_b, 'coordset_ids'):
    raise UserError('The structure IDs must refer to atomic structures.')
if not hasattr(map_a, 'data') or not hasattr(map_b, 'data'):
    raise UserError('The map IDs must refer to volume models.')
if FRAMES < 2:
    raise UserError('FRAMES must be at least 2 to include both endpoints.')

os.makedirs(OUTPUT_DIR, exist_ok=True)
IMAGE_DIR = os.path.join(OUTPUT_DIR, 'images')
os.makedirs(IMAGE_DIR, exist_ok=True)
for view_name in ('front', 'back', 'top'):
    os.makedirs(os.path.join(IMAGE_DIR, view_name), exist_ok=True)


def file_prefix(model):
    """Build a filesystem-safe prefix from a model's source/name."""
    source_name = getattr(getattr(model, 'data', None), 'path', None)
    if not source_name:
        source_name = model.name
    base = os.path.basename(str(source_name).rstrip(os.sep))
    stem = os.path.splitext(base)[0]
    safe = ''.join(c if c.isalnum() or c in '-_.' else '_' for c in stem)
    return safe.strip('._') or 'model'

# Build the atomic model trajectory. ChimeraX creates the morph as a new model.
before_ids = {m.id_string for m in session.models.list()}
run(session, 'morph #%s #%s frames %d' %
    (structure_a.id_string, structure_b.id_string, FRAMES - 1))
model_morph = next((m for m in session.models.list()
                    if m.id_string not in before_ids
                    and hasattr(m, 'coordset_ids')),
                   None)
if model_morph is None:
    raise UserError('Could not identify the model morph created by morph.')
model_morph.name = MODEL_MORPH_NAME

# The morph command starts playing its trajectory. Stop it before explicitly
# choosing coordinate sets below, otherwise timer playback can race capture.
run(session, 'coordset stop #%s' % model_morph.id_string)

# Color the generated trajectory model (and only that model) for zoning.
run(session, 'color #%s red' % model_morph.id_string)
for residue_range, color in RESIDUE_COLORS:
    run(session, 'color #%s:%s %s' %
        (model_morph.id_string, residue_range, color))

# Apply the requested visual presets after morph creation/coloring so the
# trajectory and its cartoon representation receive the settings.
for preset_command in (
        'lighting soft',
        'set bgColor white',
        'cartoon style coil width 2.5 thickness 1.0',
        'cartoon style helix xsection round width 2.5 thickness 1.0',
        'cartoon style strand xsection round width 2.5 thickness 1.0',
        'cartoon style strand arrowscale 1',
        'cartoon style helix xsection oval sides 10',
        'graphics silhouettes true',
        'graphics silhouettes width 1',
        'graphics silhouettes depthJump 0.1',
        'lighting msDepthBias 0.01',
        'lighting shadows true intensity 0.06',
):
    run(session, preset_command)

MODEL_PREFIX = '%s_%s' % (file_prefix(structure_a), file_prefix(structure_b))
VOLUME_PREFIX = '%s_%s' % (file_prefix(map_a), file_prefix(map_b))

coordset_ids = sorted(model_morph.coordset_ids)
if len(coordset_ids) != FRAMES:
    raise UserError('Expected %d model frames, found %d.' %
                    (FRAMES, len(coordset_ids)))

# Build a live, non-playing volume morph with no slider. A zero play step and
# one playback frame prevent automatic progression; interpolate(fraction)
# below sets each map position explicitly for its paired model coordinate set.
# Set map A's contour before creating the morph: in constant-volume mode this
# is the reference contour used to calculate the thresholds at later frames.
map_a_surfaces = list(map_a.surfaces)
if not map_a_surfaces:
    initial_level = map_a.minimum_surface_level
    if initial_level is None:
        initial_level = map_a.initial_surface_levels()[0][0]
    map_a_surfaces = [map_a.add_surface(initial_level, display=True)]
if VOLUME_THRESHOLD is not None:
    for surface in map_a_surfaces:
        surface.level = VOLUME_THRESHOLD

interpolator = volume_morph(
    session, [map_a, map_b], frames=1,
    start=0.0, play_step=0.0,
    slider=False, hide_original_maps=True, interpolate_colors=False,
    constant_volume=CONSTANT_VOLUME)
volume_morph_model = interpolator.result
volume_morph_model.name = MAP_MORPH_NAME

surface_level = volume_morph_model.minimum_surface_level
if surface_level is None:
    surface_level = volume_morph_model.initial_surface_levels()[0][0]
surfaces = list(volume_morph_model.surfaces)
if not surfaces:
    surfaces = [volume_morph_model.add_surface(surface_level, display=True)]
for surface in surfaces:
    surface.display = True
volume_morph_model.display = True

# Match generated model frame i+1 with map fraction i/(FRAMES-1), color-zone
# the map, and save both the map and model from all three requested views.
original_coordset = model_morph.active_coordset_id
model_morph.display = False
volume_morph_model.display = True

def save_views(kind, frame_number):
    for view_name, view_commands in VIEWS.items():
        run(session, '; '.join(view_commands))
        run(session, 'wait 1')
        image_path = os.path.join(
            IMAGE_DIR, view_name,
            '%s_frame_%04d.png' %
            (MODEL_PREFIX if kind == 'model' else VOLUME_PREFIX,
             frame_number))
        run(session, 'save "%s" width %d height %d' %
            (image_path, IMAGE_WIDTH, IMAGE_HEIGHT))

try:
    for i, coordset_id in enumerate(coordset_ids):
        fraction = i / (FRAMES - 1)
        interpolator.interpolate(fraction)
        # A fixed threshold is meaningful when constant-volume adjustment is
        # disabled. Otherwise let the interpolator calculate each frame's level.
        if not CONSTANT_VOLUME and VOLUME_THRESHOLD is not None:
            run(session, 'volume #%s level %g' %
                (volume_morph_model.id_string, VOLUME_THRESHOLD))
        model_morph.active_coordset_id = coordset_id

        # Apply color zone only after both the interpolated map and the selected
        # coordinate set have been drawn for this iteration.
        run(session, 'wait 1')

        run(session, 'color zone #%s near #%s distance %g' %
            (volume_morph_model.id_string, model_morph.id_string,
             ZONE_DISTANCE))

        # Capture the color-zoned volume with the model hidden.
        model_morph.display = False
        volume_morph_model.display = True
        save_views('volume', i + 1)

        # Capture the same coordinate set with the map hidden.
        volume_morph_model.display = False
        model_morph.display = True
        save_views('model', i + 1)

        # Restore the volume-only state for the next color-zone pass.
        model_morph.display = False
        volume_morph_model.display = True
        session.logger.status('Saved paired morph frame %d/%d' %
                              (i + 1, FRAMES))
finally:
    model_morph.active_coordset_id = original_coordset

session.logger.info('Saved %d frames for volume and model morphs in three views to %s' %
                    (FRAMES, OUTPUT_DIR))

# Assemble one forward-and-back cycle. The return leg starts at the penultimate
# frame so the endpoint is not duplicated at the turnaround.
ffmpeg = FFMPEG_PATH or shutil.which('ffmpeg')
if not ffmpeg:
    raise UserError('PNG frames were saved, but ffmpeg was not found. Set FFMPEG_PATH near the top.')

out_sequence = list(range(1, FRAMES + 1))
back_sequence = out_sequence + list(range(FRAMES - 1, 0, -1))
out_back_out_sequence = back_sequence + list(range(2, FRAMES + 1))
movie_sequences = {
    'out': out_sequence,
    'out-back': back_sequence,
    'out-back-out': out_back_out_sequence,
}
for kind in ('volume', 'model'):
    prefix = VOLUME_PREFIX if kind == 'volume' else MODEL_PREFIX
    for view_name in VIEWS:
        for motion_name, sequence in movie_sequences.items():
            movie_name = '%s_%s_%s.mp4' % (prefix, view_name, motion_name)
            movie_dir = (OUTPUT_DIR if motion_name == 'out'
                         else os.path.join(OUTPUT_DIR, motion_name))
            os.makedirs(movie_dir, exist_ok=True)
            movie_path = os.path.join(movie_dir, movie_name)
            with tempfile.TemporaryDirectory(prefix='movie_frames_', dir=OUTPUT_DIR) as temp_dir:
                for seq_num, source_num in enumerate(sequence, start=1):
                    source = os.path.join(
                        IMAGE_DIR, view_name,
                        '%s_frame_%04d.png' % (prefix, source_num))
                    target = os.path.join(temp_dir, 'frame_%04d.png' % seq_num)
                    shutil.copy2(source, target)

                command = [
                    ffmpeg, '-y', '-hide_banner', '-loglevel', 'error',
                    '-framerate', str(MOVIE_FPS),
                    '-i', os.path.join(temp_dir, 'frame_%04d.png'),
                    '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                    '-r', str(MOVIE_FPS), movie_path,
                ]
                result = subprocess.run(command, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, text=True)
                if result.returncode != 0:
                    raise UserError('ffmpeg failed for %s: %s' %
                                    (movie_name, result.stderr.strip()))
            session.logger.info('Encoded %s at %d fps (%d frames).' %
                                (movie_path, MOVIE_FPS, len(sequence)))
