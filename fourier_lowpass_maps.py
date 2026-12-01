"""Apply the same Fourier-domain low-pass filter to selected ChimeraX maps.

Run inside ChimeraX 1.12:
    runscript /path/to/fourier_lowpass_maps.py "#1,#3" 4.8 rect
    runscript /path/to/fourier_lowpass_maps.py "#138-149" 3.0 rect
    runscript /path/to/fourier_lowpass_maps.py "#1,#3" 4.8 butterworth 10

This creates filtered copies and leaves the input maps unchanged.  FILTER_TYPE
can be "rect" for a hard cutoff or "butterworth" for a smooth roll-off.
With no arguments, the configuration block below is used.
"""

import os
import re

import numpy as np

from chimerax.core.commands import run
from chimerax.map import Volume, volume_from_grid_data
from chimerax.map_data import ArrayGridData


# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------

MAP_IDS = ["#1"]              # Add every input consensus map ID to this list
CUTOFF_A = 4.0                # Shared filter corner resolution in Å
FILTER_TYPE = "rect"          # "rect" (hard cutoff) or "butterworth"
FILTER_ORDER = 10             # Used by Butterworth; higher = steeper transition
OUTPUT_DIRECTORY = os.path.join(os.path.expanduser("~"), "Desktop")


def _apply_command_line_arguments():
    """Optionally override map IDs and filter settings from runscript args."""
    global MAP_IDS, CUTOFF_A, FILTER_TYPE, FILTER_ORDER

    args = globals().get("arguments")
    if args is None:
        import sys
        args = sys.argv[1:]
    if isinstance(args, str):
        args = args.split()
    else:
        args = list(args)
    if not args:
        return
    if len(args) not in (3, 4):
        raise ValueError(
            "Usage: runscript fourier_lowpass_maps.py "
            '"#1,#3" or "#138-149" <cutoff_A> <rect|butterworth> [order]'
        )

    MAP_IDS = [map_id.strip() for map_id in args[0].split(",") if map_id.strip()]
    if not MAP_IDS:
        raise ValueError("Provide at least one map ID or range, comma-separated.")
    CUTOFF_A = float(args[1])
    FILTER_TYPE = args[2].strip().lower()
    if len(args) == 4:
        FILTER_ORDER = int(args[3])


def _parse_model_id(spec):
    text = str(spec).strip()
    if text.startswith("#"):
        text = text[1:]
    if not re.fullmatch(r"\d+(?:\.\d+)*", text):
        raise ValueError(f"Invalid map model ID {spec!r}; use an ID such as '#1'.")
    return tuple(int(part) for part in text.split("."))


def _find_map(spec):
    model_id = _parse_model_id(spec)
    matches = [m for m in session.models.list()
               if m.id == model_id and isinstance(m, Volume)]
    if len(matches) != 1:
        raise ValueError(f"Expected one volume for {spec}; found {len(matches)}.")
    return matches[0]


def _expand_map_specs(specs):
    """Expand inclusive top-level model ID ranges in selector order."""
    volumes = [m for m in session.models.list() if isinstance(m, Volume)]
    expanded = []
    for spec in specs:
        range_match = re.fullmatch(r"#?(\d+)\s*-\s*#?(\d+)", spec.strip())
        if range_match:
            first, last = (int(value) for value in range_match.groups())
            if first > last:
                raise ValueError(f"Invalid descending map ID range {spec!r}.")
            in_range = [volume for volume in volumes
                        if len(volume.id) == 1 and first <= volume.id[0] <= last]
            in_range.sort(key=lambda volume: volume.id)
            expanded.extend(f"#{volume.id_string}" for volume in in_range)
        else:
            expanded.append(spec)

    # Preserve selector order and remove duplicate selections.
    unique = []
    seen = set()
    for spec in expanded:
        model_id = _parse_model_id(spec)
        if model_id not in seen:
            unique.append(spec)
            seen.add(model_id)
    if not unique:
        raise ValueError("The selected range contains no open map volumes.")
    return unique


def _transfer_function(shape_kji, step_xyz, cutoff_a, filter_type, order):
    """Return an isotropic Fourier amplitude filter in cycles/Å."""
    nk, nj, ni = shape_kji
    sx, sy, sz = step_xyz

    fi = np.fft.fftfreq(ni, d=sx).astype(np.float32)
    fj = np.fft.fftfreq(nj, d=sy).astype(np.float32)
    fk = np.fft.fftfreq(nk, d=sz).astype(np.float32)

    # For orthogonal map grids, rotations do not change radial frequency.
    freq2 = fi[None, None, :] ** 2
    freq2 = freq2 + fj[None, :, None] ** 2
    freq2 = freq2 + fk[:, None, None] ** 2
    np.sqrt(freq2, out=freq2)

    corner_frequency = 1.0 / cutoff_a
    if filter_type == "rect":
        freq2 = (freq2 <= corner_frequency).astype(np.float32)
    elif filter_type == "butterworth":
        freq2 /= corner_frequency
        np.power(freq2, 2 * order, out=freq2)
        freq2 += 1.0
        np.reciprocal(freq2, out=freq2)
    else:
        raise ValueError("FILTER_TYPE must be 'rect' or 'butterworth'.")
    return freq2


def _output_path(volume):
    name = volume.name or f"map_{volume.id_string}"
    safe_name = re.sub(r"[^\w.-]+", "_", name).strip("_.") or "map"
    filter_tag = (
        f"{FILTER_TYPE}_order{FILTER_ORDER}"
        if FILTER_TYPE == "butterworth" else FILTER_TYPE
    )
    return os.path.join(
        OUTPUT_DIRECTORY,
        f"{safe_name}_model{volume.id_string.replace('.', '_')}"
        f"_fourier_lowpass_{CUTOFF_A:g}A_{filter_tag}.mrc",
    )


def filter_map(volume):
    data = volume.data
    angles = tuple(float(a) for a in data.cell_angles)
    if any(abs(a - 90.0) > 1e-3 for a in angles):
        raise ValueError(
            f"{volume.name} has non-orthogonal cell angles {angles}; "
            "this script currently handles orthogonal cryo-EM map grids only."
        )

    step = tuple(float(s) for s in data.step)
    if len(step) != 3 or any(s <= 0 for s in step):
        raise ValueError(f"Invalid voxel spacing for {volume.name}: {step}.")
    nyquist = min(1.0 / (2.0 * s) for s in step)
    cutoff_frequency = 1.0 / CUTOFF_A
    if cutoff_frequency > nyquist:
        raise ValueError(
            f"{CUTOFF_A:g} Å cutoff exceeds the Nyquist frequency of {volume.name}."
        )

    matrix = np.asarray(volume.full_matrix(), dtype=np.float32)
    transfer = _transfer_function(
        matrix.shape, step, CUTOFF_A, FILTER_TYPE, FILTER_ORDER
    )
    fourier = np.fft.fftn(matrix)
    fourier *= transfer
    filtered_matrix = np.fft.ifftn(fourier).real.astype(np.float32)

    filtered_name = f"{volume.name}_fourier_lowpass_{CUTOFF_A:g}A"
    grid = ArrayGridData(
        filtered_matrix,
        origin=data.origin,
        step=data.step,
        cell_angles=data.cell_angles,
        rotation=data.rotation,
        symmetries=getattr(data, "symmetries", ()),
        name=filtered_name,
    )
    filtered_volume = volume_from_grid_data(grid, session)
    filtered_volume.name = filtered_name
    filtered_volume.position = volume.position

    output_path = _output_path(volume)
    os.makedirs(OUTPUT_DIRECTORY, exist_ok=True)
    escaped_path = output_path.replace("\\", "\\\\").replace('"', '\\"')
    run(session, f'save "{escaped_path}" models #{filtered_volume.id_string}')

    order_text = f", order {FILTER_ORDER}" if FILTER_TYPE == "butterworth" else ""
    print(
        f"Created #{filtered_volume.id_string} from #{volume.id_string}: "
        f"{CUTOFF_A:g} Å {FILTER_TYPE} cutoff"
        f"{order_text}; saved {output_path}"
    )


_apply_command_line_arguments()

if CUTOFF_A <= 0:
    raise ValueError("CUTOFF_A must be positive.")
if FILTER_TYPE not in ("rect", "butterworth"):
    raise ValueError("FILTER_TYPE must be 'rect' or 'butterworth'.")
if not isinstance(FILTER_ORDER, int) or FILTER_ORDER < 1:
    raise ValueError("FILTER_ORDER must be a positive integer.")

for map_spec in _expand_map_specs(MAP_IDS):
    volume = _find_map(map_spec)
    print(f"Filtering #{volume.id_string} ({volume.name})...", flush=True)
    filter_map(volume)
