"""Half-map nucleotide occupancy comparison: raw and lowpass, without synthetic q.

Run inside ChimeraX 1.12 with a full or half experimental map, an atomic
model, a local-resolution map, and exactly one scaling-mask volume open. The scaling-mask
volume is identified by 'mask' in its filename:

    runscript /path/to/nucleotide_occupancy_combination_half_noq.py #map #model #locres

Optional trailing arguments identify the dataset, output CSV, image path, and
map partition (full, half_A, or half_B). The CSV contains raw and
shared masked-SD-scaled measurements, plus raw and scaled measurements after
rectangular Fourier low-pass filtering at each configured cutoff. Nucleotide
masks use the established molmap 1 / Gaussian sDev 1 / resample workflow.
No scaled or filtered maps are saved.
"""

import csv
import math
import os
import re
import sys

import numpy as np

from chimerax.atomic import AtomicStructure, Residue
from chimerax.core.commands import run
from chimerax.map import Volume


# ---------------------------------------------------------------------------
# Defaults for direct runs. The batch driver overrides these values.
# ---------------------------------------------------------------------------

EXPERIMENTAL_MAP_SPEC = "#1"
NUCLEOTIDE_MODEL_SPEC = "#2"
LOCAL_RESOLUTION_MAP_SPEC = "#3"
DATASET_LABEL = "dataset"
OUTPUT_CSV = os.path.join(os.path.expanduser("~"), "Desktop", "nucleotide_occupancy_combination_half_noq.csv")
MAP_PARTITION = "full"
IMAGE_PATH = None

SITES = {
    # ATP/ADP may be chain C or G; when both occur, they form one AAA1 site.
    "AAA1": ("C", "G"),
    "AAA2": ("B",),
    "AAA3": ("D",),
    "AAA4": ("E",),
}
REFERENCE_SITE = "AAA2"
MASK_THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
LOWPASS_CUTOFFS_A = (3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0)
LOWPASS_FILTER_TYPE = "rect"
POCKET_RADIUS_ANGSTROM = 5.0
POCKET_MASK_THRESHOLD = 0.3
SCALING_MASK_THRESHOLD = 0.5
NUCLEOTIDE_MASK_MOLMAP_RESOLUTION = 1.0
NUCLEOTIDE_MASK_GAUSSIAN_SDEV = 1.0
POCKET_MASK_MOLMAP_RESOLUTION = 1.0
POCKET_MASK_GAUSSIAN_SDEV = 1.0
MAP_TRANSPARENCY_PERCENT = 50
VIEW_NAME = "front"
IMAGE_WIDTH = 2160
IMAGE_HEIGHT = 3840
MASK_COLORS = {
    "AAA1": "#ff2600ff",
    "AAA2": "#ff9300ff",
    "AAA3": "#fffb00ff",
    "AAA4": "#8efa00ff",
}
EXPERIMENTAL_MAP_COLOR = "#a9a9a933"


def _model_id(spec):
    text = str(spec).strip().split("/")[0].lstrip("#")
    if not re.fullmatch(r"\d+(?:\.\d+)*", text):
        raise ValueError(f"Expected a model selector such as #1, got {spec!r}.")
    return tuple(int(part) for part in text.split("."))


def _find_model(spec, expected_type, description):
    model_id = _model_id(spec)
    found = [m for m in session.models.list()
             if m.id == model_id and isinstance(m, expected_type)]
    if len(found) != 1:
        raise ValueError(f"Expected one {description} matching {spec}; found {len(found)}.")
    return found[0]


def _spec(model):
    return f"#{model.id_string}"


def _quote(value):
    return '"' + str(value).replace("\\", "\\\\").replace('"', '\\"') + '"'


def _filename(model):
    return (getattr(model, "filename", None)
            or getattr(getattr(model, "data", None), "path", None)
            or getattr(model, "name", ""))


def _find_scaling_mask():
    """Find the unique input volume whose file/model name contains 'mask'."""
    volumes = [m for m in session.models.list() if isinstance(m, Volume)]
    matches = [v for v in volumes
               if "mask" in os.path.basename(str(_filename(v))).casefold()]
    if len(matches) != 1:
        labels = [f"#{v.id_string} {_filename(v)!r}" for v in matches]
        raise ValueError(
            "Expected exactly one open volume with 'mask' in its filename; "
            f"found {len(matches)}: {labels}."
        )
    return matches[0]


def _measurement_stats(map_data, selected, label):
    if map_data.shape != selected.shape:
        raise ValueError(
            f"Grid mismatch for {label}: map {map_data.shape}, mask {selected.shape}."
        )
    values = np.asarray(map_data[selected], dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), float("nan"), float("nan"), 0
    return (
        float(np.mean(values)), float(np.median(values)),
        float(np.std(values, ddof=0)), int(values.size),
    )


def _masked_sd(map_data, selected, label):
    stats = _measurement_stats(map_data, selected, label)
    sd = stats[2]
    if not math.isfinite(sd) or sd <= 0:
        raise ValueError(f"Masked SD for {label} is not positive: {sd}.")
    return sd


def _scale_stats(stats, factor):
    return (
        stats[0] * factor, stats[1] * factor,
        stats[2] * factor, stats[3],
    )


def _lowpass_matrix(map_data, volume, cutoff_a):
    """Apply the rectangular Fourier low-pass used by fourier_lowpass_maps.py."""
    data = volume.data
    angles = tuple(float(a) for a in data.cell_angles)
    if any(abs(a - 90.0) > 1e-3 for a in angles):
        raise ValueError(
            f"{volume.name} has non-orthogonal cell angles {angles}; "
            "rectangular isotropic filtering requires orthogonal grids."
        )
    step = tuple(float(s) for s in data.step)
    if len(step) != 3 or any(s <= 0 for s in step):
        raise ValueError(f"Invalid voxel spacing for {volume.name}: {step}.")
    minimum_cutoff = 2.0 * max(step)
    if cutoff_a + 1e-6 < minimum_cutoff:
        raise ValueError(
            f"{cutoff_a:g} Å cutoff is finer than the Nyquist limit "
            f"({minimum_cutoff:g} Å) for {volume.name}."
        )

    matrix = np.asarray(map_data, dtype=np.float32)
    nk, nj, ni = matrix.shape
    sx, sy, sz = step
    fi = np.fft.fftfreq(ni, d=sx).astype(np.float32)
    fj = np.fft.fftfreq(nj, d=sy).astype(np.float32)
    fk = np.fft.fftfreq(nk, d=sz).astype(np.float32)
    freq2 = fi[None, None, :] ** 2
    freq2 = freq2 + fj[None, :, None] ** 2
    freq2 = freq2 + fk[:, None, None] ** 2
    np.sqrt(freq2, out=freq2)
    transfer = (freq2 <= 1.0 / cutoff_a).astype(np.float32)
    del freq2, fi, fj, fk

    fourier = np.fft.fftn(matrix)
    fourier *= transfer
    del transfer
    filtered = np.fft.ifftn(fourier).real.astype(np.float32)
    del fourier
    return filtered


def _present_site_chains(model, configured):
    present = {atom.residue.chain_id for atom in model.atoms if atom.residue.chain_id}
    return tuple(chain for chain in configured if chain in present)


def _new_volume(command, description, generated):
    before = {id(m) for m in session.models.list()}
    run(session, command)
    created = [m for m in session.models.list()
               if isinstance(m, Volume) and id(m) not in before]
    if len(created) != 1:
        raise RuntimeError(f"{description} should create one volume; found {len(created)}.")
    generated.append(created[0])
    return created[0]


def _discard_volume(volume, generated):
    if volume in session.models.list():
        volume.delete()
    generated[:] = [item for item in generated if item is not volume]


def _ratio(value, reference):
    if not (math.isfinite(value) and math.isfinite(reference)) or reference == 0:
        return float("nan")
    return value / reference


def _write_value(value):
    return f"{value:.6f}" if isinstance(value, (int, float, np.number)) and math.isfinite(float(value)) else ""


def _atom_coords(atoms):
    return np.asarray(atoms.coords, dtype=float)


def _pocket_protein_atoms(model, site_atoms):
    """Return protein atoms within the configured radius of a nucleotide site."""
    atoms = model.atoms
    all_coords = _atom_coords(atoms)
    protein_indices = [i for i, atom in enumerate(atoms)
                       if atom.residue.polymer_type == Residue.PT_AMINO]
    if not protein_indices:
        raise ValueError("The model contains no amino-acid atoms for pocket resolution.")
    protein_coords = all_coords[protein_indices]
    site_coords = _atom_coords(site_atoms)
    minimum_distance_squared = np.full(len(protein_coords), np.inf, dtype=float)
    # Site ligands contain few atoms; this avoids a large 3-D distance tensor.
    for xyz in site_coords:
        delta = protein_coords - xyz
        minimum_distance_squared = np.minimum(
            minimum_distance_squared, np.einsum("ij,ij->i", delta, delta)
        )
    keep = minimum_distance_squared <= POCKET_RADIUS_ANGSTROM ** 2
    if not np.any(keep):
        raise ValueError("No protein atoms fall within 5 Å of the nucleotide site.")
    return atoms.filter(np.isin(np.arange(len(atoms)), np.asarray(protein_indices)[keep]))


def _selection_snapshot():
    states = []
    for model in session.models.list():
        if isinstance(model, AtomicStructure):
            states.append((model, model.atoms, np.array(model.atoms.selected, copy=True)))
    return states


def _restore_selection(states):
    session.selection.clear()
    for model, atoms, selected in states:
        if model in session.models.list() and not model.deleted:
            atoms.selected = selected


def _make_pocket_mask(model, chains, target_map, generated, selection_states):
    site_atoms = model.atoms.filter(np.isin(model.atoms.chain_ids, chains))
    if len(site_atoms) == 0:
        raise ValueError(f"No nucleotide atoms found in chains {chains}.")
    pocket_atoms = _pocket_protein_atoms(model, site_atoms)

    # molmap accepts an atom specification, so use ChimeraX's current atom
    # selection for this exact protein-only spatial neighborhood.
    session.selection.clear()
    for atom_model, atoms, _selected in selection_states:
        if atom_model in session.models.list():
            atoms.selected = False
    pocket_atoms.selected = True
    molmap = _new_volume(
        f"molmap sel {POCKET_MASK_MOLMAP_RESOLUTION:g}",
        "protein pocket molmap", generated,
    )
    gaussian = _new_volume(
        f"volume gaussian {_spec(molmap)} sDev {POCKET_MASK_GAUSSIAN_SDEV:g}",
        "protein pocket Gaussian mask", generated,
    )
    resampled = _new_volume(
        f"volume resample {_spec(gaussian)} onGrid {_spec(target_map)}",
        "protein pocket mask resampling", generated,
    )
    _discard_volume(gaussian, generated)
    _discard_volume(molmap, generated)
    return resampled


def _make_nucleotide_mask(model, chains, target_map, generated):
    atom_spec = f"{_spec(model)}/{','.join(chains)}"
    molmap = _new_volume(
        f"molmap {atom_spec} {NUCLEOTIDE_MASK_MOLMAP_RESOLUTION:g}",
        "nucleotide molmap", generated,
    )
    gaussian = _new_volume(
        f"volume gaussian {_spec(molmap)} sDev {NUCLEOTIDE_MASK_GAUSSIAN_SDEV:g}",
        "nucleotide Gaussian mask", generated,
    )
    resampled = _new_volume(
        f"volume resample {_spec(gaussian)} onGrid {_spec(target_map)}",
        "nucleotide mask resampling", generated,
    )
    _discard_volume(gaussian, generated)
    _discard_volume(molmap, generated)
    return resampled


def _metadata_filename(model):
    return os.path.basename(str(_filename(model)))


def _append_csv(rows, output_path, dataset_metadata):
    parent = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(parent, exist_ok=True)
    write_header = not os.path.exists(output_path) or os.path.getsize(output_path) == 0
    fields = [
        "Dataset", "Experimental_Map", "Model", "Local_Resolution_Map", "Scaling_Mask",
        "Map_Partition", "Analysis", "Filter_Type", "Resolution_Cutoff_A", "Map_Resolution_Site",
        "Map_Type", "Site", "Measurement_Region", "Local_Resolution_A",
        "Mask_Threshold", "Mask_Voxel_Count",
        "Mean_Intensity", "Median_Intensity", "Intensity_SD", "Scaling_Mode",
        "Scaling_Target_SD", "Map_Scale_Factor",
        "AAA2_Mean_Intensity", "AAA2_Median_Intensity", "AAA2_Relative_Mean",
        "AAA2_Relative_Median", "Status", "Notes",
    ]
    if not write_header:
        with open(output_path, "r", newline="", encoding="utf-8") as existing:
            existing_fields = next(csv.reader(existing), [])
        if existing_fields != fields:
            raise ValueError(
                f"Existing CSV {output_path} has an older/different column layout. "
                "Choose a new output path or move the old CSV before running this version."
            )
    with open(output_path, "a", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        if write_header:
            writer.writeheader()
        for row in rows:
            writer.writerow({**dataset_metadata, **row})
        output.flush()


def _save_image(experimental_map, masks, image_path):
    for model in session.models.list():
        if hasattr(model, "display"):
            model.display = False
    for model in (experimental_map, *masks.values()):
        model.display = True
        if isinstance(model, Volume):
            for surface in model.surfaces:
                surface.display = True
        parent = getattr(model, "parent", None)
        while parent is not None:
            if hasattr(parent, "display"):
                parent.display = True
            parent = getattr(parent, "parent", None)
    experimental_map.set_parameters(transparency=MAP_TRANSPARENCY_PERCENT / 100.0)
    run(session, f"volume {_spec(experimental_map)} color {EXPERIMENTAL_MAP_COLOR}")
    for site, mask in masks.items():
        mask.display = True
        run(session, f"volume {_spec(mask)} level {POCKET_MASK_THRESHOLD:g}")
        run(session, f"color {_spec(mask)} {MASK_COLORS[site]} models")
    run(session, f"view {VIEW_NAME}")
    quoted_path = str(image_path).replace("\\", "\\\\").replace('"', '\\"')
    run(session, f'save "{quoted_path}" width {IMAGE_WIDTH} height {IMAGE_HEIGHT}')


def analyze():
    exp_map = _find_model(EXPERIMENTAL_MAP_SPEC, Volume, "experimental map")
    locres_map = _find_model(LOCAL_RESOLUTION_MAP_SPEC, Volume, "local-resolution map")
    model = _find_model(NUCLEOTIDE_MODEL_SPEC, AtomicStructure, "atomic model")
    scaling_mask = _find_scaling_mask()
    if scaling_mask in (exp_map, locres_map):
        raise ValueError("The scaling-mask volume must be separate from the input maps.")
    if REFERENCE_SITE not in SITES:
        raise ValueError(f"Reference site {REFERENCE_SITE} is not configured.")

    site_chains = {
        site: _present_site_chains(model, configured)
        for site, configured in SITES.items()
    }
    if not site_chains.get(REFERENCE_SITE):
        raise ValueError("AAA2 must have a configured nucleotide chain in the model.")

    initial_models = tuple(session.models.list())
    initial_display = {
        id(m): getattr(m, "display", None)
        for m in initial_models if hasattr(m, "display")
    }
    initial_surface_display = {
        id(surface): surface.display
        for m in initial_models if isinstance(m, Volume)
        for surface in m.surfaces
    }
    selection_states = _selection_snapshot()
    generated_volumes = []
    generated_models = []
    safe_label = re.sub(r"[^\w.-]+", "_", DATASET_LABEL).strip("_.") or "dataset"
    image_path = IMAGE_PATH or os.path.join(
        os.path.dirname(OUTPUT_CSV), f"{safe_label}_{MAP_PARTITION}_combination_half_noq.png"
    )

    metadata = {
        "Dataset": DATASET_LABEL,
        "Experimental_Map": _metadata_filename(exp_map),
        "Model": _metadata_filename(model),
        "Local_Resolution_Map": _metadata_filename(locres_map),
        "Scaling_Mask": _metadata_filename(scaling_mask),
        "Map_Partition": MAP_PARTITION,
    }
    output_rows = []

    def emit(**values):
        row = {
            **metadata,
            "Analysis": "",
            "Filter_Type": "",
            "Resolution_Cutoff_A": "",
            "Map_Resolution_Site": "",
            "Map_Type": "",
            "Site": "",
            "Measurement_Region": "",
            "Local_Resolution_A": "",
            "Mask_Threshold": "",
            "Mask_Voxel_Count": "",
            "Mean_Intensity": "",
            "Median_Intensity": "",
            "Intensity_SD": "",
            "Scaling_Mode": "",
            "Scaling_Target_SD": "",
            "Map_Scale_Factor": "",
            "AAA2_Mean_Intensity": "",
            "AAA2_Median_Intensity": "",
            "AAA2_Relative_Mean": "",
            "AAA2_Relative_Median": "",
            "Status": "ok",
            "Notes": "",
        }
        row.update(values)
        output_rows.append(row)

    try:
        locres_on_exp = _new_volume(
            f"volume resample {_spec(locres_map)} onGrid {_spec(exp_map)}",
            "local-resolution map resampling", generated_volumes,
        )
        scaling_mask_on_exp = _new_volume(
            f"volume resample {_spec(scaling_mask)} onGrid {_spec(exp_map)}",
            "scaling-mask resampling", generated_volumes,
        )
        exp_data = np.asarray(exp_map.full_matrix(), dtype=np.float32)
        locres_data = np.asarray(locres_on_exp.full_matrix(), dtype=np.float32)
        scaling_mask_data = np.asarray(scaling_mask_on_exp.full_matrix(), dtype=np.float32)
        scale_region = np.isfinite(scaling_mask_data) & (
            scaling_mask_data > SCALING_MASK_THRESHOLD
        )
        outside_region = np.isfinite(scaling_mask_data) & (
            scaling_mask_data <= SCALING_MASK_THRESHOLD
        )
        if not np.any(scale_region):
            raise ValueError(
                f"The scaling mask has no voxels above {SCALING_MASK_THRESHOLD:g}."
            )

        local_resolutions = {}
        for site, chains in site_chains.items():
            if not chains:
                local_resolutions[site] = float("nan")
                continue
            pocket_mask = _make_pocket_mask(
                model, chains, exp_map, generated_volumes, selection_states
            )
            pocket_data = np.asarray(pocket_mask.full_matrix(), dtype=np.float32)
            if pocket_data.shape != locres_data.shape:
                raise ValueError(f"Pocket/local-resolution grids differ at {site}.")
            selected = (
                (pocket_data >= POCKET_MASK_THRESHOLD)
                & np.isfinite(locres_data)
                & (locres_data > 0)
            )
            values = locres_data[selected]
            if values.size == 0:
                _discard_volume(pocket_mask, generated_volumes)
                raise ValueError(
                    f"No valid local-resolution voxels in the {site} protein pocket."
                )
            local_resolutions[site] = float(np.median(values))
            print(
                f"{DATASET_LABEL} {site}: median pocket local resolution "
                f"{local_resolutions[site]:.4f} Å from {values.size} voxels.",
                flush=True,
            )
            _discard_volume(pocket_mask, generated_volumes)

        if not math.isfinite(local_resolutions.get(REFERENCE_SITE, float("nan"))):
            raise ValueError("AAA2 must have a valid pocket local-resolution measurement.")

        nucleotide_masks = {}
        mask_data_by_site = {}
        for site, chains in site_chains.items():
            if not chains:
                continue
            mask_volume = _make_nucleotide_mask(
                model, chains, exp_map, generated_volumes
            )
            nucleotide_masks[site] = mask_volume
            mask_data_by_site[site] = np.asarray(
                mask_volume.full_matrix(), dtype=np.float32
            )

        raw_exp_stats = {}
        for site, mask_data in mask_data_by_site.items():
            for threshold in MASK_THRESHOLDS:
                selected = np.isfinite(mask_data) & (mask_data >= threshold)
                raw_exp_stats[site, threshold] = _measurement_stats(
                    exp_data, selected, f"raw experimental {site} at {threshold:g}"
                )
        raw_background = _measurement_stats(
            exp_data, outside_region, "raw experimental outside scaling mask"
        )

        # Basic measurements: the unaltered experimental map.
        for site in mask_data_by_site:
            reference_resolution = local_resolutions[site]
            for threshold in MASK_THRESHOLDS:
                stats = raw_exp_stats[site, threshold]
                reference = raw_exp_stats.get((REFERENCE_SITE, threshold))
                emit(
                    Analysis="experimental_raw",
                    Filter_Type="none",
                    Map_Resolution_Site="experimental",
                    Map_Type="experimental",
                    Site=site,
                    Measurement_Region="nucleotide",
                    Local_Resolution_A=_write_value(reference_resolution),
                    Mask_Threshold=f"{threshold:g}",
                    Mask_Voxel_Count=stats[3],
                    Mean_Intensity=_write_value(stats[0]),
                    Median_Intensity=_write_value(stats[1]),
                    Intensity_SD=_write_value(stats[2]),
                    Scaling_Mode="none",
                    Map_Scale_Factor="1",
                    AAA2_Mean_Intensity=_write_value(reference[0]) if reference else "",
                    AAA2_Median_Intensity=_write_value(reference[1]) if reference else "",
                    AAA2_Relative_Mean=_write_value(_ratio(stats[0], reference[0]))
                    if reference else "",
                    AAA2_Relative_Median=_write_value(_ratio(stats[1], reference[1]))
                    if reference else "",
                )
        emit(
            Analysis="experimental_raw",
            Filter_Type="none",
            Map_Resolution_Site="experimental",
            Map_Type="experimental",
            Site="solvent_background",
            Measurement_Region="outside_scaling_mask",
            Mask_Voxel_Count=raw_background[3],
            Mean_Intensity=_write_value(raw_background[0]),
            Median_Intensity=_write_value(raw_background[1]),
            Intensity_SD=_write_value(raw_background[2]),
            Scaling_Mode="none",
            Map_Scale_Factor="1",
        )

        # Rectangular Fourier low-pass measurements. Each filtered array is
        # reduced to statistics, then released before the next cutoff.
        lowpass_stats_raw = {}
        lowpass_background_raw = {}
        lowpass_sds = {}
        for cutoff in LOWPASS_CUTOFFS_A:
            try:
                filtered_data = _lowpass_matrix(exp_data, exp_map, cutoff)
            except ValueError as error:
                emit(
                    Analysis="experimental_lowpass",
                    Filter_Type=LOWPASS_FILTER_TYPE,
                    Resolution_Cutoff_A=_write_value(cutoff),
                    Map_Resolution_Site="experimental",
                    Map_Type="experimental",
                    Site="all_sites",
                    Measurement_Region="filter_status",
                    Scaling_Mode="none",
                    Map_Scale_Factor="1",
                    Status="unavailable",
                    Notes=str(error),
                )
                print(
                    f"{DATASET_LABEL}: skipping {cutoff:g} Å low-pass: {error}",
                    flush=True,
                )
                continue

            cutoff_stats = {}
            for site, mask_data in mask_data_by_site.items():
                for threshold in MASK_THRESHOLDS:
                    selected = np.isfinite(mask_data) & (mask_data >= threshold)
                    cutoff_stats[site, threshold] = _measurement_stats(
                        filtered_data, selected,
                        f"{cutoff:g} Å low-pass {site} at {threshold:g}",
                    )
            background = _measurement_stats(
                filtered_data, outside_region,
                f"{cutoff:g} Å low-pass outside scaling mask",
            )
            lowpass_sds[cutoff] = _masked_sd(
                filtered_data, scale_region, f"{cutoff:g} Å low-pass map"
            )
            lowpass_stats_raw[cutoff] = cutoff_stats
            lowpass_background_raw[cutoff] = background
            for site in mask_data_by_site:
                for threshold in MASK_THRESHOLDS:
                    stats = cutoff_stats[site, threshold]
                    reference = cutoff_stats.get((REFERENCE_SITE, threshold))
                    emit(
                        Analysis="experimental_lowpass",
                        Filter_Type=LOWPASS_FILTER_TYPE,
                        Resolution_Cutoff_A=_write_value(cutoff),
                        Map_Resolution_Site="experimental",
                        Map_Type="experimental",
                        Site=site,
                        Measurement_Region="nucleotide",
                        Local_Resolution_A=_write_value(local_resolutions[site]),
                        Mask_Threshold=f"{threshold:g}",
                        Mask_Voxel_Count=stats[3],
                        Mean_Intensity=_write_value(stats[0]),
                        Median_Intensity=_write_value(stats[1]),
                        Intensity_SD=_write_value(stats[2]),
                        Scaling_Mode="none",
                        Map_Scale_Factor="1",
                        AAA2_Mean_Intensity=_write_value(reference[0]) if reference else "",
                        AAA2_Median_Intensity=_write_value(reference[1]) if reference else "",
                        AAA2_Relative_Mean=_write_value(_ratio(stats[0], reference[0]))
                        if reference else "",
                        AAA2_Relative_Median=_write_value(_ratio(stats[1], reference[1]))
                        if reference else "",
                    )
            emit(
                Analysis="experimental_lowpass",
                Filter_Type=LOWPASS_FILTER_TYPE,
                Resolution_Cutoff_A=_write_value(cutoff),
                Map_Resolution_Site="experimental",
                Map_Type="experimental",
                Site="solvent_background",
                Measurement_Region="outside_scaling_mask",
                Mask_Voxel_Count=background[3],
                Mean_Intensity=_write_value(background[0]),
                Median_Intensity=_write_value(background[1]),
                Intensity_SD=_write_value(background[2]),
                Scaling_Mode="none",
                Map_Scale_Factor="1",
            )
            del filtered_data

        # Shared masked-SD scaling across this map and its successful low-pass
        # variants. Half maps are processed independently, preserving their own
        # normalization while the AAA2-relative ratios remain within-map.
        scaling_sds = {
            "experimental": _masked_sd(exp_data, scale_region, "experimental map"),
        }
        scaling_sds.update({("lowpass", cutoff): sd
                            for cutoff, sd in lowpass_sds.items()})
        target_sd = float(np.mean(list(scaling_sds.values())))
        if not math.isfinite(target_sd) or target_sd <= 0:
            raise ValueError(f"Invalid shared masked-SD target: {target_sd}.")
        scale_factors = {key: target_sd / value for key, value in scaling_sds.items()}
        scaled_exp_stats = {
            (site, threshold): _scale_stats(stats, scale_factors["experimental"])
            for (site, threshold), stats in raw_exp_stats.items()
        }
        scaled_exp_background = _scale_stats(raw_background, scale_factors["experimental"])
        scaled_lowpass_stats = {
            (cutoff, site, threshold): _scale_stats(
                stats, scale_factors[("lowpass", cutoff)]
            )
            for cutoff, site_stats in lowpass_stats_raw.items()
            for (site, threshold), stats in site_stats.items()
        }
        scaled_lowpass_background = {
            cutoff: _scale_stats(stats, scale_factors[("lowpass", cutoff)])
            for cutoff, stats in lowpass_background_raw.items()
        }

        # Shared-SD-scaled raw experimental readings.
        for site in mask_data_by_site:
            for threshold in MASK_THRESHOLDS:
                stats = scaled_exp_stats[site, threshold]
                reference = scaled_exp_stats.get((REFERENCE_SITE, threshold))
                emit(
                    Analysis="experimental_raw_scaled",
                    Filter_Type="none",
                    Map_Resolution_Site="experimental",
                    Map_Type="experimental",
                    Site=site,
                    Measurement_Region="nucleotide",
                    Local_Resolution_A=_write_value(local_resolutions[site]),
                    Mask_Threshold=f"{threshold:g}",
                    Mask_Voxel_Count=stats[3],
                    Mean_Intensity=_write_value(stats[0]),
                    Median_Intensity=_write_value(stats[1]),
                    Intensity_SD=_write_value(stats[2]),
                    Scaling_Mode="shared_masked_SD",
                    Scaling_Target_SD=_write_value(target_sd),
                    Map_Scale_Factor=_write_value(scale_factors["experimental"]),
                    AAA2_Mean_Intensity=_write_value(reference[0]) if reference else "",
                    AAA2_Median_Intensity=_write_value(reference[1]) if reference else "",
                    AAA2_Relative_Mean=_write_value(_ratio(stats[0], reference[0])) if reference else "",
                    AAA2_Relative_Median=_write_value(_ratio(stats[1], reference[1])) if reference else "",
                )
        emit(
            Analysis="experimental_raw_scaled", Filter_Type="none",
            Map_Resolution_Site="experimental", Map_Type="experimental",
            Site="solvent_background", Measurement_Region="outside_scaling_mask",
            Mask_Voxel_Count=scaled_exp_background[3],
            Mean_Intensity=_write_value(scaled_exp_background[0]),
            Median_Intensity=_write_value(scaled_exp_background[1]),
            Intensity_SD=_write_value(scaled_exp_background[2]),
            Scaling_Mode="shared_masked_SD", Scaling_Target_SD=_write_value(target_sd),
            Map_Scale_Factor=_write_value(scale_factors["experimental"]),
        )

        # Shared-SD-scaled low-pass readings.
        for cutoff in lowpass_stats_raw:
            for site in mask_data_by_site:
                for threshold in MASK_THRESHOLDS:
                    stats = scaled_lowpass_stats[cutoff, site, threshold]
                    reference = scaled_lowpass_stats.get((cutoff, REFERENCE_SITE, threshold))
                    emit(
                        Analysis="experimental_lowpass_scaled",
                        Filter_Type=LOWPASS_FILTER_TYPE,
                        Resolution_Cutoff_A=_write_value(cutoff),
                        Map_Resolution_Site="experimental", Map_Type="experimental",
                        Site=site, Measurement_Region="nucleotide",
                        Local_Resolution_A=_write_value(local_resolutions[site]),
                        Mask_Threshold=f"{threshold:g}", Mask_Voxel_Count=stats[3],
                        Mean_Intensity=_write_value(stats[0]),
                        Median_Intensity=_write_value(stats[1]),
                        Intensity_SD=_write_value(stats[2]),
                        Scaling_Mode="shared_masked_SD",
                        Scaling_Target_SD=_write_value(target_sd),
                        Map_Scale_Factor=_write_value(scale_factors[("lowpass", cutoff)]),
                        AAA2_Mean_Intensity=_write_value(reference[0]) if reference else "",
                        AAA2_Median_Intensity=_write_value(reference[1]) if reference else "",
                        AAA2_Relative_Mean=_write_value(_ratio(stats[0], reference[0])) if reference else "",
                        AAA2_Relative_Median=_write_value(_ratio(stats[1], reference[1])) if reference else "",
                    )
            background = scaled_lowpass_background[cutoff]
            emit(
                Analysis="experimental_lowpass_scaled",
                Filter_Type=LOWPASS_FILTER_TYPE, Resolution_Cutoff_A=_write_value(cutoff),
                Map_Resolution_Site="experimental", Map_Type="experimental",
                Site="solvent_background", Measurement_Region="outside_scaling_mask",
                Mask_Voxel_Count=background[3], Mean_Intensity=_write_value(background[0]),
                Median_Intensity=_write_value(background[1]), Intensity_SD=_write_value(background[2]),
                Scaling_Mode="shared_masked_SD", Scaling_Target_SD=_write_value(target_sd),
                Map_Scale_Factor=_write_value(scale_factors[("lowpass", cutoff)]),
            )

        if output_rows:
            _append_csv(output_rows, OUTPUT_CSV, metadata)
        print(
            f"Appended {len(output_rows)} rows across raw and low-pass "
            f"analyses for {MAP_PARTITION} to {OUTPUT_CSV}.",
            flush=True,
        )

        image_mask_ids = {id(mask) for mask in nucleotide_masks.values()}
        for volume in reversed(generated_volumes):
            if id(volume) not in image_mask_ids and volume in session.models.list():
                volume.delete()
        generated_volumes[:] = [
            volume for volume in generated_volumes if id(volume) in image_mask_ids
        ]
        for copied_model in reversed(generated_models):
            if copied_model in session.models.list():
                copied_model.delete()

        _restore_selection(selection_states)
        _save_image(exp_map, nucleotide_masks, image_path)
        print(f"Image saved to {image_path}.", flush=True)

    finally:
        _restore_selection(selection_states)
        for volume in reversed(generated_volumes):
            if volume in session.models.list():
                volume.delete()
        for copied_model in reversed(generated_models):
            if copied_model in session.models.list():
                copied_model.delete()
        for m in initial_models:
            if id(m) in initial_display and hasattr(m, "display") and m in session.models.list():
                m.display = initial_display[id(m)]
            if isinstance(m, Volume) and m in session.models.list():
                for surface in m.surfaces:
                    if id(surface) in initial_surface_display:
                        surface.display = initial_surface_display[id(surface)]
def _apply_arguments():
    global EXPERIMENTAL_MAP_SPEC, NUCLEOTIDE_MODEL_SPEC, LOCAL_RESOLUTION_MAP_SPEC
    global DATASET_LABEL, OUTPUT_CSV, IMAGE_PATH, MAP_PARTITION
    args = globals().get("arguments")
    if args is None:
        args = sys.argv[1:]
    args = list(args)
    if not args:
        return
    if len(args) not in (3, 6, 7):
        raise ValueError(
            "Usage: runscript nucleotide_occupancy_combination_half_noq.py <exp_map> <model> "
            "<locres_map> [dataset_label output_csv image_path [full|half_A|half_B]]"
        )
    EXPERIMENTAL_MAP_SPEC, NUCLEOTIDE_MODEL_SPEC, LOCAL_RESOLUTION_MAP_SPEC = args[:3]
    if len(args) >= 6:
        DATASET_LABEL, OUTPUT_CSV, IMAGE_PATH = args[3:6]
    if len(args) == 7:
        MAP_PARTITION = args[6]
    if MAP_PARTITION not in ("full", "half_A", "half_B"):
        raise ValueError(f"Invalid map partition {MAP_PARTITION!r}.")


_apply_arguments()
analyze()
