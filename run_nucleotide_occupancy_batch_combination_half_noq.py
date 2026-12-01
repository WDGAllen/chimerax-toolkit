"""Run raw, low-pass, and scaled analyses for full maps and available half maps.

Run inside ChimeraX 1.12 after opening the full maps, any corresponding
_half_A/_half_B volumes, local-resolution maps, atomic models, and exactly one
scaling-mask volume whose filename contains 'mask'.

Half maps are paired to full maps by removing the trailing '_half_A' or
'_half_B' from their filename stem. For ambiguous naming or matching, set
DATASET_PAIRS to (label, model, full map, locres map, half A, half B) selectors;
use None for a missing half map.
"""

import os
import re

from chimerax.atomic import AtomicStructure
from chimerax.core.commands import run
from chimerax.map import Volume


DATASET_PAIRS = None
# Example manual matches:
# DATASET_PAIRS = [
#     ("condition_A", "#1", "#3", "#5", "#7", "#8"),
# ]

MIN_TOKEN_LENGTH = 5
ANALYSIS_SCRIPT = "/Users/williamallen/codex/ChimeraX1.12/nucleotide_occupancy_combination_half_noq.py"
OUTPUT_DIRECTORY = os.path.join(os.path.expanduser("~"), "Desktop")
OUTPUT_CSV = os.path.join(OUTPUT_DIRECTORY, "nucleotide_occupancy_combination_half_noq.csv")


def _filename(model):
    for value in (getattr(model, "filename", None),
                  getattr(getattr(model, "data", None), "path", None),
                  getattr(model, "name", None)):
        if value:
            return os.path.basename(str(value))
    return ""


def _key(value):
    return os.path.basename(str(value)).casefold()


def _stem(value):
    return os.path.splitext(_key(value))[0]


def _half_info(volume):
    stem = _stem(_filename(volume))
    match = re.search(r"[_-]half[_-]?([ab])$", stem, re.IGNORECASE)
    if not match:
        return None
    return stem[:match.start()], "half_" + match.group(1).upper()


def _is_scaling_mask(volume):
    return "mask" in _key(_filename(volume))


def _longest_common_substring(*strings):
    if not strings:
        return ""
    shortest = min(strings, key=len)
    for size in range(len(shortest), 0, -1):
        for start in range(len(shortest) - size + 1):
            candidate = shortest[start:start + size]
            if all(candidate in value for value in strings):
                return candidate
    return ""


def _spec(model):
    return f"#{model.id_string}"


def _quote(value):
    return '"' + str(value).replace("\\", "\\\\").replace('"', '\\"') + '"'


def _find_volume(spec):
    if spec is None or str(spec).strip().casefold() in ("", "none"):
        return None
    text = str(spec).strip().lstrip("#")
    model_id = tuple(int(p) for p in text.split("."))
    found = [m for m in session.models.list()
             if isinstance(m, Volume) and m.id == model_id]
    if len(found) != 1:
        raise ValueError(f"Expected one volume matching {spec}; found {len(found)}.")
    return found[0]


def _automatic_pairs():
    models = [m for m in session.models.list() if isinstance(m, AtomicStructure)]
    volumes = [m for m in session.models.list() if isinstance(m, Volume)]
    locres_maps = [v for v in volumes
                   if not _is_scaling_mask(v) and "locres" in _key(_filename(v))]
    full_maps = [v for v in volumes
                 if not _is_scaling_mask(v)
                 and v not in locres_maps and _half_info(v) is None]
    half_maps = [v for v in volumes
                 if not _is_scaling_mask(v) and _half_info(v) is not None]
    if not models or not full_maps or not locres_maps:
        raise ValueError(
            "Need at least one atomic model, full experimental map, and "
            "local-resolution map open."
        )

    candidates = []
    for model in models:
        for full_map in full_maps:
            for locres_map in locres_maps:
                shared = _longest_common_substring(
                    _key(_filename(model)), _key(_filename(full_map)),
                    _key(_filename(locres_map)),
                )
                if len(shared) >= MIN_TOKEN_LENGTH:
                    candidates.append((len(shared), shared, model, full_map, locres_map))
    candidates.sort(key=lambda item: (-item[0], item[1], _filename(item[2]),
                                      _filename(item[3]), _filename(item[4])))

    pairs = []
    used_models = set()
    used_maps = set()
    for length, shared, model, full_map, locres_map in candidates:
        ids = (id(model), id(full_map), id(locres_map))
        if ids[0] in used_models or ids[1] in used_maps or ids[2] in used_maps:
            continue
        used_models.add(ids[0])
        used_maps.update(ids[1:])
        base = _stem(_filename(full_map))
        matched_halves = {}
        for half in half_maps:
            info = _half_info(half)
            if info and info[0] == base:
                matched_halves.setdefault(info[1], []).append(half)
        for side, matches in matched_halves.items():
            if len(matches) > 1:
                raise ValueError(
                    f"Multiple {side} maps match {_filename(full_map)!r}: "
                    f"{[_filename(v) for v in matches]}"
                )
        half_a = (matched_halves.get("half_A") or [None])[0]
        half_b = (matched_halves.get("half_B") or [None])[0]
        label = re.sub(r"[^\w.-]+", "_", shared).strip("_.") or f"dataset_{len(pairs) + 1}"
        print(
            f"Matched {label}: model {_filename(model)!r}, full map "
            f"{_filename(full_map)!r}, locres {_filename(locres_map)!r}, "
            f"half A {_filename(half_a) if half_a else 'missing'}, "
            f"half B {_filename(half_b) if half_b else 'missing'}.", flush=True
        )
        pairs.append((label, model, full_map, locres_map, half_a, half_b))
    if not pairs:
        raise ValueError(
            "No model/full-map/local-resolution triples share a filename "
            f"substring of at least {MIN_TOKEN_LENGTH} characters. Set DATASET_PAIRS manually."
        )
    return pairs


def _manual_pairs():
    pairs = []
    for label, model_spec, full_spec, locres_spec, half_a_spec, half_b_spec in DATASET_PAIRS:
        model_id = tuple(int(p) for p in str(model_spec).strip().lstrip("#").split("."))
        models = [m for m in session.models.list()
                  if isinstance(m, AtomicStructure) and m.id == model_id]
        if len(models) != 1:
            raise ValueError(f"Expected one atomic model matching {model_spec}; found {len(models)}.")
        pairs.append((label, models[0], _find_volume(full_spec), _find_volume(locres_spec),
                      _find_volume(half_a_spec), _find_volume(half_b_spec)))
    return pairs


scaling_masks = [m for m in session.models.list()
                 if isinstance(m, Volume) and _is_scaling_mask(m)]
if len(scaling_masks) != 1:
    raise ValueError(
        "Expected exactly one open volume whose filename contains 'mask'; "
        f"found {len(scaling_masks)}: "
        f"{[(f'#{m.id_string}', _filename(m)) for m in scaling_masks]}"
    )

pairs = _manual_pairs() if DATASET_PAIRS is not None else _automatic_pairs()
os.makedirs(OUTPUT_DIRECTORY, exist_ok=True)
if os.path.exists(OUTPUT_CSV):
    os.remove(OUTPUT_CSV)

runs = []
for label, model, full_map, locres_map, half_a, half_b in pairs:
    runs.append((label, model, locres_map, full_map, "full"))
    if half_a is not None:
        runs.append((label, model, locres_map, half_a, "half_A"))
    if half_b is not None:
        runs.append((label, model, locres_map, half_b, "half_B"))

print(f"Starting raw/low-pass/scaled analysis for {len(pairs)} dataset(s) and {len(runs)} map volumes.", flush=True)
for index, (label, model, locres_map, map_volume, partition) in enumerate(runs, start=1):
    safe_label = re.sub(r"[^\w.-]+", "_", str(label)).strip("_.") or f"dataset_{index}"
    image_path = os.path.join(
        OUTPUT_DIRECTORY, f"{index:02d}_{safe_label}_{partition}_combination_half_noq.png"
    )
    command = (
        f"runscript {_quote(ANALYSIS_SCRIPT)} {_spec(map_volume)} {_spec(model)} "
        f"{_spec(locres_map)} {_quote(label)} {_quote(OUTPUT_CSV)} "
        f"{_quote(image_path)} {partition}"
    )
    print(
        f"[{index}/{len(runs)}] {label} {partition}: map {_filename(map_volume)!r}, "
        f"model {_spec(model)}, locres {_filename(locres_map)!r}.", flush=True
    )
    run(session, command)
    print(f"[{index}/{len(runs)}] Finished {label} {partition}.", flush=True)

print(f"All results appended to {OUTPUT_CSV}.", flush=True)
