# ChimeraX Toolkit

Utilities for synchronized volume and structure morphs, Fourier map filtering, and nucleotide density analysis in UCSF ChimeraX 1.12.

## Paired morph frame renderer

`chimerax_paired_colored_morph_frames.py` creates synchronized structure and volume morphs, applies color zone from the matching structure frame, saves both map and model PNGs in front/back/top views, and encodes out, out-back, and out-back-out MP4s at 25 fps. Open the two endpoint structures and maps, configure model IDs, residue colors, threshold, and output path near the top, then run:

```text
runscript /path/to/chimerax_paired_colored_morph_frames.py
```

Requires FFmpeg. PNGs are saved under `OUTPUT_DIR/images/{front,back,top}`; movie variants are grouped in matching motion folders.

## Fourier low-pass maps

`fourier_lowpass_maps.py` writes filtered copies of selected open maps without changing the originals. Arguments are map IDs, cutoff resolution in Å, filter type, and optional Butterworth order:

```text
runscript /path/to/fourier_lowpass_maps.py "#1,#3" 4.8 rect
runscript /path/to/fourier_lowpass_maps.py "#1,#3" 4.8 butterworth 10
```

Supported filters are `rect` and `butterworth`. With no arguments, edit its configuration block.

## Nucleotide occupancy (half maps, no synthetic q)

`nucleotide_occupancy_combination_half_noq.py` compares raw and low-pass-filtered nucleotide occupancy for full or half experimental maps, using local-resolution and scaling-mask volumes. It reports raw and shared masked-SD-scaled measurements and does not save derived maps. Open the input maps and atomic model, then run:

```text
runscript /path/to/nucleotide_occupancy_combination_half_noq.py #map #model #locres
```

Optional arguments set dataset label, CSV path, image path, and partition (`full`, `half_A`, or `half_B`). The batch driver `run_nucleotide_occupancy_batch_combination_half_noq.py` handles matching full/half-map datasets. Set `ANALYSIS_SCRIPT` to its installed path; define `DATASET_PAIRS` for ambiguous filenames.

## Nucleotide density profiling and oriented-view replay

`nucleotide_density_profiling.py` samples density along nucleotide paths using a rolling spherical average, writes CSV and plot outputs, and can export map/model images. Edit the configuration at the top for map/model selectors, site, sampling interval, sphere radius, smoothing, and output names, then run:

```text
runscript /path/to/nucleotide_density_profiling.py
```

Its command text records camera and clipping-plane settings and includes a shell/Python snippet for restoring the oriented view in another ChimeraX session, provided models use the same coordinates. An existing oriented view can be selected for reuse across datasets.

## Encode existing morph frames

`encode_paired_colored_morph_frames.sh` encodes already-rendered PNGs without rerunning ChimeraX. Configure frame directory and model/map filename prefixes, then run with Bash and FFmpeg:

```bash
bash encode_paired_colored_morph_frames.sh
```
