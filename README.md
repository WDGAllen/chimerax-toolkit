# ChimeraX Toolkit

Utilities for synchronized volume and structure morphs, Fourier map filtering, and nucleotide density analysis in UCSF ChimeraX 1.12.

## Table of contents

- [Colour volume morph by model morph](#colour-volume-morph-by-model-morph)
  - [Paired morph frame renderer](#paired-morph-frame-renderer)
  - [Encode rendered morph frames](#encode-rendered-morph-frames)
- [Nucleotide occupancy and profiling](#nucleotide-occupancy-and-profiling)
  - [Nucleotide occupancy](#nucleotide-occupancy)
  - [Nucleotide density profiling and oriented-view replay](#nucleotide-density-profiling-and-oriented-view-replay)
  - [Fourier low-pass filtering](#fourier-low-pass-filtering)
- [PDB arrows](#pdb-arrows)

## Colour volume morph by model morph

### Paired morph frame renderer

`chimerax_paired_colored_morph_frames.py` creates synchronized structure and volume morphs, applies color zone from the matching structure frame, saves map and model PNGs in front/back/top views, and encodes out, out-back, and out-back-out MP4s at 25 fps. Open the two endpoint structures and maps, configure model IDs, residue colors, threshold, and output path near the top, then run:

```text
runscript /path/to/chimerax_paired_colored_morph_frames.py
```

Requires FFmpeg. PNGs are saved under `OUTPUT_DIR/images/{front,back,top}`; movie variants are grouped in matching motion folders.

### Encode rendered morph frames

`encode_paired_colored_morph_frames.sh` encodes already-rendered PNGs without rerunning ChimeraX. Configure the frame directory and model/map filename prefixes, then run with Bash and FFmpeg:

```bash
bash encode_paired_colored_morph_frames.sh
```

## Nucleotide occupancy and profiling

### Nucleotide occupancy

`nucleotide_occupancy_combination_half_noq.py` compares raw and low-pass-filtered nucleotide occupancy for full or half experimental maps, using local-resolution and scaling-mask volumes. It reports raw and shared masked-SD-scaled measurements and does not save derived maps. Open the input maps and atomic model, then run:

```text
runscript /path/to/nucleotide_occupancy_combination_half_noq.py #map #model #locres
```

Optional arguments set dataset label, CSV path, image path, and partition (`full`, `half_A`, or `half_B`). The batch driver `run_nucleotide_occupancy_batch_combination_half_noq.py` handles matching full/half-map datasets. Set `ANALYSIS_SCRIPT` to its installed path; define `DATASET_PAIRS` for ambiguous filenames.

### Nucleotide density profiling and oriented-view replay

`nucleotide_density_profiling.py` samples density along nucleotide paths using a rolling spherical average, writes CSV and plot outputs, and can export map/model images. Edit the configuration at the top for map/model selectors, site, sampling interval, sphere radius, smoothing, and output names, then run:

```text
runscript /path/to/nucleotide_density_profiling.py
```

Its command text records camera and clipping-plane settings and includes a shell/Python snippet for restoring the oriented view in another ChimeraX session, provided models use the same coordinates. An existing oriented view can be selected for reuse across datasets.

### Fourier low-pass filtering

`fourier_lowpass_maps.py` writes filtered copies of selected open maps without changing the originals. Arguments are map IDs, cutoff resolution in Å, filter type, and optional Butterworth order:

```text
runscript /path/to/fourier_lowpass_maps.py "#1,#3" 4.8 rect
runscript /path/to/fourier_lowpass_maps.py "#1,#3" 4.8 butterworth 10
```

Supported filters are `rect` and `butterworth`. With no arguments, edit its configuration block.

## PDB arrows

### Density profiles and map-filtered arrows

`pdbarrows_density_plots.py` registers density-profile plotting and map-filtered displacement-arrow commands in ChimeraX 1.12. It samples map density within a 2 Å tube around backbone Cα and carbonyl C atoms, calculates a centered 10-residue moving average, and normalizes each profile by its own maximum. `pdbarrows_map` draws arrows only for residues whose normalized profiles pass both the before and after thresholds. The companion `pdbarrows_chimerax.py` is required in the same directory; the density script loads it when run. Based on [https://github.com/sami-chaaban/PDBArrows](https://github.com/sami-chaaban/PDBArrows).

Load the commands in ChimeraX:

```text
runscript /path/to/pdbarrows_density_plots.py
```

Plot the normalized before/after density profiles:

```text
pdbarrows_density_plot #before/A #after/A #before_map #after_map output density_profile.png
```

Create displacement arrows where both map profiles meet their thresholds:

```text
pdbarrows_map #9/A #10/A #5 #8 0.40 0.40 output combined-c2-c3_0-40_pdbarrows_map_test_moved.bild scale 5
pdbarrows_map #9/A #10/A #5 #8 0.50 0.50 every 3 output every3-combined-c2-c3_0-50_pdbarrows_map_test_moved.bild scale 10
```

The two threshold values correspond to the before and after maps. `every N` combines each non-overlapping block of N consecutive qualifying residues into one arrow showing the mean displacement. `scale` multiplies arrow displacement; `large` scales arrow shaft and head radii.
