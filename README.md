# ChimeraX Toolkit

Utilities for making synchronized, color-zoned volume and structure morph movies in UCSF ChimeraX 1.12.

## Paired morph frame renderer

`chimerax_paired_colored_morph_frames.py` creates a structure morph and a volume morph from two endpoint structures and two endpoint maps. It synchronizes the model coordinate sets with volume interpolation fractions, applies `color zone` to the volume surface, and saves both the volume and model views as portrait PNG sequences from front, back, and top orientations. It then encodes `out`, `out-back`, and `out-back-out` MP4 variants at 25 fps.

Before running, open both endpoint structures and both endpoint maps in ChimeraX. Edit the settings near the top of the script to match their model IDs, residue color ranges, contour threshold, and output folder. Run it from the ChimeraX command line:

```text
runscript /path/to/chimerax_paired_colored_morph_frames.py
```

The default image size is 1440 x 2560. PNGs are written beneath `OUTPUT_DIR/images/{front,back,top}`. Movies are written to `OUTPUT_DIR`; the `out-back` and `out-back-out` variants are placed in matching subdirectories.

FFmpeg is required to encode movies. Set `FFMPEG_PATH` in the Python script if FFmpeg is not at `/opt/homebrew/bin/ffmpeg`.

## Encode existing frames

`encode_paired_colored_morph_frames.sh` encodes existing PNG sequences without rerunning ChimeraX. Set `FRAME_DIR`, `MODEL_PREFIX`, and `VOLUME_PREFIX` near the top to match the renderer's settings and generated source-name prefixes, then run:

```bash
bash encode_paired_colored_morph_frames.sh
```

This requires Bash, FFmpeg, and 26 PNGs for each type/view combination.
