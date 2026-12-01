#!/bin/bash
set -euo pipefail

# Encode each already-rendered volume/model view sequence in three directions.
FRAME_DIR="$HOME/Desktop/chimerax_paired_morph_frames"
IMAGE_DIR="$FRAME_DIR/images"
FRAMES=26
FPS=25
FFMPEG="/opt/homebrew/bin/ffmpeg"
# Set these to the source filenames (without extensions), in endpoint order.
MODEL_PREFIX="structure_a_structure_b"
VOLUME_PREFIX="map_a_map_b"

if [[ ! -x "$FFMPEG" ]]; then
    echo "ffmpeg not found at $FFMPEG" >&2
    exit 1
fi

temp_dir="$(mktemp -d "$FRAME_DIR/movie_frames.XXXXXX")"
trap 'rm -rf "$temp_dir"' EXIT

for kind in volume model; do
    if [[ "$kind" == "volume" ]]; then
        prefix="$VOLUME_PREFIX"
    else
        prefix="$MODEL_PREFIX"
    fi
    for view in front back top; do
        for motion in out out-back out-back-out; do
            case "$motion" in
                out)
                    source_frames="$(seq 1 "$FRAMES")"
                    ;;
                out-back)
                    source_frames="$(seq 1 "$FRAMES") $(seq "$((FRAMES - 1))" -1 1)"
                    ;;
                out-back-out)
                    source_frames="$(seq 1 "$FRAMES") $(seq "$((FRAMES - 1))" -1 1) $(seq 2 "$FRAMES")"
                    ;;
            esac

            seq_num=1
            for source_num in $source_frames; do
                source="$IMAGE_DIR/$view/${prefix}_frame_$(printf '%04d' "$source_num").png"
                target="$temp_dir/frame_$(printf '%04d' "$seq_num").png"
                if [[ ! -f "$source" ]]; then
                    echo "Missing input frame: $source" >&2
                    exit 1
                fi
                cp "$source" "$target"
                seq_num=$((seq_num + 1))
            done

            movie_dir="$FRAME_DIR"
            if [[ "$motion" != "out" ]]; then
                movie_dir="$FRAME_DIR/$motion"
                mkdir -p "$movie_dir"
            fi
            output="$movie_dir/${prefix}_${view}_${motion}.mp4"
            "$FFMPEG" -y -hide_banner -loglevel error \
                -framerate "$FPS" -i "$temp_dir/frame_%04d.png" \
                -c:v libx264 -pix_fmt yuv420p -r "$FPS" "$output"
            rm -f "$temp_dir"/frame_*.png
            echo "Created $output at ${FPS} fps."
        done
    done
done
