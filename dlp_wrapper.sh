#!/usr/bin/zsh
# Download a song + its cover with yt-dlp, then make a karaoke video from it.
#
# Usage: ./dlp_wrapper.sh <URL> <ARTIST> <SONG> [--clean|--no-clean] [extra karaoke-gen options...]
#   e.g. ./dlp_wrapper.sh "https://www.youtube.com/watch?v=C1L4KXgBAyo" "Bladee" "50SACINMYSOCIDGAF"
#        ./dlp_wrapper.sh "<URL>" "Spazma" "Wielkodupna Darianna" --no-clean
#
# --clean (default): after a successful run, delete the leftover pipeline files from the
#   song folder (working copy of the video, unused stems, review previews, title/end
#   screens, debug text files). Kept: the (With Vocals).mp4 video, the .lrc lyrics and the
#   files a re-render reuses (Original.wav, lyrics/... (Lyrics Corrections).json, the
#   separated vocals/instrumentals).
# --no-clean: keep everything.
#
# ARTIST and SONG are used to find the lyrics (LRCLIB), so spell them like the release.

setopt err_exit no_unset pipe_fail

SCRIPT_DIR=${0:A:h}                     # repo root (where this script lives)
VENV_DIR=${SCRIPT_DIR:h}/.venv          # the project venv sits one level above the repo
DOWNLOAD_DIR=$SCRIPT_DIR/original_songs

# Video background made from the cover: filled (scaled + centre-cropped) to 16:9 at the
# render resolution (the karaoke video is rendered in 4K), then lightly blurred so the
# lyrics stay readable. Raise BLUR_SIGMA for more blur, 0 disables it.
BG_WIDTH=3840
BG_HEIGHT=2160
BLUR_SIGMA=${BLUR_SIGMA:-20}

#make sure the python venv is active
if [[ ${VIRTUAL_ENV:-} != $VENV_DIR ]]; then
    if [[ ! -f $VENV_DIR/bin/activate ]]; then
        print -u2 "error: venv not found at $VENV_DIR"
        exit 1
    fi
    source $VENV_DIR/bin/activate
fi
if ! command -v karaoke-gen >/dev/null; then
    print -u2 "error: karaoke-gen is not installed in $VENV_DIR"
    exit 1
fi

#pass the URL variable as an argument when launching the script
if (( $# < 3 )); then
    print -u2 "usage: ${0:t} <URL> <ARTIST> <SONG> [--clean|--no-clean] [extra karaoke-gen options...]"
    exit 1
fi
URL=$1
ARTIST=$2
SONG=$3
shift 3

# Wrapper options; anything else is passed on to karaoke-gen
CLEAN=1
KARAOKE_GEN_ARGS=()
for arg in "$@"; do
    case $arg in
        --clean)    CLEAN=1 ;;
        --no-clean) CLEAN=0 ;;
        *)          KARAOKE_GEN_ARGS+=("$arg") ;;
    esac
done

#save the song in a directory original_songs alongside it's album cover
# Files are named "<ARTIST> - <SONG>.mp3" / ".jpg". --print after_move:filepath outputs the final path of the
# audio file once extraction is done, which is the song path we need below.
mkdir -p $DOWNLOAD_DIR
FILE_NAME="$ARTIST - $SONG"
FILE_NAME=${FILE_NAME//\//_}            # a "/" in a name would create a sub-directory
FILE_NAME=${FILE_NAME//\%/%%}           # "%" is special in yt-dlp output templates
SONG_PATH=$(yt-dlp \
    --no-playlist \
    -x --audio-format mp3 --audio-quality 0 \
    --write-thumbnail --convert-thumbnails jpg \
    -P $DOWNLOAD_DIR \
    -o "$FILE_NAME.%(ext)s" \
    --print after_move:filepath \
    --no-simulate \
    -- "$URL")

#source the song dir from the yt-dlp output
if [[ -z $SONG_PATH || ! -f $SONG_PATH ]]; then
    print -u2 "error: yt-dlp did not produce an audio file (got: '$SONG_PATH')"
    exit 1
fi
print "Downloaded: $SONG_PATH"
COVER_PATH=${SONG_PATH:r}.jpg

# Blurred cover as the video background (falls back to the default black background)
STYLE_ARGS=()
if [[ -f $COVER_PATH ]]; then
    print "Cover:      $COVER_PATH"
    BACKGROUND_PATH="${SONG_PATH:r} (Background).jpg"
    # YouTube thumbnails are 16:9 with the (square) cover in the middle and flat-coloured
    # bars around it: trim those bars first, then fill the frame with the cover itself.
    python - "$COVER_PATH" "$BACKGROUND_PATH" $BG_WIDTH $BG_HEIGHT $BLUR_SIGMA <<'PYTHON'
import sys
from PIL import Image, ImageChops, ImageFilter, ImageOps

cover_path, out_path = sys.argv[1], sys.argv[2]
width, height, sigma = int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])

img = Image.open(cover_path).convert("RGB")

# Bounding box of everything that differs from the corner colour (JPEG noise tolerated)
corner = img.getpixel((0, 0))
diff = ImageChops.difference(img, Image.new("RGB", img.size, corner)).convert("L")
bbox = diff.point(lambda v: 255 if v > 30 else 0).getbbox()
if bbox:
    box_w, box_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    # Only trim when that leaves a real picture (not a near-uniform image)
    if box_w * box_h >= 0.2 * img.width * img.height and (box_w, box_h) != img.size:
        img = img.crop(bbox)
        print(f"Trimmed cover bars: {bbox}")

img = ImageOps.fit(img, (width, height), method=Image.LANCZOS)  # scale to fill + centre crop
if sigma > 0:
    img = img.filter(ImageFilter.GaussianBlur(sigma))
img.save(out_path, quality=95)
PYTHON
    print "Background: $BACKGROUND_PATH"
    STYLE_ARGS=(
        --style_override "karaoke.background_image=$BACKGROUND_PATH"
        # Overriding any style switches karaoke-gen from its built-in fallback style to the
        # full default style, whose font is "Noto Sans"; keep the font the videos had so far.
        --style_override "karaoke.font=Arial"
    )
else
    print "No cover downloaded, using the default background"
fi

#run the karaoke-gen with the downloaded path
# Run from the repo root so the output lands in "<ARTIST> - <SONG>/" next to the others.
cd $SCRIPT_DIR
karaoke-gen --skip_transcription_review "${STYLE_ARGS[@]}" "$SONG_PATH" "$ARTIST" "$SONG" "${KARAOKE_GEN_ARGS[@]}"

# Remove the leftover pipeline files (only reached when karaoke-gen succeeded)
if (( CLEAN )); then
    # The song folder is named the way karaoke-gen sanitizes "<ARTIST> - <SONG>"
    TRACK_NAME=$(python -c 'import sys
from karaoke_gen.utils import sanitize_filename as s
print(f"{s(sys.argv[1])} - {s(sys.argv[2])}")' "$ARTIST" "$SONG")
    TRACK_DIR=$SCRIPT_DIR/$TRACK_NAME

    if [[ -z $TRACK_NAME || ! -d $TRACK_DIR ]]; then
        print -u2 "warning: song folder not found ($TRACK_DIR), skipping clean-up"
    elif [[ ! -f "$TRACK_DIR/$TRACK_NAME (With Vocals).mp4" ]]; then
        print -u2 "warning: no (With Vocals).mp4 in $TRACK_DIR, skipping clean-up"
    else
        LEFTOVERS=(
            "$TRACK_DIR/lyrics/$TRACK_NAME (With Vocals).mkv"(N)  # working copy of the video
            "$TRACK_DIR/lyrics/$TRACK_NAME (Karaoke).ass"(N)      # subtitles the render used
            "$TRACK_DIR"/lyrics/*.txt(N)                          # lyrics text versions for debugging
            "$TRACK_DIR/$TRACK_NAME (Vocals "<->%\).wav(N)       # quieter-vocals audio (rebuilt each run)
            "$TRACK_DIR"/stems/*htdemucs*(N)                      # extra stems nothing uses
            "$TRACK_DIR/$TRACK_NAME "\((Title|End)\).(jpg|png|mov)(N)  # intro/outro screens
            "$TRACK_DIR/$TRACK_NAME"(N/)                          # review-screen previews
        )
        if (( ${#LEFTOVERS} )); then
            print "Cleaning up ${#LEFTOVERS} leftover file(s)/folder(s) in $TRACK_DIR:"
            for f in $LEFTOVERS; do print -r -- "  ${f#$TRACK_DIR/}"; done
            rm -rf -- $LEFTOVERS
        fi
        rmdir -- "$TRACK_DIR/cache" 2>/dev/null || true  # only if empty
        print "Video: $TRACK_DIR/$TRACK_NAME (With Vocals).mp4"
    fi
fi
