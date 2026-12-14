#!/usr/bin/zsh
# Download a song + its cover with yt-dlp, then make a karaoke video from it.
#
# Usage: ./dlp_wrapper.sh <URL> <ARTIST> <SONG> [extra karaoke-gen options...]
#   e.g. ./dlp_wrapper.sh "https://www.youtube.com/watch?v=C1L4KXgBAyo" "Bladee" "50SACINMYSOCIDGAF"
#        ./dlp_wrapper.sh "<URL>" "Spazma" "Wielkodupna Darianna" --skip_transcription_review
#
# ARTIST and SONG are used to find the lyrics (LRCLIB), so spell them like the release.

setopt err_exit no_unset pipe_fail

SCRIPT_DIR=${0:A:h}                     # repo root (where this script lives)
VENV_DIR=${SCRIPT_DIR:h}/.venv          # the project venv sits one level above the repo
DOWNLOAD_DIR=$SCRIPT_DIR/original_songs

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
    print -u2 "usage: ${0:t} <URL> <ARTIST> <SONG> [extra karaoke-gen options...]"
    exit 1
fi
URL=$1
ARTIST=$2
SONG=$3
shift 3                                 # anything left is passed on to karaoke-gen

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
[[ -f $COVER_PATH ]] && print "Cover:      $COVER_PATH" || print "No cover downloaded"

#run the karaoke-gen with the downloaded path
# Run from the repo root so the output lands in "<ARTIST> - <SONG>/" next to the others.
cd $SCRIPT_DIR
karaoke-gen --skip_transcription_review "$SONG_PATH" "$ARTIST" "$SONG" "$@"
