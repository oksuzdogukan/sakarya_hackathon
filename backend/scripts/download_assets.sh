#!/usr/bin/env bash
# Repoda olmayan model dosyalarını indirir (yüz verisi göndermez; yalnız GET).
set -euo pipefail
A="$(cd "$(dirname "$0")/../.." && pwd)/assets"
mkdir -p "$A/mediapipe" "$A/mica"
get() { [ -s "$2" ] && { echo "var: $2"; return; }; echo "indiriliyor: $2"; curl -fsSL -o "$2" "$1"; }
get https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task "$A/mediapipe/face_landmarker.task"
get https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite "$A/mediapipe/selfie_multiclass_256x256.tflite"
get https://raw.githubusercontent.com/google-ai-edge/mediapipe/master/mediapipe/modules/face_geometry/data/canonical_face_model.obj "$A/mediapipe/canonical_face_model.obj"
get https://raw.githubusercontent.com/Zielon/metrical-tracker/master/flame/mediapipe/mediapipe_landmark_embedding.npz "$A/mica/mediapipe_landmark_embedding.npz"
echo tamam
