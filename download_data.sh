#!/bin/bash
# Downloads ONLY the TESS audio folder (about 270 MB) from a public GitHub mirror.
# Alternative: download "TESS Toronto Emotional Speech Set" from Kaggle and
# unzip it into data/TESS/ (any folder layout works - the script searches for *.wav).
set -e
git clone --filter=blob:none --no-checkout --depth 1 https://github.com/marcogdepinto/Emotion-Classification-Ravdess.git tmp_tess
cd tmp_tess
git sparse-checkout init --cone
git sparse-checkout set TESS_Toronto_emotional_speech_set_data
git checkout
cd ..
mkdir -p data
mv tmp_tess/TESS_Toronto_emotional_speech_set_data data/TESS
rm -rf tmp_tess
echo "Done. $(find data/TESS -name '*.wav' | wc -l) wav files in data/TESS"
