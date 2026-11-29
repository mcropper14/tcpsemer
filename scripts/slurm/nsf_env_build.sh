#!/bin/bash
# Build the NOTSOFAR-1 baseline env in $1 (node-local dir); repo is cloned to $1/repo.
# Pinned to the last versions that work with the baseline's torch 1.13.1 / numpy 1.23.5.
set -euo pipefail
E=$1; export UV_CACHE_DIR=$E/cache
COMMIT=6f58e08b008f7530ba4141f0aeb02447c70b6fd7
[ -d "$E/repo" ] || git clone -q https://github.com/microsoft/NOTSOFAR1-Challenge "$E/repo"
git -C "$E/repo" checkout -q $COMMIT
uv venv -q --seed "$E/v" --python 3.10
P="uv pip install -q --python $E/v/bin/python"
$P 'setuptools<70' wheel 'Cython<3.1' 'numpy==1.23.5'
$P torch==1.13.1+cu117 torchaudio==0.13.1+cu117 --find-links https://download.pytorch.org/whl/cu117/torch_stable.html --no-deps
$P typing_extensions
$P --no-build-isolation 'numpy==1.23.5' 'torch==1.13.1+cu117' 'nemo_toolkit[asr]==1.21.0' 'pytorch-lightning==2.0.7' \
   'huggingface_hub==0.17.3' 'transformers==4.33.3' 'datasets==2.14.7' 'pyarrow==14.0.2' 'fsspec==2023.10.0' \
   pandas==1.5.2 scipy==1.11.4 soundfile==0.12.1 omegaconf==2.3.0 psutil==5.9.7 sounddevice==0.4.6 tqdm==4.66.3 \
   librosa==0.10.1 matplotlib==3.8.2 simplejson==3.19.2 \
   openai-whisper==20240930 'triton==2.3.0' 'meeteval==0.4.3' imageio-ffmpeg \
   --find-links https://download.pytorch.org/whl/cu117/torch_stable.html
# Whisper shells out to ffmpeg
ln -sf "$("$E/v/bin/python" -c 'import imageio_ffmpeg as f; print(f.get_ffmpeg_exe())')" "$E/v/bin/ffmpeg"
