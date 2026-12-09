# Beat Tracking Demo

A small command-line demo for beat and downbeat tracking. Librosa is the
default backend; the optional BEAST backend uses the pretrained streaming
Transformer model.

## Setup

Use Python 3.10 or 3.11. From this directory, create and activate a virtual
environment, then install the default dependencies:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run

Pass an audio file as the required positional argument. The default backend
prints detected beats and the estimated tempo:

```powershell
python predict.py "path\to\audio.mp3"
```

Analyze a time range and write the results to CSV:

```powershell
python predict.py "path\to\audio.mp3" --start 70 --duration 10 --output beats.csv
```

CSV event times are in seconds from the start of the original audio, even when
`--start` is used. The Librosa backend detects beats but does not estimate
downbeats.

The optional `--visualize` mode saves an MP4 and opens waveform playback.
Install its dependencies; the optional dependencies include a bundled FFmpeg:

```powershell
python -m pip install -r requirements-visualizer.txt
python predict.py "path\to\audio.mp3" --start 70 --duration 10 --visualize --video-output demo.mp4
```

The default video path is `output.mp4`. Use `--ffmpeg` to override the bundled
FFmpeg executable. For BEAST predictions, also install `requirements-beast.txt`
and pass `--method beast` with the checkpoint path.

## Optional BEAST backend

Install its additional dependencies:

```powershell
python -m pip install -r requirements-beast.txt
```

Download the [pretrained BEAST checkpoint](https://drive.google.com/file/d/17yiv4cIsI1rBL8vUAtAVJN1pUPXQOAhl/view)
and provide its local path:

```powershell
python predict.py "path\to\audio.mp3" --method beast --weights "weights\BEAST_param.pt"
```

BEAST automatically uses CUDA when available and otherwise runs on CPU. To
choose explicitly, pass `--device cpu` or `--device cuda`. The checkpoint is
not included in this repository; `weights/` is ignored by Git.

## Project contents

- `predict.py` is the supported command-line entry point.
- `beattrack.py` implements the Librosa and BEAST backends.
- `BEAST/` contains the upstream BEAST model code and its license.
- `requirements.txt` contains the default Librosa dependencies.
- `requirements-beast.txt` contains dependencies for BEAST inference.
- `requirements-visualizer.txt` contains the optional Pygame and video-rendering dependencies.

Audio, model checkpoints, generated media, and local environment files are
excluded from version control. Only publish audio and model files when you
have permission to redistribute them. The license in `BEAST/LICENSE` applies
to the upstream BEAST code; confirm the licensing for any other material
before publishing.
