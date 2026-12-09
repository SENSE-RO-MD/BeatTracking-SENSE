"""Beat-tracking backends used by the command-line demo."""

from pathlib import Path
from time import time


BEAST_WEIGHTS = Path(__file__).resolve().parent / "weights" / "BEAST_param.pt"


def beat_track(y, sr, method="librosa", weights_path=None, device="auto"):
    import librosa
    import numpy as np

    if method.lower() == "librosa":
        start = time()
        tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
        print("Librosa beat tracking time: {:.4f} seconds".format(time() - start))
        return tempo, beats, None

    if method.lower() != "beast":
        raise ValueError("Invalid method: {}".format(method))

    checkpoint_path = Path(weights_path) if weights_path else BEAST_WEIGHTS
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            "BEAST checkpoint not found: {}. Download the pretrained "
            "checkpoint and pass its path with --weights.".format(checkpoint_path)
        )

    import madmom
    import torch

    from BEAST.code.StreamingTransformer import TransformerModel

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    elif device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested for BEAST inference, but CUDA is not available"
        )
    device = torch.device(device)

    start = time()
    model = TransformerModel(
        ntoken=2,
        dmodel=256,
        nhead=8,
        d_hid=1024,
        nlayers=9,
        dropout=0.1,
        left_size=256,
        center_size=16,
        right_size=16,
    )
    checkpoint = torch.load(str(checkpoint_path), map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()

    spectrogram = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=4096,
        hop_length=1024,
        n_mels=128,
        fmin=30,
        fmax=11000,
    ).T
    spectrogram = librosa.power_to_db(spectrogram, ref=np.max)
    data = torch.from_numpy(spectrogram).float().to(device).unsqueeze(0)

    with torch.no_grad():
        prediction, tempo_prediction = model(data)

    beat_prediction = torch.sigmoid(prediction[0, :, 0]).cpu().numpy()
    downbeat_prediction = torch.sigmoid(prediction[0, :, 1]).cpu().numpy()

    beat_tracker = madmom.features.beats.DBNBeatTrackingProcessor(
        min_bpm=55.0,
        max_bpm=215.0,
        fps=44100 / 1024,
        transition_lambda=1,
        observation_lambda=11,
        online=True,
    )
    downbeat_tracker = madmom.features.downbeats.DBNDownBeatTrackingProcessor(
        beats_per_bar=[3, 4],
        min_bpm=55.0,
        max_bpm=215.0,
        fps=44100 / 1024,
        transition_lambda=80,
        observation_lambda=15,
        online=True,
    )

    beats = beat_tracker(beat_prediction)
    combined = np.stack(
        [
            np.maximum(beat_prediction - downbeat_prediction, 0),
            downbeat_prediction,
        ],
        axis=-1,
    )
    downbeats = downbeat_tracker(combined)
    downbeats = downbeats[downbeats[:, 1] == 1][:, 0]
    tempo = np.argmax(tempo_prediction.cpu().numpy()[0])

    print("BEAST beat tracking time: {:.4f} seconds".format(time() - start))
    return tempo, beats, downbeats
