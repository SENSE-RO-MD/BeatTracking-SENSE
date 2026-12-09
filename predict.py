"""Run beat tracking on an audio file and print or save the detected events."""

import argparse
import csv
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Detect beats and downbeats in an audio file."
    )
    parser.add_argument("audio", type=Path, help="Path to an audio file")
    parser.add_argument(
        "--method",
        choices=("librosa", "beast"),
        default="librosa",
        help="Beat-tracking model (default: librosa)",
    )
    parser.add_argument(
        "--start",
        type=float,
        default=0.0,
        help="Start time in seconds (default: 0)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        help="Audio duration to analyze in seconds (default: through end of file)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional CSV output path; event times are relative to the original audio",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help=(
            "Save an MP4 and open waveform playback "
            "(install requirements-visualizer.txt and FFmpeg)"
        ),
    )
    parser.add_argument(
        "--video-output",
        type=Path,
        default=Path("output.mp4"),
        help="MP4 output path when --visualize is used (default: output.mp4)",
    )
    parser.add_argument(
        "--ffmpeg",
        type=Path,
        help="Override the FFmpeg binary bundled with requirements-visualizer.txt",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        help="BEAST checkpoint path (default: weights/BEAST_param.pt)",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="BEAST inference device (default: auto-select)",
    )
    args = parser.parse_args()

    if args.start < 0:
        parser.error("--start must be zero or greater")
    if args.duration is not None and args.duration <= 0:
        parser.error("--duration must be greater than zero")
    if not args.audio.is_file():
        parser.error("audio file does not exist: {}".format(args.audio))
    if args.method == "librosa" and args.weights is not None:
        parser.error("--weights can only be used with --method beast")
    if args.method == "librosa" and args.device != "auto":
        parser.error("--device can only be used with --method beast")

    return args


def main():
    args = parse_args()

    import librosa
    import numpy as np

    from beattrack import beat_track

    audio, sample_rate = librosa.load(
        str(args.audio),
        sr=44100,
        offset=args.start,
        duration=args.duration,
    )
    if audio.size == 0:
        raise ValueError(
            "No audio was loaded; check that --start and --duration are within "
            "the audio file."
        )
    tempo, beats, downbeats = beat_track(
        audio,
        sample_rate,
        args.method,
        weights_path=args.weights,
        device=args.device,
    )

    if args.method == "librosa":
        beat_times = librosa.frames_to_time(beats, sr=sample_rate)
        downbeat_times = (
            librosa.frames_to_time(downbeats, sr=sample_rate)
            if downbeats is not None
            else []
        )
    else:
        beat_times = beats
        downbeat_times = downbeats if downbeats is not None else []

    beat_events = [(float(time) + args.start, "beat") for time in beat_times]
    downbeat_events = [
        (float(time) + args.start, "downbeat") for time in downbeat_times
    ]
    events = sorted(beat_events + downbeat_events)
    tempo_bpm = float(np.asarray(tempo).reshape(-1)[0])

    print("Method: {}".format(args.method))
    print("Tempo: {:.1f} BPM".format(tempo_bpm))
    print("Beats: {}".format(len(beat_events)))
    print("Downbeats: {}".format(len(downbeat_events)))

    if args.output is not None:
        with args.output.open("w", newline="", encoding="utf-8") as output_file:
            writer = csv.writer(output_file)
            writer.writerow(("time_seconds", "event"))
            writer.writerows(
                (("{:.6f}".format(time), event) for time, event in events)
            )
        print("Saved events to {}".format(args.output))
    else:
        for time, event in events:
            print("{:.3f}s {}".format(time, event))

    if args.visualize:
        render_video(
            audio,
            sample_rate,
            beat_times,
            downbeat_times,
            tempo_bpm,
            args.video_output,
            args.ffmpeg,
        )
        visualize(audio, sample_rate, beat_times, downbeat_times, tempo_bpm)


def render_video(
    audio,
    sample_rate,
    beat_times,
    downbeat_times,
    tempo,
    output_path,
    ffmpeg_path,
):
    import subprocess
    import tempfile

    import cv2
    import numpy as np
    import soundfile as sf

    if ffmpeg_path is None:
        import imageio_ffmpeg

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    else:
        ffmpeg = str(ffmpeg_path)

    width, height = 1200, 400
    fps = 60
    window_seconds = 5.0
    total_duration = len(audio) / sample_rate
    total_frames = max(1, int(total_duration * fps))
    samples_per_pixel = max(1, sample_rate // 100)
    pixel_count = max(1, (len(audio) + samples_per_pixel - 1) // samples_per_pixel)
    padded_audio = np.pad(
        audio,
        (0, pixel_count * samples_per_pixel - len(audio)),
    )
    waveform = np.max(
        np.abs(padded_audio.reshape(pixel_count, samples_per_pixel)),
        axis=1,
    )
    if waveform.max() > 0:
        waveform /= waveform.max()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="beat-tracking-") as temp_dir:
        audio_path = Path(temp_dir) / "segment.wav"
        silent_video_path = Path(temp_dir) / "video_silent.mp4"
        sf.write(str(audio_path), audio, sample_rate)
        writer = cv2.VideoWriter(
            str(silent_video_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            writer.release()
            raise RuntimeError("OpenCV could not open the video writer")

        def time_to_x(event_time, elapsed):
            return int(
                width // 2 + (event_time - elapsed) / window_seconds * width
            )

        try:
            for frame_index in range(total_frames):
                elapsed = frame_index / fps
                time_start = max(0.0, elapsed - window_seconds / 2)
                time_end = min(total_duration, elapsed + window_seconds / 2)
                first_pixel = int(time_start * pixel_count / total_duration)
                last_pixel = min(
                    pixel_count,
                    int(time_end * pixel_count / total_duration),
                )
                frame = np.full(
                    (height, width, 3),
                    (25, 15, 15),
                    dtype=np.uint8,
                )
                center_x, center_y = width // 2, height // 2

                for index in range(first_pixel, last_pixel):
                    position = index / pixel_count * total_duration
                    x = time_to_x(position, elapsed)
                    if 0 <= x < width:
                        amplitude = int(waveform[index] * center_y * 0.9)
                        intensity = int(80 + 175 * waveform[index])
                        cv2.line(
                            frame,
                            (x, center_y - amplitude),
                            (x, center_y + amplitude),
                            (intensity, intensity // 2, 30),
                            1,
                        )

                for event_times, color in (
                    (beat_times, (60, 220, 60)),
                    (downbeat_times, (220, 60, 60)),
                ):
                    for event_time in event_times:
                        if time_start <= event_time <= time_end:
                            x = time_to_x(event_time, elapsed)
                            if 0 <= x < width:
                                cv2.line(frame, (x, 0), (x, height), color, 2)

                cv2.line(
                    frame,
                    (center_x, 0),
                    (center_x, height),
                    (50, 220, 255),
                    2,
                )
                cv2.putText(
                    frame,
                    "Time: {:.2f}s / {:.2f}s".format(elapsed, total_duration),
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (200, 200, 200),
                    1,
                )
                cv2.putText(
                    frame,
                    "Tempo: {:.1f} BPM".format(tempo),
                    (10, 55),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (200, 200, 200),
                    1,
                )
                writer.write(frame)
        finally:
            writer.release()

        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-i",
                str(silent_video_path),
                "-i",
                str(audio_path),
                "-c:v",
                "libx264",
                "-c:a",
                "aac",
                "-shortest",
                str(output_path.resolve()),
            ],
            check=True,
        )

    print("Saved video to {}".format(output_path))


def visualize(audio, sample_rate, beat_times, downbeat_times, tempo):
    import tempfile
    from pathlib import Path

    import pygame
    import numpy as np
    import soundfile as sf

    width, height = 1200, 400
    window_seconds = 5.0
    total_duration = len(audio) / sample_rate
    samples_per_pixel = max(1, sample_rate // 100)
    pixel_count = max(1, (len(audio) + samples_per_pixel - 1) // samples_per_pixel)
    padded_audio = np.pad(
        audio,
        (0, pixel_count * samples_per_pixel - len(audio)),
    )
    waveform = np.max(
        np.abs(padded_audio.reshape(pixel_count, samples_per_pixel)),
        axis=1,
    )
    if waveform.max() > 0:
        waveform /= waveform.max()

    background = (15, 15, 25)
    beat_color = (60, 220, 60)
    downbeat_color = (220, 60, 60)
    playhead_color = (255, 220, 50)
    text_color = (200, 200, 200)

    pygame.init()
    playback_path = None
    try:
        # pygame.init() may already have initialized the mixer with defaults.
        pygame.mixer.quit()
        pygame.mixer.init(frequency=sample_rate, size=-16, channels=1)
        mixer_format = pygame.mixer.get_init()
        if mixer_format is None:
            raise RuntimeError("Pygame audio mixer failed to initialize")
        mixer_frequency = mixer_format[0]

        playback_audio = audio
        if mixer_frequency != sample_rate:
            import librosa

            playback_audio = librosa.resample(
                y=audio,
                orig_sr=sample_rate,
                target_sr=mixer_frequency,
            )

        temporary_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        playback_path = Path(temporary_file.name)
        temporary_file.close()
        sf.write(
            str(playback_path),
            playback_audio,
            mixer_frequency,
            subtype="PCM_16",
        )

        screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption("Beat Tracker - {:.1f} BPM".format(tempo))
        clock = pygame.time.Clock()
        font = pygame.font.SysFont("consolas", 18)
        sound = pygame.mixer.Sound(str(playback_path))
        sound.play()
        start_time = pygame.time.get_ticks() / 1000.0
        running = True

        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    running = False

            elapsed = pygame.time.get_ticks() / 1000.0 - start_time
            if elapsed >= total_duration:
                running = False

            screen.fill(background)
            center_x, center_y = width // 2, height // 2
            time_start = max(0.0, elapsed - window_seconds / 2)
            time_end = min(total_duration, elapsed + window_seconds / 2)
            first_pixel = int(time_start * pixel_count / total_duration)
            last_pixel = min(
                pixel_count,
                int(time_end * pixel_count / total_duration),
            )

            for index in range(first_pixel, last_pixel):
                position = index / pixel_count * total_duration
                x = int(center_x + (position - elapsed) / window_seconds * width)
                amplitude = int(waveform[index] * center_y * 0.9)
                intensity = int(80 + 175 * waveform[index])
                color = (30, intensity // 2, intensity)
                pygame.draw.line(
                    screen,
                    color,
                    (x, center_y - amplitude),
                    (x, center_y + amplitude),
                )

            for event_times, color in (
                (beat_times, beat_color),
                (downbeat_times, downbeat_color),
            ):
                for event_time in event_times:
                    if time_start <= event_time <= time_end:
                        x = int(
                            center_x
                            + (event_time - elapsed) / window_seconds * width
                        )
                        pygame.draw.line(screen, color, (x, 0), (x, height), 2)

            pygame.draw.line(
                screen,
                playhead_color,
                (center_x, 0),
                (center_x, height),
                2,
            )
            elapsed_label = font.render(
                "Time: {:.2f}s / {:.2f}s".format(elapsed, total_duration),
                True,
                text_color,
            )
            tempo_label = font.render(
                "Tempo: {:.1f} BPM".format(tempo),
                True,
                text_color,
            )
            screen.blit(elapsed_label, (10, 10))
            screen.blit(tempo_label, (10, 35))
            pygame.display.flip()
            clock.tick(60)
    finally:
        pygame.quit()
        if playback_path is not None:
            playback_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
