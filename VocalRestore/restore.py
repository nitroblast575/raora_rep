"""Batch stem separation and conservative vocal processing."""
import argparse
from pathlib import Path
import subprocess
import tempfile

RATE = 44100
ROOT = Path(__file__).resolve().parent
MODELS = {"kim": "mel_band_roformer_kim_ft3_unwa.ckpt",
          "bs": "model_bs_roformer_ep_317_sdr_12.9755.ckpt"}
FORMATS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac", ".aiff", ".opus"}


def convert(src, dst, effects="anull"):
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-n", "-i", str(src),
                    "-vn", "-af", effects, "-ar", str(RATE), "-ac", "2",
                    "-c:a", "pcm_f32le", str(dst)], check=True)


def process(src, dest, separator, noise):
    import numpy as np
    from scipy.io import wavfile

    dest.mkdir(parents=True, exist_ok=True)
    target = dest / src.name
    if target.exists():
        raise FileExistsError(f"Уже существует {target}")
    with tempfile.TemporaryDirectory(dir=dest) as folder:
        tmp = Path(folder)
        mix = tmp / "mix.wav"
        convert(src, mix)
        raw = tmp / "Vocals_RAW.wav"
        if separator is None:
            mix.rename(raw)
        else:
            samples = wavfile.read(mix)[1]
            stems = separator.separate_numpy(samples, sample_rate=RATE)
            voice = next(v for k, v in stems.items() if k.lower() == "vocals")
            if voice.shape != samples.shape or not np.isfinite(voice).all():
                raise ValueError("Некорректный размер или значения вокальной дорожки")
            wavfile.write(raw, RATE, voice.astype("float32"))
            wavfile.write(tmp / "Instrumental.wav", RATE, (samples - voice).astype("float32"))
            mix.unlink()
        clean = tmp / "Vocals_Clean.wav"
        filters = "highpass=f=55"
        if noise:
            filters += f",apad=pad_len=1102,afftdn=nr={noise}:nf=-50:tn=1,atrim=start_sample=1102,asetpts=PTS-STARTPTS"
        convert(raw, clean, filters)
        restored = tmp / "Vocals_Restored.wav"
        convert(clean, restored, "equalizer=f=3200:t=q:w=0.8:g=1.5")
        convert(restored, tmp / "Vocals_Modern.wav",
                "acompressor=threshold=0.125:ratio=2:attack=15:release=140:makeup=1.4,"
                "alimiter=limit=0.94:level=false:latency=true")
        tmp.rename(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, default=ROOT / "input")
    parser.add_argument("--out", type=Path, default=ROOT / "output")
    parser.add_argument("--model", choices=MODELS, default="kim")
    parser.add_argument("--vocals-only", action="store_true", help="Input is already isolated")
    parser.add_argument("--noise", type=int, choices=range(13), default=0)
    args = parser.parse_args()
    files = sorted(p for p in (args.source.iterdir() if args.source.is_dir() else [args.source])
                   if p.is_file() and p.suffix.lower() in FORMATS)
    if not files:
        parser.error("Добавьте аудиофайлы в input или укажите путь")
    separator = None
    if not args.vocals_only:
        from audio_separator.separator import Separator
        separator = Separator(model_file_dir=str(ROOT / "models"), sample_rate=RATE,
                              normalization_threshold=1.0, output_single_stem="Vocals")
        separator.load_model(model_filename=MODELS[args.model])
    failed = False
    for src in files:
        print(src, flush=True)
        try:
            process(src, args.out, separator, args.noise)
        except Exception as exc:
            print(f"Ошибка {src}: {exc!r}")
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
