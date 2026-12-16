"""
Turns a folder of audio files (music tracks, recordings...) into clean clips: mono, optional resampling, cut into
segments of SECONDS, 16-bit WAV. This is the first step of the data: the clean clips that TEP then degrades.

    python -m xdenoise.prepare_audio <tracks> --out <clips> --seconds 10

Why cut: the full emulation takes ~0.5 GB of memory per 5 s of sound, and the training uses fixed-length clips.
Each segment is named <track>__s<index>.wav and listed in segments.jsonl with its track: segments of one track
are one group: the split before the training keeps a group in one set, so the model is not tested on tracks it saw.

Nothing else is changed: no segment is dropped (silences included: a real readout has them, and the model must
learn that noise only gives silence), and the segments keep their level in the file. segments.jsonl gives the peak
of the file, so that the emulation simulates each segment as in its whole file.
Only the end of a file shorter than one segment is dropped. Segments below -60 dBFS are marked `silent` (information).

Safe to stop and run again: tracks already in segments.jsonl are skipped.
"""
import argparse
import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from tqdm.auto import tqdm

SILENT_DBFS = -60  # RMS below this: marked silent in segments.jsonl
AUDIO = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".mp4", ".aiff", ".aif", ".opus"}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("input", help="folder of audio files (searched recursively)")
    p.add_argument("--out", required=True, help="folder of the clips, e.g. data/<name>/audio")
    p.add_argument("--seconds", type=float, default=10, help="length of a segment; 0: do not cut")
    p.add_argument("--sr", type=int, help="resample to this rate (default: keep the rate of each file)")
    args = p.parse_args(argv)

    src, out = Path(args.input).expanduser().resolve(), Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    index = out / "segments.jsonl"
    rows = [json.loads(l) for l in index.read_text().splitlines() if l.strip()] if index.exists() else []
    done = {r["source"] for r in rows}
    tracks = sorted(f for f in src.rglob("*") if f.is_file() and f.suffix.lower() in AUDIO and not f.is_relative_to(out))
    todo = [t for t in tracks if t.relative_to(src).as_posix() not in done]
    print(f"{len(tracks)} files in {src}, {len(tracks) - len(todo)} already prepared, {len(todo)} to prepare -> {out}")

    kept = dropped = 0
    with open(index, "a") as log:
        for track in tqdm(todo, unit="file"):
            source = track.relative_to(src).as_posix()
            try:
                y, sr = librosa.load(track, sr=args.sr, mono=True)
            except Exception as error:
                print(f"  cannot read {source}: {error}")
                continue
            n = int(args.seconds * sr) if args.seconds else len(y)
            track_peak = float(np.abs(y).max()) if len(y) else 0.0
            if track_peak > 1:  # float sources can exceed full scale: one gain for the whole track keeps the levels
                y, track_peak = 0.99 * y / track_peak, 0.99
            starts = list(range(0, max(len(y) - n, 0) + 1, n)) if len(y) >= n else [0]  # a short file stays whole
            new = []
            for i, start in enumerate(starts):
                seg = y[start:start + n]
                if len(seg) == 0 or (args.seconds and len(seg) < sr):  # when cutting: no file under 1 s
                    dropped += 1
                    continue
                rms = np.sqrt(np.mean(seg.astype(np.float64) ** 2))
                is_silent = bool(rms == 0 or 20 * np.log10(rms) < SILENT_DBFS)
                name = Path(source).with_suffix("")
                rel = (name.with_name(f"{name.name}__s{i:04d}") if args.seconds else name).as_posix() + ".wav"
                (out / rel).parent.mkdir(parents=True, exist_ok=True)
                part = out / (rel + ".part")
                sf.write(part, seg, sr, subtype="PCM_16", format="WAV")
                part.replace(out / rel)
                new.append({"file_name": rel, "source": source, "group": source, "start_s": round(start / sr, 4),
                            "duration_s": round(len(seg) / sr, 4), "sample_rate": sr, "track_peak": round(track_peak, 6),
                            "silent": is_silent})
            # the track's rows are written once all its segments are on disk: a stop never leaves half a track listed
            log.write("".join(json.dumps(r) + "\n" for r in new) or json.dumps({"file_name": None, "source": source}) + "\n")
            log.flush()
            kept += len(new)
    print(f"{kept} clips written" + (f", {dropped} files shorter than 1 s skipped" if dropped else ""))


if __name__ == "__main__":
    main()
