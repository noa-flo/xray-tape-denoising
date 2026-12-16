"""
Downloads the audio of a Hugging Face dataset stored as Parquet (one Audio column) into a folder of audio files,
the way in for `prepare_audio.py`. We used it for MUSDB18-HQ.

    python -m xdenoise.fetch_hf_audio danjacobellis/musdb18HQ --out <tracks> --where instrument=mixture --name folder \
        --exclude <clips of another dataset>

One Parquet file at a time: it is downloaded, the rows kept are written as files, then it is deleted,
so the disk only holds the audio kept (MUSDB18-HQ: 27 GB downloaded, the mixtures kept).
Each file goes to OUT/<name>, flat (no folders, no splits): the name is the file name of the `path` column (or of
the path stored with the audio), or with --name folder the name of its folder
(MUSDB18: musdb18hq/train/<song>/mixture.wav -> <song>.wav). Two rows with the same name stop the script.

--where column=value keeps only the rows with this value (several: all must hold).
--exclude DIR skips the tracks already in another set of clips (DIR: clips or tracks of that set), so the same song
is never in two datasets, one in train and the other in test. A row is skipped when one part of its name, without
spaces, case and punctuation, is the name of a track of DIR (MUSDB18 "A Classic Education - NightOwl/mixture.wav"
and MedleyDB "AClassicEducation_NightOwl__s0003.wav" are the same track). The tracks skipped are listed in OUT/excluded.txt.

Safe to stop and run again: the Parquet files done are listed in OUT/fetched.txt and not downloaded again.
"""
import argparse
import json
import re
from pathlib import Path, PurePosixPath

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from tqdm.auto import tqdm

AUDIO = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".mp4", ".aiff", ".aif", ".opus"}


def flat(rel, by):
    """New name of a file: `a/<song>/mixture.wav` -> `<song>.wav` (by folder), or its own name (by file)."""
    p = PurePosixPath(rel)
    if by == "file" or len(p.parts) == 1:
        return p.name
    tail = re.search(r"(__[sc]\d+)+$", p.stem)  # segment and copy indices of prepare_audio.py
    return p.parent.name + (tail.group(0) if tail else "") + p.suffix


def norm(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def track_names(folder):
    """Normalized names of the tracks of a folder of clips or tracks (`<track>__s0003.wav` -> track)."""
    names = set()
    for f in Path(folder).rglob("*"):
        if f.suffix.lower() in AUDIO:
            names.add(norm(re.sub(r"__s\d+$", "", f.stem)))
        elif f.name == "segments.jsonl":
            names |= {norm(Path(json.loads(l)["source"]).stem) for l in f.read_text().splitlines() if l.strip()}
    return names - {""}


def audio_column(schema):
    """The column of type Audio in the Hugging Face features, else the first struct column with `bytes`."""
    meta = (schema.metadata or {}).get(b"huggingface")
    if meta:
        for name, feature in json.loads(meta).get("info", {}).get("features", {}).items():
            if isinstance(feature, dict) and feature.get("_type") == "Audio":
                return name
    for field in schema:
        if hasattr(field.type, "get_field_index") and field.type.get_field_index("bytes") >= 0:
            return field.name
    raise SystemExit(f"no audio column in {schema.names}")


def out_name(row, audio, index):
    name = row.get("path") or (audio or {}).get("path") or f"{index:06d}.wav"
    name = PurePosixPath(str(name).replace("\\", "/"))
    if name.suffix.lower() not in AUDIO:
        name = name.with_name(name.name + PurePosixPath((audio or {}).get("path") or "x.wav").suffix)
    return PurePosixPath(*[p for p in name.parts if p not in ("/", "..", ".")])


def main(argv=None, api=None, download=hf_hub_download):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("repo", help="Hugging Face dataset, e.g. danjacobellis/musdb18HQ")
    p.add_argument("--out", required=True, help="folder of the audio files, e.g. data/<name>/tracks")
    p.add_argument("--where", nargs="*", default=[], metavar="COLUMN=VALUE", help="keep only these rows")
    p.add_argument("--exclude", nargs="*", default=[], metavar="DIR", help="skip the tracks already in these folders")
    p.add_argument("--name", choices=["file", "folder"], default="file",
                   help="name of a file: its own (default) or its folder's (MUSDB18: <song>/mixture.wav -> <song>.wav)")
    p.add_argument("--revision", help="branch or commit of the dataset (default: main)")
    args = p.parse_args(argv)

    where = dict(w.split("=", 1) for w in args.where)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    excluded_names = set().union(*(track_names(d) for d in args.exclude)) if args.exclude else set()
    if args.exclude:
        print(f"{len(excluded_names)} tracks of {' '.join(args.exclude)} will be skipped")
    done_log, excluded_log = out / "fetched.txt", out / "excluded.txt"
    done = set(done_log.read_text().split()) if done_log.exists() else set()
    api = api or HfApi()
    shards = sorted(f for f in api.list_repo_files(args.repo, repo_type="dataset", revision=args.revision)
                    if f.endswith(".parquet"))
    if not shards:
        raise SystemExit(f"no Parquet file in {args.repo}")
    todo = [s for s in shards if s not in done]
    print(f"{len(shards)} Parquet files in {args.repo}, {len(shards) - len(todo)} already fetched -> {out}")

    tmp = out.parent / ".hf-fetch"
    written = skipped = 0
    names = {}  # name -> path in the dataset, this run
    seen = {c: set() for c in where}  # values met, to say what to put in --where if nothing matches
    for shard in tqdm(todo, unit="file"):
        local = Path(download(args.repo, shard, repo_type="dataset", revision=args.revision, local_dir=tmp))
        pf = pq.ParquetFile(local)
        audio_col = audio_column(pf.schema_arrow)
        info_cols = [c for c in ["path", *where] if c in pf.schema_arrow.names]
        missing = set(where) - set(pf.schema_arrow.names)
        if missing:
            raise SystemExit(f"--where: no column {missing} in {shard}, columns: {pf.schema_arrow.names}")
        for g in range(pf.num_row_groups):
            info = pf.read_row_group(g, columns=info_cols).to_pylist()  # small columns first: audio only if kept
            for row in info:
                for c in where:
                    seen[c].add(str(row[c]))
            keep = [i for i, row in enumerate(info) if all(str(row[c]) == v for c, v in where.items())]
            if not keep:
                continue
            audio = pf.read_row_group(g, columns=[audio_col]).column(0).take(keep).to_pylist()
            for i, a in zip(keep, audio):
                path = out_name(info[i], a, written + skipped)
                if excluded_names and any(norm(PurePosixPath(part).stem) in excluded_names for part in path.parts):
                    skipped += 1
                    with open(excluded_log, "a") as log:
                        log.write(f"{path}\n")
                    continue
                rel = flat(path.as_posix(), args.name)
                if rel in names:
                    raise SystemExit(f"{names[rel]} and {path} would both be {rel}" +
                                     (": try --name folder" if args.name == "file" else ""))
                names[rel] = path
                target = out / rel
                if not (a or {}).get("bytes"):
                    print(f"  no audio bytes for {rel}")
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                part = target.with_name(target.name + ".part")
                part.write_bytes(a["bytes"])  # the file as stored: no decoding, nothing changed
                part.replace(target)
                written += 1
        del pf
        local.unlink()
        with open(done_log, "a") as log:
            log.write(shard + "\n")

    print(f"{written} audio files written in {out}, {skipped} skipped (already in {' '.join(args.exclude) or '-'})")
    if todo and where and not written and not skipped:
        print("Nothing matched --where. Values seen: " + "; ".join(f"{c}: {sorted(v)[:20]}" for c, v in seen.items()))
    return written, skipped


if __name__ == "__main__":
    main()
