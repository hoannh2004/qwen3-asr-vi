#!/usr/bin/env python3
"""Tải tập test của các bộ dữ liệu công khai, ghi ra JSONL cùng định dạng make_jsonl.py để evaluate_wer.py đo.

Tiếng Việt:
  vivos        AILAB-VNUHCM/vivos: 760 câu đọc, 19 người, phòng yên tĩnh
  cv           Common Voice 17.0 (bản sao fsicoli/common_voice_17_0), tiếng Việt: tình nguyện viên, micro đa dạng
  fleurs       google/fleurs vi_vn: câu đọc từ Wikipedia, có số và tên riêng
Việt chen Anh:
  viencs       TuanPhat/ViEn-CS-Speech (test): 19 bản ghi dài lấy từ web (~2.9 giờ), cắt theo mốc phụ đề thành
               đoạn 15-30 s; nhiều từ tiếng Anh, tên riêng, thuật ngữ. CC BY-NC 4.0, chỉ dùng nghiên cứu.
Tiếng Anh:
  librispeech  openslr/librispeech_asr test-clean
  fleurs_en    google/fleurs en_us

Không cần token (đều công khai, không gated). Audio đổi sang wav 16 kHz mono. LANG cho biết ngôn ngữ ép khi đo.

    python scripts/prep_public.py --sets vivos cv fleurs viencs librispeech fleurs_en --out data/public
    # -> data/public/<tên>/test.jsonl, data/public/<tên>/wav/*.wav
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import subprocess
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import soundfile as sf
from huggingface_hub import hf_hub_download

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))   # Windows: C long 32 bit
LANG = {"vivos": "Vietnamese", "cv": "Vietnamese", "fleurs": "Vietnamese", "viencs": "Vietnamese",
        "librispeech": "English", "fleurs_en": "English"}


def to_wav16k(src: Path, dst: Path) -> None:
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(src), "-ac", "1", "-ar", "16000",
                    str(dst)], check=True)


def extract(tar_path: str, dest: Path, want=lambda name: True) -> dict[str, Path]:
    """Giải nén các file audio thoả want(); trả về {tên file không đuôi: đường dẫn}."""
    dest.mkdir(parents=True, exist_ok=True)
    found = {}
    with tarfile.open(tar_path, "r|*") as tar:   # đọc tuần tự, không cần giải nén cả kho
        for m in tar:
            if not m.isfile() or not m.name.endswith((".wav", ".mp3", ".flac")) or not want(m.name):
                continue
            out = dest / Path(m.name).name
            with tar.extractfile(m) as f, out.open("wb") as g:
                g.write(f.read())
            found[out.stem] = out
    return found


def finish(name: str, items: list[tuple[str, Path, str]], out: Path, workers: int, split: str = "test",
           lang: str | None = None) -> None:
    """items: (utt_id, file audio gốc, text). Đổi sang wav 16 kHz rồi ghi <out>/<name>/<split>.jsonl."""
    wav_dir = out / name / ("wav" if split == "test" else f"wav_{split}")
    wav_dir.mkdir(parents=True, exist_ok=True)
    lang = lang or LANG[name]

    def one(it):
        uid, src, text = it
        dst = wav_dir / f"{uid}.wav"
        if not dst.exists():
            to_wav16k(src, dst)
        if src.parent != wav_dir:
            src.unlink(missing_ok=True)
        return {"audio": str(dst.resolve()), "text": f"language {lang}<asr_text>{text}",
                "duration": round(sf.info(dst).duration, 3), "utt_id": uid}

    with ThreadPoolExecutor(workers) as ex:
        rows = list(ex.map(one, items))
    path = out / name / f"{split}.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{name}/{split}: {len(rows)} câu, {sum(r['duration'] for r in rows) / 3600:.2f} giờ -> {path}")


def vivos(out: Path, workers: int) -> None:
    repo = "AILAB-VNUHCM/vivos"
    prompts = hf_hub_download(repo, "data/prompts-test.txt.gz", repo_type="dataset")
    text = {}
    for line in gzip.open(prompts, "rt", encoding="utf-8"):
        if line.strip():
            uid, t = line.strip().split(" ", 1)
            text[uid] = t
    tar = hf_hub_download(repo, "data/vivos.tar.gz", repo_type="dataset")   # 1.5 GB, chỉ lấy phần test
    audio = extract(tar, out / "vivos" / "raw", lambda n: "/test/waves/" in n)
    finish("vivos", [(u, audio[u], t) for u, t in text.items() if u in audio], out, workers)


def cv(out: Path, workers: int, split: str = "test") -> None:
    repo = "fsicoli/common_voice_17_0"
    tsv = hf_hub_download(repo, f"transcript/vi/{split}.tsv", repo_type="dataset")
    tar = hf_hub_download(repo, f"audio/vi/{split}/vi_{split}_0.tar", repo_type="dataset")
    audio = extract(tar, out / "cv" / f"raw_{split}")
    items = []
    with open(tsv, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            stem = Path(r["path"]).stem
            if stem in audio and r["sentence"].strip():
                items.append((stem, audio[stem], r["sentence"].strip()))
    finish("cv", items, out, workers, split)


def fleurs(out: Path, workers: int, lang: str = "vi_vn", name: str = "fleurs", split: str = "test") -> None:
    repo = "google/fleurs"
    tsv = hf_hub_download(repo, f"data/{lang}/{split}.tsv", repo_type="dataset")
    tar = hf_hub_download(repo, f"data/{lang}/audio/{split}.tar.gz", repo_type="dataset")
    audio = extract(tar, out / name / f"raw_{split}")
    items = []
    with open(tsv, encoding="utf-8") as f:
        for cols in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            # id, file_name, raw_transcription, transcription, phonemes, num_samples, gender
            stem = Path(cols[1]).stem
            if stem in audio and cols[2].strip():
                items.append((stem, audio[stem], cols[2].strip()))
    finish(name, items, out, workers, split, "English" if lang.startswith("en") else "Vietnamese")


def fleurs_en(out: Path, workers: int) -> None:
    fleurs(out, workers, "en_us", "fleurs_en")


def librispeech(out: Path, workers: int) -> None:
    import pyarrow.parquet as pq
    pqf = hf_hub_download("openslr/librispeech_asr", "clean/test/0000.parquet", repo_type="dataset")
    raw = out / "librispeech" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    items = []
    for r in pq.read_table(pqf, columns=["id", "audio", "text"]).to_pylist():
        src = raw / f"{r['id']}.flac"
        src.write_bytes(r["audio"]["bytes"])
        items.append((r["id"], src, r["text"]))
    finish("librispeech", items, out, workers)


def viencs(out: Path, workers: int, min_s: float = 15, max_s: float = 30) -> None:
    """Bản ghi dài -> đoạn 15-30 s ghép từ các câu phụ đề liền nhau (mốc thời gian làm tròn tới giây)."""
    import re
    from huggingface_hub import snapshot_download
    root = Path(snapshot_download("TuanPhat/ViEn-CS-Speech", repo_type="dataset",
                                  allow_patterns=["data/test/*", "labels/test.jsonl"]))
    meta = {json.loads(line)["id"]: json.loads(line)["file_name"]
            for line in (root / "data/test/metadata.jsonl").open(encoding="utf-8")}
    raw, wav_dir = out / "viencs" / "raw", out / "viencs" / "wav"
    raw.mkdir(parents=True, exist_ok=True)
    wav_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for line in (root / "labels/test.jsonl").open(encoding="utf-8"):
        lab = json.loads(line)
        full = raw / f"{lab['id']}.wav"
        if not full.exists():
            to_wav16k(root / "data/test" / meta[lab["id"]], full)   # stereo 48 kHz -> mono 16 kHz
        audio, sr = sf.read(full, dtype="float32")
        chunks, cur = [], []
        for seg in lab["segments"]:
            text = re.sub(r"\[[^\]]*\]", " ", seg.get("script") or seg.get("caption") or "")
            if seg["end_seconds"] <= seg["start_seconds"]:
                continue
            if cur and seg["end_seconds"] - cur[0]["start_seconds"] > max_s:
                chunks.append(cur); cur = []
            cur.append({**seg, "text": " ".join(text.split())})
            if cur[-1]["end_seconds"] - cur[0]["start_seconds"] >= min_s:
                chunks.append(cur); cur = []
        if cur:
            chunks.append(cur)
        for i, ch in enumerate(chunks):
            text = " ".join(c["text"] for c in ch if c["text"]).strip()
            a, b = ch[0]["start_seconds"], ch[-1]["end_seconds"]
            if not text or b - a > 40:
                continue
            uid = f"{lab['id']}_{i:04d}"
            dst = wav_dir / f"{uid}.wav"
            sf.write(dst, audio[int(a * sr):int(b * sr)], sr)
            rows.append({"audio": str(dst.resolve()), "text": f"language Vietnamese<asr_text>{text}",
                         "duration": round(b - a, 3), "utt_id": uid})
        full.unlink()
    with (out / "viencs" / "test.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"viencs: {len(rows)} đoạn, {sum(r['duration'] for r in rows) / 3600:.2f} giờ -> {out / 'viencs/test.jsonl'}")


SETS = {"vivos": vivos, "cv": cv, "fleurs": fleurs, "viencs": viencs, "librispeech": librispeech,
        "fleurs_en": fleurs_en}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", choices=list(SETS), default=list(SETS))
    ap.add_argument("--out", type=Path, default=Path("data/public"))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    failed = []
    for s in args.sets:
        if (args.out / s / "test.jsonl").exists():
            print(f"{s}: đã có {args.out / s / 'test.jsonl'}")
            continue
        try:   # một tập lỗi (tải hỏng, thiếu file) thì vẫn chuẩn bị các tập còn lại
            SETS[s](args.out, args.workers)
        except Exception as e:
            print(f"{s}: LỖI {type(e).__name__}: {e}", file=sys.stderr)
            failed.append(s)
    if failed:
        sys.exit(f"không chuẩn bị được: {' '.join(failed)}")


if __name__ == "__main__":
    main()
