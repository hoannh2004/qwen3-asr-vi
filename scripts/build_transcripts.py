#!/usr/bin/env python3
"""Ghép transcript cho từng câu của dữ liệu CAM++ (data/{train,val,test}/wav.scp) để fine-tune ASR.

Chạy ở máy local (nơi có dữ liệu gốc). data/raw/<spk>/*.wav là hardlink tới data_mock/<họp>/segments/*.wav,
nên câu được khớp với dòng labels.jsonl theo inode (chính xác kể cả khi cùng cuộc họp có ở nhiều version);
không khớp được inode thì khớp theo tên file <meeting_id>_<turn_id>, lấy version đầu tiên như import_segments.py.

Kết quả: một file TSV (utt_id, split, speaker, path, duration, text), path là đường dẫn tương đối trong raw/ không
kèm đuôi, để trên Colab dùng được cả .wav lẫn .flac của vi_spk_data_flac.tar. Split giữ nguyên như khi train CAM++
(theo speaker, seed 1234): speaker của val/test không có trong train.

    python scripts/build_transcripts.py ../omnivoice_tts_vi_kaggle/v6_374759308 \\
        ../omnivoice_tts_vi_kaggle/v7_375991050 ../omnivoice_tts_vi_kaggle/v10_377873796 \\
        --data-dir ../campplus-vi-spk/data --out data/transcripts.tsv
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from pathlib import Path

SPLITS = ("train", "val", "test")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", nargs="+", type=Path, help="thư mục nguồn chứa data_mock/ (cùng thứ tự với import_segments.py)")
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("data/transcripts.tsv"))
    args = ap.parse_args()

    by_inode, by_key = {}, {}
    for src in args.src:
        for lab in sorted(src.glob("data_mock/*/labels.jsonl")):
            for line in lab.open(encoding="utf-8"):
                if not line.strip():
                    continue
                r = json.loads(line)
                wav = lab.parent / r["audio"]
                try:
                    st = wav.stat()
                    by_inode.setdefault((st.st_dev, st.st_ino), r)
                except OSError:
                    pass
                by_key.setdefault(f"{r['meeting_id']}_{r['turn_id']}", r)

    raw = (args.data_dir / "raw").resolve()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    how = collections.Counter()
    stats = collections.defaultdict(lambda: [0, 0.0, 0])
    with args.out.open("w", encoding="utf-8") as f:
        f.write("utt_id\tsplit\tspeaker\tpath\tduration\ttext\n")
        for split in SPLITS:
            for line in (args.data_dir / split / "wav.scp").read_text().splitlines():
                utt, wav = line.split(maxsplit=1)
                p = Path(wav)
                st = p.stat()
                r = by_inode.get((st.st_dev, st.st_ino))
                if r is not None:
                    how["inode"] += 1
                else:
                    r = by_key.get(p.stem)
                    how["tên file" if r is not None else "không thấy"] += 1
                if r is None:
                    print(f"không thấy transcript: {utt}", file=sys.stderr)
                    continue
                text = " ".join(str(r.get("text", "")).split())
                if not text:
                    how["text rỗng"] += 1
                    continue
                rel = p.resolve().relative_to(raw).with_suffix("")
                f.write(f"{utt}\t{split}\t{rel.parts[0]}\t{rel.as_posix()}\t{r['duration_s']:.2f}\t{text}\n")
                s = stats[split]
                s[0] += 1
                s[1] += r["duration_s"]
                s[2] += len(text.split())

    for split in SPLITS:
        n, d, w = stats[split]
        print(f"{split:5s}: {n:6d} câu, {d / 3600:5.2f} giờ, {w:7d} từ")
    print("khớp:", dict(how))
    print(f"-> {args.out}")
    if how["không thấy"]:
        sys.exit(1)


if __name__ == "__main__":
    os.umask(0o022)
    main()
