#!/usr/bin/env python3
"""Sinh train/val/test.jsonl cho Qwen3-ASR từ transcripts.tsv (build_transcripts.py) và thư mục audio raw/.

Mỗi dòng: {"audio": <đường dẫn tuyệt đối>, "text": "language Vietnamese<asr_text><transcript>", "duration": giây}.
Audio tìm theo cột path, thử lần lượt .flac rồi .wav (tar trên HF là FLAC, máy local là WAV).

Split giữ như CAM++ (theo speaker). Speaker val/test không có trong train nhưng các cuộc họp thì dùng chung, nên
một số câu giống hệt nhau xuất hiện ở cả train và test. Mặc định bỏ khỏi train các câu có text (đã chuẩn hoá) trùng
với val/test, để WER trên test không bị đẹp nhờ học thuộc câu. Thêm cờ --keep-overlap để giữ lại.

    python scripts/make_jsonl.py --transcripts data/transcripts.tsv --raw-dir data/raw --out-dir data/asr
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import re
import sys
import unicodedata
from pathlib import Path

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))   # Windows: C long 32 bit


def norm_text(s: str) -> str:
    """Chuẩn hoá để so khớp/tính WER: NFC, chữ thường, bỏ dấu câu, gộp khoảng trắng."""
    s = unicodedata.normalize("NFC", s).lower()
    s = re.sub(r"[^\w\s%]", " ", s)
    return " ".join(s.split())


def norm_wer(s: str, language: str = "Vietnamese") -> str:
    """Chuẩn hoá để tính WER: như norm_text, thêm đổi số viết bằng chữ số sang chữ (num2words), để "98" và
    "chín mươi tám" khớp nhau (tiếng Anh: năm 1100-2099 đọc kiểu "nineteen ninety"). Không có num2words thì giữ số."""
    s = unicodedata.normalize("NFC", s)
    en = language == "English"
    try:
        from num2words import num2words
    except ImportError:
        return norm_text(s)
    lang = "en" if en else "vi"
    if en:   # năm đứng riêng (không thuộc 1,250 hay 3.1415)
        s = re.sub(r"(?<![\d,.])(1[1-9]\d\d|20\d\d)(?![\d]|[,.]\d)",
                   lambda m: " " + num2words(int(m.group()), lang=lang, to="year") + " ", s)
    s = re.sub(r"(?<=\d),(?=\d{3}\b)" if en else r"(?<=\d)\.(?=\d{3}\b)", "", s)   # dấu phân cách nghìn
    s = s.replace("%", " percent " if en else " phần trăm ")
    s = re.sub(r"\d{1,15}", lambda m: " " + num2words(int(m.group()), lang=lang) + " ", s)
    return norm_text(s)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--transcripts", type=Path, required=True)
    ap.add_argument("--raw-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--language", default="Vietnamese", help='tiền tố ngôn ngữ; "None" nếu không muốn dạy nhận dạng ngôn ngữ')
    ap.add_argument("--min-dur", type=float, default=0.5)
    ap.add_argument("--max-dur", type=float, default=30.0)
    ap.add_argument("--keep-overlap", action="store_true", help="giữ câu train trùng text với val/test")
    ap.add_argument("--limit", type=int, default=0, help="thử nhanh: chỉ lấy N câu mỗi split")
    args = ap.parse_args()

    rows = list(csv.DictReader(args.transcripts.open(encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE))
    eval_texts = {norm_text(r["text"]) for r in rows if r["split"] != "train"}
    raw = args.raw_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    drop = collections.Counter()
    files = {s: (args.out_dir / f"{s}.jsonl").open("w", encoding="utf-8") for s in ("train", "val", "test")}
    n = collections.Counter()
    hours = collections.Counter()
    for r in rows:
        split, text, dur = r["split"], r["text"].strip(), float(r["duration"])
        if args.limit and n[split] >= args.limit:
            continue
        if "�" in text or not norm_text(text):
            drop["text hỏng/rỗng"] += 1
            continue
        if not args.min_dur <= dur <= args.max_dur:
            drop[f"ngoài [{args.min_dur}, {args.max_dur}] s"] += 1
            continue
        if split == "train" and not args.keep_overlap and norm_text(text) in eval_texts:
            drop["train trùng text val/test"] += 1
            continue
        audio = next((p for ext in (".flac", ".wav") if (p := raw / (r["path"] + ext)).exists()), None)
        if audio is None:
            drop["thiếu file audio"] += 1
            continue
        files[split].write(json.dumps({"audio": str(audio), "text": f"language {args.language}<asr_text>{text}",
                                       "duration": dur, "utt_id": r["utt_id"]}, ensure_ascii=False) + "\n")
        n[split] += 1
        hours[split] += dur / 3600
    for f in files.values():
        f.close()

    for s in ("train", "val", "test"):
        print(f"{s:5s}: {n[s]:6d} câu, {hours[s]:5.2f} giờ -> {args.out_dir / (s + '.jsonl')}")
    for why, k in drop.most_common():
        print(f"  bỏ {k:5d}: {why}")
    if drop["thiếu file audio"]:
        sys.exit("thiếu audio: kiểm tra --raw-dir")


if __name__ == "__main__":
    main()
