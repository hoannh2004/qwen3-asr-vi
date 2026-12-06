#!/usr/bin/env python3
"""Chuẩn bị dữ liệu train v2: dữ liệu họp + dữ liệu công khai (tránh quên tiếng Việt chung / tiếng Anh) + tập dev.

Mỗi nguồn ghi ra <out>/<tên>/train.jsonl (và dev.jsonl nếu có), cùng định dạng make_jsonl.py. train_sft.py nhận
danh sách "đường_dẫn:giờ" (--train_mix) và mỗi epoch lấy mẫu từng nguồn theo số giờ đó.

  meeting_concat  2-5 lượt nói liền nhau trong cùng cuộc họp (data/asr/train.jsonl) ghép thành đoạn 12-28 s
  vivos           VIVOS train (~15 giờ), text viết thường
  cv              Common Voice 17 vi train (+ dev để chọn checkpoint)
  fleurs          FLEURS vi_vn train (+ dev)
  vlsp            VLSP 2020 VinAI 100h (CC BY 4.0), lấy --vlsp-shards phần (~2.9 giờ mỗi phần), text viết thường
  viencs          ViEn-CS-Speech train, chỉ phần ghi âm thật (third_party_challenge, ~6.8 giờ), CC BY-NC 4.0
  fleurs_en       FLEURS en_us train (+ dev), tiếng Anh có chữ hoa, dấu câu
  noise           câu chỉ có tạp âm / khoảng lặng, nhãn "language None<asr_text>" (sinh lúc train, không cần file)

Không lấy tập test nào trong prep_public.py. Không cần token.

    python scripts/prep_train_mix.py --meeting data/asr/train.jsonl --out data/mix
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prep_public import cv, extract, finish, fleurs  # noqa: E402


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{path}: {len(rows)} câu, {sum(r['duration'] for r in rows) / 3600:.2f} giờ")


def meeting_concat(meeting: Path, out: Path, min_s: float = 12, max_s: float = 28, seed: int = 0) -> None:
    """utt_id dạng <speaker>-<cuộc họp>_r<lượt>: ghép các lượt liền nhau (khác speaker, như audio họp thật)."""
    rng = random.Random(seed)
    groups = collections.defaultdict(list)
    for line in meeting.open(encoding="utf-8"):
        r = json.loads(line)
        m = re.match(r"^[^-]+-(.+)_r(\d+)$", r["utt_id"])
        if m:
            groups[m.group(1)].append((int(m.group(2)), r))
    rows = []
    for mid, turns in groups.items():
        turns.sort(key=lambda t: t[0])
        i = 0
        while i < len(turns):
            target = rng.uniform(min_s, max_s)
            cur = [turns[i]]
            i += 1
            while i < len(turns) and len(cur) < 5 and turns[i][0] - cur[-1][0] <= 3 and \
                    sum(t[1]["duration"] for t in cur) + turns[i][1]["duration"] <= max_s and \
                    sum(t[1]["duration"] for t in cur) < target:
                cur.append(turns[i])
                i += 1
            if len(cur) < 2:
                continue
            rs = [t[1] for t in cur]
            rows.append({"audio": [r["audio"] for r in rs],
                         "text": "language Vietnamese<asr_text>" + " ".join(r["text"].split("<asr_text>", 1)[1]
                                                                          for r in rs),
                         "duration": round(sum(r["duration"] for r in rs) + 0.3 * (len(rs) - 1), 3),
                         "utt_id": f"{mid}_cat{cur[0][0]}"})
    write(out / "meeting_concat" / "train.jsonl", rows)


def vivos_train(out: Path, workers: int) -> None:
    repo = "AILAB-VNUHCM/vivos"
    text = {}
    for line in gzip.open(hf_hub_download(repo, "data/prompts-train.txt.gz", repo_type="dataset"), "rt",
                          encoding="utf-8"):
        if line.strip():
            uid, t = line.strip().split(" ", 1)
            text[uid] = t.lower()
    tar = hf_hub_download(repo, "data/vivos.tar.gz", repo_type="dataset")
    audio = extract(tar, out / "vivos" / "raw_train", lambda n: "/train/waves/" in n)
    finish("vivos", [(u, audio[u], t) for u, t in text.items() if u in audio], out, workers, "train", "Vietnamese")


def vlsp(out: Path, workers: int, shards: int) -> None:
    import pyarrow.parquet as pq
    raw = out / "vlsp" / "raw_train"
    raw.mkdir(parents=True, exist_ok=True)
    items = []
    for k in range(shards):
        pqf = hf_hub_download("doof-ferb/vlsp2020_vinai_100h", f"data/train-{k:05d}-of-00035.parquet",
                              repo_type="dataset")
        for j, r in enumerate(pq.read_table(pqf, columns=["audio", "transcription"]).to_pylist()):
            t = " ".join(re.sub(r"<[^>]*>", " ", r["transcription"] or "").lower().split())
            if not t:
                continue
            ext = Path(r["audio"].get("path") or "x.wav").suffix or ".wav"
            src = raw / f"vlsp{k:02d}_{j:05d}{ext}"
            src.write_bytes(r["audio"]["bytes"])
            items.append((src.stem, src, t))
    finish("vlsp", items, out, workers, "train", "Vietnamese")


def viencs_train(out: Path, workers: int) -> None:
    repo = "TuanPhat/ViEn-CS-Speech"
    meta = [json.loads(line) for line in
            open(hf_hub_download(repo, "data/train/metadata.jsonl", repo_type="dataset"), encoding="utf-8")]
    meta = [m for m in meta if m["source_type"] == "third_party_challenge"]   # bỏ phần TTS / clone giọng
    labels = {json.loads(line)["id"]: json.loads(line)["text"] for line in
              open(hf_hub_download(repo, "labels/train.jsonl", repo_type="dataset"), encoding="utf-8")}

    def get(m):
        fn = f"data/train/{m['file_name']}"
        try:   # file đã tải: không gọi API (HF giới hạn 1000 yêu cầu / 5 phút)
            return m["id"], Path(hf_hub_download(repo, fn, repo_type="dataset", local_files_only=True))
        except Exception:
            pass
        for k in range(30):
            try:
                return m["id"], Path(hf_hub_download(repo, fn, repo_type="dataset"))
            except Exception as e:
                if "429" not in str(e) or k == 29:
                    raise
                time.sleep(30 + random.uniform(0, 30))

    with ThreadPoolExecutor(8) as ex:
        paths = dict(ex.map(get, meta))
    items = []
    for m in meta:
        t = " ".join(re.sub(r"\[[^\]]*\]", " ", labels.get(m["id"], m["text"])).split())
        if t:
            items.append((m["id"], paths[m["id"]], t))
    # file gốc nằm trong cache HF: finish() chỉ xoá file nằm ngoài thư mục wav, nên chép trước khi đổi định dạng
    raw = out / "viencs" / "raw_train"
    raw.mkdir(parents=True, exist_ok=True)
    local = []
    for uid, src, t in items:
        dst = raw / f"{uid}.wav"
        if not dst.exists():
            dst.symlink_to(src.resolve())
        local.append((uid, dst, t))
    finish("viencs", local, out, workers, "train", "Vietnamese")


def noise(out: Path, hours: float = 1.0, seed: int = 0) -> None:
    rng = random.Random(seed)
    rows, tot, i = [], 0.0, 0
    while tot < hours * 3600:
        d = round(rng.uniform(1, 10), 2)
        rows.append({"audio": "__noise__", "text": "language None<asr_text>", "duration": d, "utt_id": f"noise{i}"})
        tot += d
        i += 1
    write(out / "noise" / "train.jsonl", rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meeting", type=Path, default=Path("data/asr/train.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("data/mix"))
    ap.add_argument("--sets", nargs="+", default=["meeting_concat", "vivos", "cv", "fleurs", "vlsp", "viencs",
                                                  "fleurs_en", "noise"])
    ap.add_argument("--vlsp-shards", type=int, default=4)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    jobs = {
        "meeting_concat": [("train", lambda: meeting_concat(a.meeting, a.out))],
        "vivos": [("train", lambda: vivos_train(a.out, a.workers))],
        "cv": [("train", lambda: cv(a.out, a.workers, "train")), ("dev", lambda: cv(a.out, a.workers, "dev"))],
        "fleurs": [("train", lambda: fleurs(a.out, a.workers, "vi_vn", "fleurs", "train")),
                   ("dev", lambda: fleurs(a.out, a.workers, "vi_vn", "fleurs", "dev"))],
        "vlsp": [("train", lambda: vlsp(a.out, a.workers, a.vlsp_shards))],
        "viencs": [("train", lambda: viencs_train(a.out, a.workers))],
        "fleurs_en": [("train", lambda: fleurs(a.out, a.workers, "en_us", "fleurs_en", "train")),
                      ("dev", lambda: fleurs(a.out, a.workers, "en_us", "fleurs_en", "dev"))],
        "noise": [("train", lambda: noise(a.out))],
    }
    for s in a.sets:
        for split, fn in jobs[s]:
            if (a.out / s / f"{split}.jsonl").exists():
                print(f"{s}/{split}: đã có")
                continue
            fn()


if __name__ == "__main__":
    main()
