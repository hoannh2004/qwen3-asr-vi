#!/usr/bin/env python3
"""Đẩy model đã fine-tune (thư mục final/ hoặc checkpoint-N/) lên Hugging Face kèm model card.

Chỉ đưa các file cần để suy luận (safetensors, config, tokenizer/processor), không đưa optimizer/scheduler.
Trọng số fp32 (train trên T4) được đổi sang bf16 như model gốc cho nhẹ (--dtype keep để giữ nguyên).

    python scripts/push_to_hub.py exp/qwen3_asr_vi/final hoannh2004/Qwen3-ASR-0.6B-vi-en-cs-v1 \\
        --summary exp/qwen3_asr_vi/eval/summary.json \\
        --public vivos=exp/qwen3_asr_vi/eval_public/vivos/summary.json cv=... fleurs=...
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from huggingface_hub import HfApi
from safetensors.torch import load_file, save_file

KEEP = ["*.safetensors", "*.safetensors.index.json", "config.json", "generation_config.json",
        "preprocessor_config.json", "processor_config.json", "tokenizer_config.json", "tokenizer.json",
        "special_tokens_map.json", "chat_template.json", "merges.txt", "vocab.json"]

CARD = """---
license: apache-2.0
base_model: {base}
language:
- vi
- en
pipeline_tag: automatic-speech-recognition
tags:
- qwen3-asr
- vietnamese
- code-switching
---

# {repo}

[{base}](https://huggingface.co/{base}) fine-tuned for Vietnamese speech with English code-switching
(technical terms such as *GPU*, *deadline*, *fine-tuning* inside Vietnamese sentences).

## Training data

{train_desc}

## Results

WER/CER (%) after lower-casing, removing punctuation and spelling out numbers written as digits; language forced to
Vietnamese unless noted. For Vietnamese test sets, **VI-WER** counts errors on Vietnamese words only and **CS-WER** on
the English words mixed into Vietnamese speech (a word is Vietnamese if it is a valid Vietnamese syllable; substitutions
and deletions count for the reference word's language, insertions for the inserted word's language).

{public}**In-domain meeting speech**: {test_desc}.

{table}

## Usage

```python
import torch
from qwen_asr import Qwen3ASRModel  # pip install -U qwen-asr

asr = Qwen3ASRModel.from_pretrained("{repo}", dtype=torch.bfloat16, device_map="cuda:0")
print(asr.transcribe(audio="audio.wav", language="Vietnamese")[0].text)
```

Audio: 16 kHz mono (other rates are resampled by `qwen_asr`).
"""

PUBLIC = {"vivos": "VIVOS", "cv": "CV17 vi", "fleurs": "FLEURS vi", "viencs": "ViEn-CS",
          "librispeech": "LibriSpeech clean", "fleurs_en": "FLEURS en"}
PUBLIC_DESC = {
    "vivos": "**VIVOS** (vi): [AILAB-VNUHCM/vivos](https://huggingface.co/datasets/AILAB-VNUHCM/vivos) test, "
             "read speech in a quiet room.",
    "cv": "**CV17 vi**: [Common Voice 17.0](https://commonvoice.mozilla.org) Vietnamese test, crowd-sourced read "
          "speech, varied microphones.",
    "fleurs": "**FLEURS vi**: [google/fleurs](https://huggingface.co/datasets/google/fleurs) vi_vn test, read "
              "Wikipedia sentences (numbers are digits in the reference).",
    "viencs": "**ViEn-CS** (vi-en code-switching): [TuanPhat/ViEn-CS-Speech](https://huggingface.co/datasets/"
              "TuanPhat/ViEn-CS-Speech) test, 19 long web recordings (~2.9 h) with English words, product names "
              "and technical terms, cut into 15-30 s chunks at subtitle boundaries (rounded to the second).",
    "librispeech": "**LibriSpeech clean** (en): [openslr/librispeech_asr](https://huggingface.co/datasets/openslr/"
                   "librispeech_asr) test-clean, language forced to English.",
    "fleurs_en": "**FLEURS en**: google/fleurs en_us test, language forced to English.",
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("repo")
    ap.add_argument("--base", default="Qwen/Qwen3-ASR-0.6B")
    ap.add_argument("--summary", type=Path, help="summary.json của evaluate_wer.py")
    ap.add_argument("--dtype", choices=["bf16", "keep"], default="bf16")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--train-desc", default=(
        "Version 3. 3 epochs at lr 1e-5, each sampling ~45 h (hours per source in brackets) from:\n\n"
        "- Synthetic Vietnamese multi-party meeting speech with English technical terms (TTS voice cloning, "
        "private, 42 h pool, 450 speakers): single turns [14 h] and 12-28 s multi-turn segments [3 h]\n"
        "- Public Vietnamese speech: VIVOS train [7 h], Common Voice 17 vi train [2 h], FLEURS vi_vn train [7 h]\n"
        "- Vietnamese-English code-switching: ViEn-CS-Speech train, recorded part only [6.5 h] (its test recordings "
        "are separate)\n"
        "- English: FLEURS en_us train [5 h]\n"
        "- Non-speech clips (noise / silence) labelled as empty [0.6 h]\n\n"
        "VLSP 2020 is no longer used (v2 did): its transcripts spell English words phonetically in Vietnamese, which "
        "taught the model to write *google* as *gô*.\n\n"
        "Augmentation: leading/trailing silence, colored noise and babble (5-30 dB SNR), synthetic reverb, speed "
        "0.9/1.1, telephone band, gain. The audio encoder is kept frozen; only the language model is trained. "
        "Checkpoint chosen by mean WER on dev sets (meeting, CV dev, FLEURS vi/en dev).\n\n"
        "Version 1 (meeting speech only) is in the repository history: better on meetings, much worse on general "
        "Vietnamese speech."))
    ap.add_argument("--test-desc", default="{n} utterances sampled from a held-out set of 100 speakers not seen in "
                    "training; no test sentence appears in the training text")
    ap.add_argument("--public", nargs="*", default=[], metavar="TÊN=summary.json",
                    help="kết quả evaluate_wer.py trên tập công khai (vivos, cv, fleurs)")
    args = ap.parse_args()

    stage = args.model_dir.parent / f"{args.model_dir.name}_upload"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    for pat in KEEP:
        for f in args.model_dir.glob(pat):
            shutil.copy2(f, stage / f.name)
    if not list(stage.glob("*.safetensors")):
        raise SystemExit(f"không thấy *.safetensors trong {args.model_dir}")
    if args.dtype == "bf16":
        for f in stage.glob("*.safetensors"):
            sd = load_file(f)
            if any(v.dtype == torch.float32 for v in sd.values()):
                save_file({k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in sd.items()}, f,
                          metadata={"format": "pt"})
                cfg = stage / "config.json"
                c = json.loads(cfg.read_text())
                c["torch_dtype"] = c["dtype"] = "bfloat16"
                cfg.write_text(json.dumps(c, indent=2, ensure_ascii=False))
                print(f"{f.name}: fp32 -> bf16")

    def name_of(m: str) -> str:
        if not Path(m).exists():
            return m
        return args.repo if Path(m).resolve() == args.model_dir.resolve() else "previous fine-tune (v1)"

    table, n_test = "_(not evaluated)_", "?"
    if args.summary and args.summary.exists():
        rows = json.loads(args.summary.read_text())
        n_test = f"{rows[0]['n']:,}"
        if any(r.get("cs_wer") is not None for r in rows):
            table = (f"| Model | WER | VI-WER | CS-WER ({rows[0]['n_en_words']:,} English words) | CER |\n"
                     "|---|---:|---:|---:|---:|\n" + "".join(
                         f"| {name_of(r['model'])} | {r['wer']:.2f} | {r['vi_wer']:.2f} | {r['cs_wer']:.2f} | "
                         f"{r['cer']:.2f} |\n" for r in rows))
        else:
            table = "| Model | WER | CER |\n|---|---:|---:|\n" + "".join(
                f"| {name_of(r['model'])} | {r['wer']:.2f} | {r['cer']:.2f} |\n" for r in rows)

    public = ""
    if args.public:
        res = {k: json.loads(Path(v).read_text()) for k, v in (x.split("=", 1) for x in args.public)}
        res = dict(sorted(res.items(), key=lambda kv: list(PUBLIC).index(kv[0]) if kv[0] in PUBLIC else 99))
        models = list(dict.fromkeys(r["model"] for rows in res.values() for r in rows))
        public = ("**Public test sets** (not used in training; WER, lower is better):\n\n"
                  "| Model | " + " | ".join(f"{PUBLIC.get(k, k)} ({res[k][0]['n']:,})" for k in res) + " |\n"
                  "|---|" + "---:|" * len(res) + "\n")
        for m in models:
            cells = [next((f"{r['wer']:.2f}" for r in res[k] if r["model"] == m), "-") for k in res]
            public += f"| {name_of(m)} | " + " | ".join(cells) + " |\n"
        for k in ("viencs",):   # tách lỗi theo ngôn ngữ cho tập Việt chen Anh
            if k in res and any(r.get("cs_wer") is not None for r in res[k]):
                public += (f"\n{PUBLIC.get(k, k)}: WER / VI-WER / CS-WER ({res[k][0]['n_en_words']:,} English words)\n\n"
                           "| Model | WER | VI-WER | CS-WER |\n|---|---:|---:|---:|\n" + "".join(
                               f"| {name_of(r['model'])} | {r['wer']:.2f} | {r['vi_wer']:.2f} | {r['cs_wer']:.2f} |\n"
                               for r in res[k]))
        public += "\n" + "\n".join(f"- {PUBLIC_DESC[k]}" for k in res if k in PUBLIC_DESC) + "\n\n"
    (stage / "README.md").write_text(CARD.format(repo=args.repo, base=args.base, table=table, public=public,
                                                 train_desc=args.train_desc,
                                                 test_desc=args.test_desc.format(n=n_test)),
                                     encoding="utf-8")

    api = HfApi()
    api.create_repo(args.repo, private=args.private, exist_ok=True)
    api.upload_folder(repo_id=args.repo, folder_path=str(stage), commit_message=f"Fine-tuned from {args.base}")
    print(f"PUSH_DONE https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    main()
