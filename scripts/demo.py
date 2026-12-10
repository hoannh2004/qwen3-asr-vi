#!/usr/bin/env python3
"""Nhận dạng giọng nói bằng model đã fine-tune: dòng lệnh hoặc giao diện web (Gradio).

    pip install -U qwen-asr "huggingface_hub<1"   # kéo theo gradio; đừng cài gradio mới nhất (cần huggingface_hub>=1)
    python scripts/demo.py audio1.wav audio2.mp3            # in transcript từng file
    python scripts/demo.py audio.wav --language auto        # để model tự nhận ngôn ngữ
    python scripts/demo.py --gradio --share                 # giao diện web: tải file lên hoặc ghi âm từ micro
    python scripts/demo.py --gradio --compare               # thêm cột kết quả của model gốc để so sánh

Audio bất kỳ định dạng/tần số lấy mẫu mà ffmpeg/soundfile đọc được; model train trên câu dài 0.5-30 s.
Chạy trên GPU nếu có (bf16/fp16), không thì CPU (fp32, chậm hơn nhiều).
"""
from __future__ import annotations

import argparse
import time

MODEL = "hoannh2004/Qwen3-ASR-0.6B-vi-en-cs-hn04"
BASE_MODEL = "Qwen/Qwen3-ASR-0.6B"
LANGUAGES = ["Vietnamese", "English", "auto"]
TOK_PER_SEC = 10   # giới hạn token sinh theo độ dài audio (chặn vòng lặp), như evaluate_wer.py


def load(model: str = MODEL, device: str | None = None):
    import torch
    from qwen_asr import Qwen3ASRModel

    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.startswith("cuda"):
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32
    return Qwen3ASRModel.from_pretrained(model, dtype=dtype, device_map=device, max_inference_batch_size=8,
                                         max_new_tokens=256)


def read_audio(path: str):
    """-> (mảng float32 mono, tần số lấy mẫu). Định dạng soundfile không đọc được thì đổi qua ffmpeg."""
    import subprocess

    import numpy as np
    import soundfile as sf

    try:
        audio, sr = sf.read(path, dtype="float32", always_2d=True)
        return audio.mean(axis=1), sr
    except sf.LibsndfileError:
        pcm = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", path, "-f", "f32le", "-ac", "1",
                              "-ar", "16000", "-"], check=True, capture_output=True).stdout
        return np.frombuffer(pcm, dtype=np.float32), 16000


def transcribe(asr, path: str, language: str = "Vietnamese") -> tuple[str, str]:
    """-> (ngôn ngữ model nhận ra, transcript)."""
    audio, sr = read_audio(path)
    asr.max_new_tokens = max(32, min(1024, int(TOK_PER_SEC * len(audio) / sr + 16)))
    out = asr.transcribe(audio=[(audio, sr)], language=None if language == "auto" else language)[0]
    return getattr(out, "language", None) or language, " ".join(out.text.split())


def gradio_app(models: dict, share: bool) -> None:
    import gradio as gr

    def run(path, language):
        if not path:
            return [""] * len(models)
        texts = []
        for asr in models.values():
            t0 = time.time()
            lang, text = transcribe(asr, path, language)
            texts.append(f"{text}\n\n[{lang}, {time.time() - t0:.1f} s]")
        return texts

    with gr.Blocks(title="Qwen3-ASR tiếng Việt chen tiếng Anh") as demo:
        gr.Markdown(f"## Qwen3-ASR-0.6B: tiếng Việt chen tiếng Anh\nModel: [`{MODEL}`](https://huggingface.co/{MODEL})."
                    " Tải file lên hoặc ghi âm (nên dưới 30 giây).")
        with gr.Row():
            audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Audio")
            language = gr.Dropdown(LANGUAGES, value="Vietnamese", label="Ngôn ngữ (auto: model tự nhận)")
        button = gr.Button("Nhận dạng", variant="primary")
        outputs = [gr.Textbox(label=name, lines=4) for name in models]
        button.click(run, [audio, language], outputs)
    demo.launch(share=share)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", nargs="*", help="file audio cần nhận dạng")
    ap.add_argument("--model", default=MODEL, help="repo HF hoặc thư mục checkpoint")
    ap.add_argument("--language", choices=LANGUAGES, default="Vietnamese")
    ap.add_argument("--device", help="mặc định cuda:0 nếu có GPU, không thì cpu")
    ap.add_argument("--gradio", action="store_true", help="mở giao diện web")
    ap.add_argument("--share", action="store_true", help="Gradio: tạo link công khai tạm thời (cần trên Colab)")
    ap.add_argument("--compare", action="store_true", help=f"chạy thêm model gốc {BASE_MODEL} để so sánh")
    args = ap.parse_args()
    if not args.audio and not args.gradio:
        ap.error("cần file audio hoặc --gradio")

    names = [args.model] + ([BASE_MODEL] if args.compare else [])
    models = {name: load(name, args.device) for name in names}
    for path in args.audio:
        for name, asr in models.items():
            t0 = time.time()
            lang, text = transcribe(asr, path, args.language)
            tag = f" [{name}]" if len(models) > 1 else ""
            print(f"{path}{tag} ({lang}, {time.time() - t0:.1f} s): {text}")
    if args.gradio:
        gradio_app(models, args.share)


if __name__ == "__main__":
    main()
