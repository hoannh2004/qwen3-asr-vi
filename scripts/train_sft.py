#!/usr/bin/env python3
# Dựa trên finetuning/qwen3_asr_sft.py của QwenLM/Qwen3-ASR (Apache-2.0, Copyright 2026 The Alibaba Qwen team).
"""Fine-tune Qwen3-ASR (SFT) trên JSONL {"audio", "text", "duration"} từ make_jsonl.py.

Khác bản gốc:
- Chọn dtype theo GPU: bf16 (L4/A100) train thẳng bf16 như bản gốc; T4 không có bf16 nên giữ trọng số fp32 và
  dùng fp16 autocast (bản gốc nạp fp16 + bật fp16 thì GradScaler báo lỗi "unscale FP16 gradients").
- --max_hours dừng êm và lưu checkpoint trước khi phiên Colab hết giờ; lần chạy sau tiếp tục từ checkpoint mới nhất
  trong output_dir (để output_dir trên Drive). Chạy được nhiều GPU bằng torchrun.
- Gradient checkpointing, gom batch theo độ dài (group_by_length) để bớt padding, tuỳ chọn đóng băng audio encoder.
- Đánh giá eval_loss trên val, giữ checkpoint tốt nhất, cuối cùng lưu model dùng được ngay vào <output_dir>/final.
- Đọc audio bằng soundfile (dữ liệu đã là 16 kHz mono), chỉ resample khi khác tần số.
- Sửa che nhãn khi processor đệm bên trái, và loss không bị nhân gradient_accumulation_steps (xem Collator, Trainer).

Từ v2 (chống quên / bịa chữ trên audio thật):
- --train_mix "file.jsonl:giờ" ...: trộn nhiều nguồn, mỗi epoch lấy mẫu mỗi nguồn theo số giờ (MixSampler), gom batch
  theo độ dài. Dòng có "audio" là danh sách thì ghép các file (cách nhau 0.1-0.5 s); "__noise__" là câu không tiếng nói.
- --augment: khoảng lặng, tạp âm, tiếng nói lẫn, vang, tốc độ, điện thoại, âm lượng (augment.py), chỉ khi train.
- --dev "tên=file.jsonl:Ngôn_ngữ" ...: chọn checkpoint theo WER trung bình khi sinh văn bản thật (eval_wer) thay vì
  eval_loss; giới hạn token theo độ dài audio như evaluate_wer.py.
- --lora_r > 0: LoRA trên LLM (audio encoder train full với --audio_lr), cuối cùng gộp vào trọng số.
- --audio_lr: lr riêng cho audio encoder (0: đóng băng).

    python scripts/train_sft.py --model_path Qwen/Qwen3-ASR-0.6B --output_dir exp/qwen3_asr_vi_v2 \\
        --train_mix data/asr/train.jsonl:22 data/mix/vivos/train.jsonl:6 data/mix/noise/train.jsonl:0.6 \\
        --dev meeting=data/asr/val.jsonl:Vietnamese cv=data/mix/cv/dev.jsonl:Vietnamese --augment 1
"""
import argparse
import dataclasses
import json
import os
import random
import sys
import re
import shutil
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import soundfile as sf
import torch
from qwen_asr import Qwen3ASRModel
from transformers import GenerationConfig, Trainer, TrainerCallback, TrainingArguments

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from augment import Augmenter  # noqa: E402
from cs_metrics import lang_errors  # noqa: E402
from make_jsonl import norm_wer  # noqa: E402

PROCESSOR_FILES = ["config.json", "generation_config.json", "preprocessor_config.json", "processor_config.json",
                   "tokenizer_config.json", "tokenizer.json", "special_tokens_map.json", "chat_template.json",
                   "merges.txt", "vocab.json"]
_CKPT_RE = re.compile(r"^checkpoint-(\d+)$")


def patch_outer_forward(model):
    """Trainer gọi model(...): chuyển thẳng vào thinker (phần tính loss)."""
    if not hasattr(model, "thinker"):
        raise RuntimeError("model không có .thinker: phiên bản qwen-asr không tương thích")

    def _slice_hidden(module, args):
        k = getattr(model.thinker, "_logits_keep", None)
        return (args[0][:, -k:],) + tuple(args[1:]) if k else None

    model.thinker.lm_head.register_forward_pre_hook(_slice_hidden)

    cls = model.__class__
    if getattr(cls, "_forward_patched", False):
        return

    def forward(self, input_ids=None, attention_mask=None, input_features=None, feature_attention_mask=None,
                labels=None, **kwargs):
        kwargs.pop("num_items_in_batch", None)
        # Chỉ tính logits (vocab ~152k) ở K vị trí cuối: nhãn nằm cuối mỗi dòng (đệm trái), nên không cần logits của
        # phần audio/prompt. Tính logits cả chuỗi rồi đổi sang fp32 tốn vài GB với batch audio dài.
        keep = None
        if labels is not None:
            pos = (labels != -100).any(0).nonzero()
            keep = min(labels.shape[1], labels.shape[1] - int(pos[0]) + 1) if len(pos) else 2
        self.thinker._logits_keep = keep
        try:
            out = self.thinker.forward(input_ids=input_ids, attention_mask=attention_mask,
                                       input_features=input_features, feature_attention_mask=feature_attention_mask,
                                       labels=None, use_cache=False, **kwargs)
        finally:
            self.thinker._logits_keep = None
        if labels is not None:
            logits = out.logits[:, :-1].float()          # vị trí t dự đoán token t+1
            tgt = labels[:, -(logits.shape[1]):].to(logits.device)
            out["loss"] = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1),
                                                            ignore_index=-100)
        return out

    cls.forward = forward
    cls._forward_patched = True


def find_latest_checkpoint(output_dir: str) -> Optional[str]:
    if not os.path.isdir(output_dir):
        return None
    ckpts = [(int(m.group(1)), os.path.join(output_dir, d)) for d in os.listdir(output_dir)
             if (m := _CKPT_RE.match(d)) and os.path.isdir(os.path.join(output_dir, d))]
    return max(ckpts)[1] if ckpts else None


def load_audio(path: str, sr: int = 16000) -> np.ndarray:
    wav, file_sr = sf.read(path, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if file_sr != sr:
        import librosa
        wav = librosa.resample(wav, orig_sr=file_sr, target_sr=sr)
    return wav


def resolve_local_dir(model_path: str) -> str:
    """Thư mục chứa file processor/tokenizer của model gốc (tải từ Hub nếu cần) để chép vào mỗi checkpoint."""
    if os.path.isdir(model_path):
        return model_path
    from huggingface_hub import snapshot_download
    return snapshot_download(model_path, allow_patterns=["*.json", "*.txt"])


def copy_processor_files(src_dir: str, dst_dir: str):
    os.makedirs(dst_dir, exist_ok=True)
    for fn in PROCESSOR_FILES:
        src = os.path.join(src_dir, fn)
        if os.path.exists(src) and not (fn == "config.json" and os.path.exists(os.path.join(dst_dir, fn))):
            shutil.copy2(src, os.path.join(dst_dir, fn))


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class ListDataset(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


class MixSampler(torch.utils.data.Sampler):
    """Mỗi epoch lấy từ mỗi nguồn số câu ứng với số giờ yêu cầu (lặp lại nếu nguồn ít hơn), rồi gom theo độ dài:
    trộn đều, chia megabatch, sắp xếp trong megabatch theo độ dài, xáo thứ tự các batch."""

    def __init__(self, groups: List[np.ndarray], hours: List[Optional[float]], durations: np.ndarray, batch: int,
                 seed: int):
        self.groups, self.dur, self.batch, self.seed, self.epoch = groups, durations, batch, seed, 0
        self.n = [len(g) if h is None else max(1, int(round(h * 3600 / float(np.mean(durations[g])))))
                  for g, h in zip(groups, hours)]

    def __len__(self):
        return sum(self.n)

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        picks = []
        for g, n in zip(self.groups, self.n):
            reps = -(-n // len(g))
            picks.append(np.concatenate([rng.permutation(g) for _ in range(reps)])[:n])
        idx = rng.permutation(np.concatenate(picks))
        mega = self.batch * 50
        idx = np.concatenate([m[np.argsort(-self.dur[m], kind="stable")] for m in np.array_split(
            idx, max(1, -(-len(idx) // mega)))])
        batches = [idx[i:i + self.batch] for i in range(0, len(idx), self.batch)]
        order = rng.permutation(len(batches))
        longest = int(np.argmax([self.dur[b].max() for b in batches]))   # batch dài nhất chạy đầu: thiếu VRAM thì
        order = np.concatenate([[longest], order[order != longest]])      # lỗi ngay, không phải sau vài giờ
        for b in order:
            yield from batches[b].tolist()


@dataclass
class Collator:
    processor: Any
    prefix_text: str
    sampling_rate: int = 16000
    augment: Optional[Augmenter] = None

    def load(self, f: Dict[str, Any]) -> np.ndarray:
        a = f["audio"]
        if a == "__noise__":
            if self.augment is not None:
                return self.augment.noise_only(float(f["duration"]))
            return np.zeros(int(float(f["duration"]) * self.sampling_rate), np.float32)
        if isinstance(a, list):   # ghép các lượt nói liền nhau
            parts = []
            for i, path in enumerate(a):
                if i:
                    parts.append(np.zeros(int(random.uniform(0.1, 0.5) * self.sampling_rate), np.float32))
                parts.append(load_audio(path, self.sampling_rate))
            return np.concatenate(parts)
        return load_audio(a, self.sampling_rate)

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        eos = self.processor.tokenizer.eos_token or ""
        audios = [self.load(f) for f in features]
        if self.augment is not None:
            clean = [x for x, f in zip(audios, features) if f["audio"] != "__noise__"]
            audios = [x if f["audio"] == "__noise__" else self.augment(x, [o for o in clean if o is not x])
                      for x, f in zip(audios, features)]
        prefix = [self.prefix_text] * len(features)
        full = [self.prefix_text + f["text"] + eos for f in features]
        full_inputs = self.processor(text=full, audio=audios, return_tensors="pt", padding=True, truncation=False)
        prefix_inputs = self.processor(text=prefix, audio=audios, return_tensors="pt", padding=True, truncation=False)
        # chỉ tính loss trên phần trả lời "language X<asr_text>...<eos>": đó là n token thật cuối cùng của mỗi câu,
        # n = độ dài câu đầy đủ - độ dài prefix. Processor của Qwen3-ASR đệm bên TRÁI (dù tokenizer ghi "right"),
        # nên không thể che nhãn theo vị trí tính từ 0 như script gốc; cách này đúng với cả hai phía đệm.
        ids, mask = full_inputs["input_ids"], full_inputs["attention_mask"]
        labels = torch.full_like(ids, -100)
        for i, pl in enumerate(prefix_inputs["attention_mask"].sum(dim=1).tolist()):
            real = mask[i].nonzero().squeeze(-1)
            tgt = real[pl:] if len(real) > pl else real[:0]
            labels[i, tgt] = ids[i, tgt]
        full_inputs["labels"] = labels
        return full_inputs


class CastFloatInputsTrainer(Trainer):
    group_lengths: Optional[List[float]] = None  # độ dài (giây) từng câu train: gom batch theo độ dài
    mix_sampler: Optional[MixSampler] = None
    dev_sets: Optional[List[tuple]] = None        # [(tên, các dòng, ngôn ngữ)]: chọn checkpoint theo WER
    prefix_text: str = ""
    processor: Any = None
    tok_per_sec: float = 10.0
    audio_lr: Optional[float] = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # forward nhận **kwargs nên Trainer tưởng model tự chuẩn hoá loss theo num_items_in_batch và không chia
        # cho gradient_accumulation_steps (loss log ra bị nhân grad_acc). Loss ở đây là trung bình mỗi batch.
        self.model_accepts_loss_kwargs = False

    def _get_train_sampler(self, train_dataset=None):
        if self.mix_sampler is not None:
            return self.mix_sampler
        if self.group_lengths is not None:
            from transformers.trainer_pt_utils import LengthGroupedSampler
            return LengthGroupedSampler(self.args.train_batch_size * self.args.gradient_accumulation_steps,
                                        lengths=self.group_lengths)
        return super()._get_train_sampler(train_dataset)

    def get_eval_dataloader(self, eval_dataset=None):
        # eval_loss không tăng cường audio: DataLoader dùng bản sao collator không có augment
        collator = self.data_collator
        if getattr(collator, "augment", None) is not None:
            self.data_collator = dataclasses.replace(collator, augment=None)
        try:
            return super().get_eval_dataloader(eval_dataset)
        finally:
            self.data_collator = collator

    def create_optimizer(self):
        if self.audio_lr is None or self.optimizer is not None:
            return super().create_optimizer()
        decay, no_decay, audio = [], [], []
        for n, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            if "audio_tower" in n:
                audio.append(p)
            elif p.ndim < 2 or "norm" in n or n.endswith(".bias"):
                no_decay.append(p)
            else:
                decay.append(p)
        groups = [{"params": decay, "weight_decay": self.args.weight_decay},
                  {"params": no_decay, "weight_decay": 0.0},
                  {"params": audio, "weight_decay": self.args.weight_decay, "lr": self.audio_lr}]
        cls, kwargs = Trainer.get_optimizer_cls_and_kwargs(self.args, self.model)
        self.optimizer = cls([g for g in groups if g["params"]], **kwargs)
        return self.optimizer

    @torch.no_grad()
    def transcribe(self, rows, lang: str, batch_size: int) -> List[str]:
        model = self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model
        hyps = []
        prompt = self.prefix_text + f"language {lang}<asr_text>"
        for i in range(0, len(rows), batch_size):
            batch = rows[i:i + batch_size]
            audios = [load_audio(r["audio"]) for r in batch]
            inputs = self.processor(text=[prompt] * len(batch), audio=audios, return_tensors="pt", padding=True)
            inputs = self._prepare_inputs(dict(inputs))
            longest = max(len(a) for a in audios) / 16000
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.args.fp16):
                out = model.generate(**inputs, max_new_tokens=min(256, int(self.tok_per_sec * longest + 16)))
            seq = out.sequences if hasattr(out, "sequences") else out
            hyps += self.processor.batch_decode(seq[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True,
                                                clean_up_tokenization_spaces=False)
        return hyps

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        if not self.dev_sets:
            return super().evaluate(eval_dataset, ignore_keys, metric_key_prefix)
        import jiwer
        was_training = self.model.training
        self.model.eval()
        metrics, t0 = {}, time.time()
        for name, rows, lang in self.dev_sets:
            hyps = self.transcribe(rows, lang, self.args.per_device_eval_batch_size)
            pairs = [(norm_wer(r["text"].split("<asr_text>", 1)[-1], lang), norm_wer(h, lang))
                     for r, h in zip(rows, hyps)]
            pairs = [(r, h) for r, h in pairs if r]
            metrics[f"{metric_key_prefix}_wer_{name}"] = round(100 * jiwer.wer([p[0] for p in pairs],
                                                                                 [p[1] for p in pairs]), 2)
            if lang == "Vietnamese":   # chỉ để theo dõi, không dùng chọn checkpoint
                le = lang_errors([p[0] for p in pairs], [p[1] for p in pairs])
                if le.get("cs_wer") is not None and le["n_en_words"] >= 20:
                    metrics[f"{metric_key_prefix}_cswer_{name}"] = le["cs_wer"]
                    metrics[f"{metric_key_prefix}_viwer_{name}"] = le["vi_wer"]
        metrics[f"{metric_key_prefix}_wer"] = round(float(np.mean([metrics[f"{metric_key_prefix}_wer_{n}"]
                                                                   for n, _, _ in self.dev_sets])), 2)
        metrics[f"{metric_key_prefix}_runtime"] = round(time.time() - t0, 1)
        self.model.train(was_training)
        self.log(metrics)
        self.control = self.callback_handler.on_evaluate(self.args, self.state, self.control, metrics)
        return metrics

    def log(self, logs, *args, **kwargs):
        if torch.cuda.is_available() and "loss" in logs:
            logs["mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
        super().log(logs, *args, **kwargs)

    def _prepare_inputs(self, inputs):
        inputs = super()._prepare_inputs(inputs)
        dtype = getattr(self.model, "dtype", None)
        if dtype is not None:
            for k, v in list(inputs.items()):
                if torch.is_tensor(v) and v.is_floating_point():
                    inputs[k] = v.to(dtype=dtype)
        return inputs


class CopyProcessorFilesCallback(TrainerCallback):
    """Mỗi checkpoint nạp được ngay bằng Qwen3ASRModel.from_pretrained."""

    def __init__(self, src_dir: str):
        self.src_dir = src_dir

    def on_save(self, args, state, control, **kwargs):
        if args.process_index == 0:
            copy_processor_files(self.src_dir, os.path.join(args.output_dir, f"checkpoint-{state.global_step}"))
        return control


class TimeLimitCallback(TrainerCallback):
    """Dừng sau max_hours (tính từ lúc bắt đầu train), lưu checkpoint để lần chạy sau tiếp tục."""

    def __init__(self, max_hours: float):
        self.deadline = time.time() + max_hours * 3600 if max_hours > 0 else None

    def on_step_end(self, args, state, control, **kwargs):
        if self.deadline and time.time() > self.deadline:
            print(f"[time limit] dừng ở bước {state.global_step}, lưu checkpoint")
            control.should_evaluate = bool(args.eval_strategy != "no")
            control.should_save = True
            control.should_training_stop = True
        return control


def parse_args():
    p = argparse.ArgumentParser("Qwen3-ASR fine-tuning")
    p.add_argument("--model_path", default="Qwen/Qwen3-ASR-0.6B")
    p.add_argument("--train_file", default="", help="một file train (không trộn)")
    p.add_argument("--train_mix", nargs="*", default=[], help='"file.jsonl:giờ_mỗi_epoch" ...; giờ bỏ trống = cả file')
    p.add_argument("--dev", nargs="*", default=[], help='"tên=file.jsonl:Ngôn_ngữ": chọn checkpoint theo WER')
    p.add_argument("--dev_n", type=int, default=250, help="số câu lấy ngẫu nhiên mỗi tập dev")
    p.add_argument("--tok_per_sec", type=float, default=10.0)
    p.add_argument("--augment", type=int, default=0)
    p.add_argument("--max_dur", type=float, default=30.0, help="bỏ câu train dài hơn (giây): câu dài làm thiếu VRAM")
    p.add_argument("--lora_r", type=int, default=0, help="> 0: LoRA trên LLM thay vì train full")
    p.add_argument("--audio_lr", type=float, default=-1, help="lr audio encoder; -1: bằng --lr, 0: đóng băng")
    p.add_argument("--eval_file", default="")
    p.add_argument("--output_dir", default="exp/qwen3_asr_vi")
    p.add_argument("--sr", type=int, default=16000)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--grad_acc", type=int, default=4)
    p.add_argument("--eval_batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--max_steps", type=int, default=-1, help="> 0: dừng sau số bước này (thử nhanh)")
    p.add_argument("--warmup_ratio", type=float, default=0.03)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--lr_scheduler_type", default="cosine")
    p.add_argument("--optim", default="adamw_torch_fused", help="adamw_bnb_8bit để tiết kiệm VRAM (cần bitsandbytes)")
    p.add_argument("--grad_ckpt", type=int, default=1)
    p.add_argument("--freeze_audio_tower", type=int, default=0)
    p.add_argument("--precision", choices=["auto", "bf16", "fp16", "fp32"], default="auto",
                   help="auto: bf16 nếu GPU hỗ trợ, không thì fp16 autocast trên trọng số fp32")
    p.add_argument("--log_steps", type=int, default=20)
    p.add_argument("--eval_steps", type=int, default=500)
    p.add_argument("--eval_on_start", type=int, default=1, help="1: đo dev ở bước 0 (model gốc) để so sánh")
    p.add_argument("--save_total_limit", type=int, default=2)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--max_hours", type=float, default=0, help="> 0: dừng êm sau số giờ train này")
    p.add_argument("--resume", type=int, default=1, help="1: chạy tiếp từ checkpoint mới nhất trong output_dir")
    p.add_argument("--seed", type=int, default=1234)
    return p.parse_args()


def main():
    a = parse_args()
    precision = a.precision
    if precision == "auto":
        precision = ("fp32" if not torch.cuda.is_available() else
                     "bf16" if torch.cuda.is_bf16_supported() else "fp16")
    load_dtype = torch.bfloat16 if precision == "bf16" else torch.float32
    print(f"[precision] {precision}, trọng số {load_dtype}")

    wrapper = Qwen3ASRModel.from_pretrained(a.model_path, dtype=load_dtype, device_map=None)
    model, processor = wrapper.model, wrapper.processor
    patch_outer_forward(model)
    model.generation_config = GenerationConfig.from_model_config(model.config)
    if a.lora_r > 0:
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05, bias="none",
                         target_modules=r".*thinker\.model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)")
        model = get_peft_model(model, cfg)
        for prm in model.get_base_model().thinker.audio_tower.parameters():   # audio encoder vẫn train full
            prm.requires_grad_(a.audio_lr != 0)
    if a.freeze_audio_tower or a.audio_lr == 0:
        for prm in (model.get_base_model() if a.lora_r > 0 else model).thinker.audio_tower.parameters():
            prm.requires_grad_(False)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[params] train {n_train / 1e6:.0f}M / {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M")

    # prompt cố định: system rỗng + audio, kết thúc ở "<|im_start|>assistant\n"; nhãn bắt đầu bằng "language X<asr_text>"
    msgs = [{"role": "system", "content": ""}, {"role": "user", "content": [{"type": "audio", "audio": None}]}]
    prefix_text = processor.apply_chat_template([msgs], add_generation_prompt=True, tokenize=False)[0]

    mix = [(x.rsplit(":", 1)[0], float(x.rsplit(":", 1)[1]) if ":" in x and x.rsplit(":", 1)[1] else None)
           for x in a.train_mix] or [(a.train_file, None)]
    rows, groups, hours = [], [], []
    for path, h in mix:
        r = read_jsonl(path)
        n0 = len(r)
        r = [x for x in r if float(x.get("duration", 0)) <= a.max_dur]
        if len(r) < n0:
            print(f"[mix] {path}: bỏ {n0 - len(r)} câu dài hơn {a.max_dur:g} s")
        groups.append(np.arange(len(rows), len(rows) + len(r)))
        hours.append(h)
        rows += r
        print(f"[mix] {path}: {len(r)} câu, {sum(float(x['duration']) for x in r) / 3600:.1f} giờ"
              + (f" -> lấy {h} giờ/epoch" if h is not None else ""))
    train_ds = ListDataset(rows)
    durations = np.array([float(r.get("duration", 5.0)) for r in rows])
    sampler = MixSampler(groups, hours, durations, a.batch_size, a.seed)
    print(f"[mix] {len(sampler)} câu/epoch, ~{sum(durations[g].mean() * n for g, n in zip(groups, sampler.n)) / 3600:.1f}"
          f" giờ, {len(sampler) // (a.batch_size * a.grad_acc)} bước/epoch")
    dev_sets = []
    for d in a.dev:
        name, rest = d.split("=", 1)
        path, lang = rest.rsplit(":", 1)
        r = read_jsonl(path)
        r = random.Random(0).sample(r, min(a.dev_n, len(r)))
        dev_sets.append((name, sorted(r, key=lambda x: float(x.get("duration", 0))), lang))
    eval_ds = ListDataset(read_jsonl(a.eval_file)) if a.eval_file else (
        ListDataset(dev_sets[0][1]) if dev_sets else None)   # Trainer cần eval_dataset; WER dùng dev_sets
    do_eval = eval_ds is not None
    resume = find_latest_checkpoint(a.output_dir) if a.resume else None

    args = TrainingArguments(
        output_dir=a.output_dir,
        per_device_train_batch_size=a.batch_size,
        per_device_eval_batch_size=a.eval_batch_size,
        gradient_accumulation_steps=a.grad_acc,
        learning_rate=a.lr,
        num_train_epochs=a.epochs,
        max_steps=a.max_steps,
        warmup_ratio=a.warmup_ratio,
        weight_decay=a.weight_decay,
        lr_scheduler_type=a.lr_scheduler_type,
        optim=a.optim,
        logging_steps=a.log_steps,
        eval_strategy="steps" if do_eval else "no",
        eval_steps=a.eval_steps,
        eval_on_start=bool(a.eval_on_start and do_eval and not resume),
        save_strategy="steps",
        save_steps=a.eval_steps,
        save_total_limit=a.save_total_limit,
        save_safetensors=True,
        load_best_model_at_end=do_eval,
        metric_for_best_model="eval_wer" if dev_sets else "eval_loss",
        greater_is_better=False,
        bf16=precision == "bf16",
        fp16=precision == "fp16",
        gradient_checkpointing=bool(a.grad_ckpt),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=a.num_workers,
        dataloader_pin_memory=True,
        dataloader_persistent_workers=a.num_workers > 0,
        remove_unused_columns=False,
        prediction_loss_only=True,  # eval chỉ cần loss, không giữ logits (vocab ~150k) trong bộ nhớ
        ddp_find_unused_parameters=False,
        report_to="none",
        seed=a.seed,
    )
    base_dir = resolve_local_dir(a.model_path)
    trainer = CastFloatInputsTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=Collator(processor, prefix_text, a.sr, Augmenter(a.sr) if a.augment else None),
        processing_class=processor.tokenizer,
        callbacks=[CopyProcessorFilesCallback(base_dir), TimeLimitCallback(a.max_hours)],
    )
    trainer.mix_sampler, trainer.dev_sets, trainer.prefix_text = sampler, dev_sets, prefix_text
    trainer.processor, trainer.tok_per_sec = processor, a.tok_per_sec
    if a.audio_lr > 0:
        trainer.audio_lr = a.audio_lr
    if resume and trainer.is_world_process_zero():
        print(f"[resume] {resume}")
    trainer.train(resume_from_checkpoint=resume)

    final = os.path.join(a.output_dir, "final")
    if a.lora_r > 0:   # gộp LoRA vào trọng số để nạp được như model thường
        if trainer.is_world_process_zero():
            trainer.model.merge_and_unload().save_pretrained(final, safe_serialization=True)
    else:
        trainer.save_model(final)
    if not trainer.is_world_process_zero():
        return
    copy_processor_files(base_dir, final)
    if trainer.state.best_model_checkpoint:
        metric = "eval_wer" if dev_sets else "eval_loss"
        print(f"[best] {trainer.state.best_model_checkpoint} {metric}={trainer.state.best_metric:.4f}")
    print(f"[done] model -> {final}")


if __name__ == "__main__":
    main()
