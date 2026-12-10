#!/usr/bin/env python3
"""Sinh hai notebook Colab:

- notebooks/colab_finetune.ipynb: fine-tune Qwen3-ASR-0.6B với dữ liệu của campplus-vi-spk
- notebooks/colab_demo.ipynb: chạy thử model đã fine-tune (tải file lên, ghi âm, giao diện Gradio)

Notebook không clone repo mà nhúng code của scripts/ bằng %%writefile; sửa code trong scripts/ rồi chạy lại:

    python build_colab_notebook.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORK = "/content/qwen3-asr-vi"
EMBED = ["scripts/make_jsonl.py", "scripts/cs_metrics.py", "scripts/augment.py", "scripts/train_sft.py", "scripts/evaluate_wer.py",
         "scripts/push_to_hub.py", "scripts/prep_public.py", "scripts/prep_train_mix.py"]
BASE_MODEL = "Qwen/Qwen3-ASR-0.6B"
HF_DATA_REPO = "hoannh2004/vi-spk-data"                    # dataset PRIVATE của campplus-vi-spk
HF_MODEL_REPO = "hoannh2004/Qwen3-ASR-0.6B-vi-en-cs-hn04"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def cells() -> list[dict]:
    out = [
        md(f"""
# Fine-tune Qwen3-ASR-0.6B cho tiếng Việt chen tiếng Anh (Colab)

Model gốc [`{BASE_MODEL}`](https://huggingface.co/{BASE_MODEL}) → [`{HF_MODEL_REPO}`](https://huggingface.co/{HF_MODEL_REPO}).

Dữ liệu: bộ dữ liệu của **campplus-vi-spk** (dataset private `{HF_DATA_REPO}`): 55.6k lượt nói, ~58 giờ, 600 giọng,
hội thoại họp mô phỏng có nhiều từ tiếng Anh chen vào (GPU, deadline, fine-tuning...). Audio lấy từ `vi_spk_data_flac.tar`,
transcript từ `asr/transcripts.tsv` (sinh bằng `scripts/build_transcripts.py`). Chia train/val/test **theo speaker**
như khi train CAM++: 100 speaker test không có trong train.

Chạy lần lượt từ trên xuống (Runtime → Change runtime type → **L4** hoặc **A100**; T4 chạy được nhưng chậm hơn,
không có bf16 nên train fp16 trên trọng số fp32 với Adam 8-bit):

1. **Cấu hình**, rồi ô **token Hugging Face** (Colab Secrets 🔑, bật *Notebook access*), phải **bấm chạy bằng tay**.
2. **Cài đặt và code**: `qwen-asr`, các ô `%%writefile` ghi code ra `{WORK}`.
3. **Dữ liệu**: tải audio + transcript, sinh `train/val/test.jsonl`; **3b** tải dữ liệu công khai để trộn vào train
   (VIVOS, Common Voice, FLEURS, ViEn-CS, FLEURS en) và tập dev chọn checkpoint.
4. **Mốc so sánh**: WER của model gốc trên test.
5. **Train** (v3): mỗi epoch lấy mẫu từng nguồn theo số giờ trong `MIX`, tăng cường audio, chọn checkpoint theo
   WER trên các tập dev. Checkpoint mỗi `EVAL_STEPS` bước; `USE_DRIVE = True` thì khi Colab ngắt, chạy lại notebook sẽ
   train tiếp từ checkpoint mới nhất trên Drive.
6. **Đánh giá**: WER/CER model gốc vs fine-tune, thử vài câu.
7. **Push** lên Hugging Face (tuỳ chọn).

*Notebook này được sinh bởi `build_colab_notebook.py` của repo `qwen3-asr-vi`, đừng sửa code trực tiếp ở đây.*
"""),
        md("## 1. Cấu hình"),
        code(f"""
BASE_MODEL    = "{BASE_MODEL}"
HF_DATA_REPO  = "{HF_DATA_REPO}"
HF_MODEL_REPO = "{HF_MODEL_REPO}"
HF_SECRET     = "HF"      # tên secret chứa token HF trong Colab Secrets
TRANSCRIPTS   = "asr/transcripts.tsv"   # file trong HF_DATA_REPO, hoặc đường dẫn trên Drive (/content/drive/...)
USE_DRIVE  = True         # lưu checkpoint lên Drive: Colab ngắt thì chạy lại notebook để train tiếp
WORK       = "{WORK}"
EPOCHS     = 3
LR         = 1e-5
EVAL_STEPS = 250          # WER trên dev và lưu checkpoint mỗi N bước (giữ 2 cái gần nhất + cái tốt nhất)
MAX_HOURS  = 0            # > 0: dừng êm sau N giờ train và lưu checkpoint (trước khi Colab hết giờ)
LORA_R     = 0            # > 0: LoRA trên LLM (bản B), 0: train full (bản A)
AUDIO_LR   = 0            # lr audio encoder: 0 = đóng băng (giữ encoder học từ giọng thật), -1 = LR
GRAD_CKPT  = 0            # 1 nếu thiếu VRAM (chậm hơn ~25%)
AUGMENT    = 1
# số giờ lấy từ mỗi nguồn trong MỘT epoch (~45 giờ, ~520 bước với batch 64). v3 bỏ VLSP 2020: transcript của nó
# phiên âm từ tiếng Anh ("diu túp", "phây búc"), làm v2 viết "google" thành "gô" (CS-WER ViEn-CS 46 -> 94).
MIX = {{
    "data/asr/train.jsonl": 14,                   # họp, Việt chen Anh (42 giờ)
    "data/mix/meeting_concat/train.jsonl": 3,     # họp: 2-5 lượt ghép thành đoạn 12-28 s
    "data/mix/vivos/train.jsonl": 7,
    "data/mix/cv/train.jsonl": 2,
    "data/mix/fleurs/train.jsonl": 7,             # giữ nguyên chính tả từ tiếng Anh
    "data/mix/viencs/train.jsonl": 6.5,           # Việt chen Anh, ghi âm thật (gần hết phần ghi âm thật)
    "data/mix/fleurs_en/train.jsonl": 5,          # tiếng Anh
    "data/mix/noise/train.jsonl": 0.6,            # không có tiếng nói -> "language None"
}}
RUN        = "v3"         # tên lần train: checkpoint ở MyDrive/qwen3_asr_vi_<RUN>
DEV = {{"meeting": ("data/asr/val.jsonl", "Vietnamese"), "cv": ("data/mix/cv/dev.jsonl", "Vietnamese"),
       "fleurs": ("data/mix/fleurs/dev.jsonl", "Vietnamese"), "fleurs_en": ("data/mix/fleurs_en/dev.jsonl", "English")}}
DEV_N      = 250          # số câu mỗi tập dev khi chọn checkpoint
QUICK_TEST = False        # True: ít dữ liệu, 30 bước, để kiểm tra pipeline trước khi train thật
EVAL_LIMIT = 2000         # số câu test họp (ngẫu nhiên, cố định) để tính WER; 0 = toàn bộ 9.3k câu
PUSH_TO_HF = False        # True: push model cuối lên HF_MODEL_REPO ở mục 7
V1_MODEL   = "/content/drive/MyDrive/qwen3_asr_vi_exp/final"   # bản v1 để so sánh (bỏ qua nếu không có)

N_EVAL = 100 if QUICK_TEST else EVAL_LIMIT
if QUICK_TEST:
    USE_DRIVE = False     # chạy thử: lưu trên đĩa Colab, không lẫn với checkpoint của lần train thật
    DEV_N = 40
EXP_DIR = ("/content/drive/MyDrive/" if USE_DRIVE else "/content/exp/") + f"qwen3_asr_vi_{{RUN}}" + (
    f"_lora{{LORA_R}}" if LORA_R else "")
MIX_DIR = "data/mix_quick" if QUICK_TEST else "data/mix"   # chạy thử không để lại dữ liệu thiếu cho lần train thật
if QUICK_TEST:
    EXP_DIR += "_quick"
print("QUICK_TEST =", QUICK_TEST, "| EXP_DIR =", EXP_DIR)
"""),
        code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv
if USE_DRIVE or TRANSCRIPTS.startswith("/content/drive"):
    from google.colab import drive
    drive.mount("/content/drive")
"""),
        md("## Token Hugging Face (bấm chạy tay)\n"
           "Colab chỉ trả secret khi ô được chạy từ giao diện. Token cần quyền đọc dataset private, quyền ghi nếu push model."),
        code("""
import os
from google.colab import userdata
os.environ["HF_TOKEN"] = userdata.get(HF_SECRET).strip()
print("đã nạp HF_TOKEN")
"""),
        md("## SSH vào runtime (tuỳ chọn)\n"
           "Chạy lệnh dài (train, đánh giá) từ máy mình qua SSH thay vì giữ ô mở. Chỉ đăng nhập bằng khoá (tắt mật khẩu), "
           "qua tunnel Cloudflare tạm thời (`trycloudflare.com`, không cần tài khoản). Máy mình cần `cloudflared`, rồi:\n"
           "`ssh -o ProxyCommand='cloudflared access ssh --hostname %h' root@<host in ra>`. "
           "Đổi loại GPU là Colab cấp máy mới: phải chạy lại ô này. Colab bản miễn phí không cho SSH."),
        code('''
SSH_PUBKEY = ""   # khoá công khai của máy mình (ssh-ed25519 ...); để trống thì bỏ qua
import os, re, subprocess, time
if SSH_PUBKEY:
    subprocess.run("apt-get -qq update && apt-get -qq install -y openssh-server > /dev/null", shell=True, check=True)
    os.makedirs("/root/.ssh", mode=0o700, exist_ok=True); os.makedirs("/run/sshd", exist_ok=True)
    with open("/root/.ssh/authorized_keys", "w") as f:
        f.write(SSH_PUBKEY.strip() + "\\n")
    os.chmod("/root/.ssh/authorized_keys", 0o600)
    # sshd riêng với file cấu hình riêng (ảnh Colab có sẵn sshd_config cổng 2222, không đụng tới)
    with open("/etc/ssh/sshd_colab.conf", "w") as f:
        f.write("Port 2200\\nListenAddress 127.0.0.1\\nPermitRootLogin prohibit-password\\nPubkeyAuthentication yes\\n"
                "PasswordAuthentication no\\nKbdInteractiveAuthentication no\\nUsePAM no\\n"
                "AuthorizedKeysFile .ssh/authorized_keys\\nPidFile /run/sshd_colab.pid\\n"
                "Subsystem sftp /usr/lib/openssh/sftp-server\\n")
    # shell SSH dùng cùng môi trường với notebook (PATH, CUDA...), trừ token
    with open("/root/.colab_env", "w") as f:
        for k, v in os.environ.items():
            if re.fullmatch(r"[A-Z_][A-Z0-9_]*", k) and "TOKEN" not in k and "SECRET" not in k:
                f.write(f"export {k}={v!r}\\n")
    rc = open("/root/.bashrc").read()
    if "colab_env" not in rc:   # đầu file: .bashrc của Ubuntu thoát sớm với shell không tương tác (ssh host lệnh)
        open("/root/.bashrc", "w").write("[ -f /root/.colab_env ] && . /root/.colab_env\\n" + rc)
    subprocess.run("ssh-keygen -A >/dev/null; [ -f /run/sshd_colab.pid ] && kill $(cat /run/sshd_colab.pid); "
                   "/usr/sbin/sshd -f /etc/ssh/sshd_colab.conf", shell=True, check=True)
    if not os.path.exists("/usr/local/bin/cloudflared"):
        subprocess.run("wget -q -O /usr/local/bin/cloudflared https://github.com/cloudflare/cloudflared/releases/"
                       "latest/download/cloudflared-linux-amd64 && chmod +x /usr/local/bin/cloudflared", shell=True, check=True)
    # tunnel nhanh không cần tài khoản; Cloudflare trả 429 nếu tạo nhiều tunnel liền nhau: chờ rồi thử lại
    host = None
    for attempt in range(8):
        subprocess.run("pkill -f '^cloudflared tunnel'", shell=True)
        subprocess.Popen("cloudflared tunnel --no-autoupdate --url ssh://127.0.0.1:2200 > /content/cloudflared.log 2>&1",
                         shell=True)
        for _ in range(60):
            time.sleep(1)
            log = open("/content/cloudflared.log").read()
            m = re.search(r"https://([a-z0-9-]+\\.trycloudflare\\.com)", log)
            if m or "provisioning failed" in log:
                break
        if m:
            host = m.group(1); break
        print(f"tạo tunnel lỗi (lần {attempt + 1}/8): {log.strip().splitlines()[-1][:150]}; thử lại sau 90 s")
        time.sleep(90)
    print("SSH host:", host) if host else print(log[-2000:])
'''),
        md("## 2. Cài đặt và code\n"
           "`qwen-asr` ghim `transformers==4.57.6`, bản này cần `huggingface_hub<1`. Nếu pip báo cần restart thì "
           "Runtime → Restart session rồi chạy lại từ mục 1 (bỏ qua ô cài đặt)."),
        code(f"!mkdir -p {WORK}/scripts\n"
             '!pip -q install -U qwen-asr "huggingface_hub<1" "datasets>=3" jiwer soundfile bitsandbytes num2words peft'),
    ]
    for rel in EMBED:
        out.append(code(f"%%writefile {WORK}/{rel}\n" + (ROOT / rel).read_text(encoding="utf-8")))
    out += [
        md("## 3. Dữ liệu\nTải `vi_spk_data_flac.tar` và giải nén ra đĩa của Colab (đọc nhanh hơn Drive)."),
        code("""
import os, shutil
from huggingface_hub import hf_hub_download
%cd {WORK}
if not os.path.isdir("data/raw"):
    tar = hf_hub_download(HF_DATA_REPO, "vi_spk_data_flac.tar", repo_type="dataset", local_dir="/content/dl")
    !mkdir -p data && tar -xf "{tar}" -C data && rm -f "{tar}"
os.makedirs("data/asr", exist_ok=True)
src = TRANSCRIPTS if TRANSCRIPTS.startswith("/") else \\
    hf_hub_download(HF_DATA_REPO, TRANSCRIPTS, repo_type="dataset", local_dir="/content/dl")
shutil.copy(src, "data/transcripts.tsv")
LIMIT = 200 if QUICK_TEST else 0
!python scripts/make_jsonl.py --transcripts data/transcripts.tsv --raw-dir data/raw --out-dir data/asr --limit {LIMIT}
!head -n 2 data/asr/train.jsonl
"""),
        md("## 3b. Dữ liệu trộn và tập dev\n"
           "Tải ~5 GB (VIVOS, Common Voice, FLEURS vi/en, ViEn-CS) ra đĩa Colab, đổi sang wav 16 kHz, "
           "khoảng 20-30 phút. Không dùng tập test nào của mục 6b. `QUICK_TEST` chỉ lấy vài nguồn nhỏ."),
        code("""
%cd {WORK}
SETS = "meeting_concat cv noise" if QUICK_TEST else "meeting_concat vivos cv fleurs viencs fleurs_en noise"
!python scripts/prep_train_mix.py --meeting data/asr/train.jsonl --out {MIX_DIR} --sets {SETS}
"""),
        md("## 4. Mốc so sánh: model gốc (chưa fine-tune)"),
        code("""
%cd {WORK}
cmd = (f"python scripts/evaluate_wer.py --data data/asr/test.jsonl --train-file data/asr/train.jsonl "
       f"--models {BASE_MODEL} --out-dir {EXP_DIR}/eval_base --limit {N_EVAL}")
!{cmd}
"""),
        md("## 5. Train\n"
           "Batch chọn theo VRAM, batch hiệu dụng 64 câu. Chạy lại ô này sau khi Colab ngắt: tự train tiếp từ "
           "checkpoint mới nhất trong `EXP_DIR`. Log có `eval_wer_<tập dev>`; checkpoint tốt nhất theo `eval_wer`."),
        code("""
import os, torch
%cd {WORK}
mem = torch.cuda.get_device_properties(0).total_memory / 2**30
BATCH, GRAD_ACC = (32, 2) if mem > 60 else (16, 4) if mem > 30 else (8, 8) if mem > 20 else (4, 16)
OPTIM = "adamw_torch_fused" if mem > 30 else "adamw_bnb_8bit"   # T4/L4: Adam 8-bit, checkpoint cũng nhẹ hơn
loc = lambda f: f.replace("data/mix/", MIX_DIR + "/")
mix = " ".join(f"{loc(f)}:{h}" for f, h in MIX.items() if os.path.exists(loc(f)))
dev = " ".join(f"{n}={loc(f)}:{l}" for n, (f, l) in DEV.items() if os.path.exists(loc(f)))
EXTRA = "--max_steps 30 --eval_steps 15" if QUICK_TEST else f"--eval_steps {EVAL_STEPS} --max_hours {MAX_HOURS}"
TRAIN_CMD = (f"python -u scripts/train_sft.py --model_path {BASE_MODEL} --output_dir {EXP_DIR} "
             f"--train_mix {mix} --dev {dev} --dev_n {DEV_N} --augment {AUGMENT} "
             f"--batch_size {BATCH} --grad_acc {GRAD_ACC} --eval_batch_size {BATCH * 2} --lr {LR} --epochs {EPOCHS} "
             f"--optim {OPTIM} --grad_ckpt {GRAD_CKPT} --lora_r {LORA_R} --audio_lr {AUDIO_LR} --num_workers 4 {EXTRA}")
print(f"{torch.cuda.get_device_name(0)} {mem:.0f} GB -> batch {BATCH} x {GRAD_ACC}, {OPTIM}")
print(TRAIN_CMD)
"""),
        code("""
# Train chạy TRỰC TIẾP trong ô (giữ ô mở). Hoặc dùng ô CHẠY NỀN bên dưới; chỉ chạy MỘT trong hai.
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
!{TRAIN_CMD}
"""),
        code("""
# Train CHẠY NỀN (ô trả về ngay, không cần giữ ô mở). Log: {EXP_DIR}/train.log, xem bằng ô bên dưới.
import subprocess
os.makedirs(EXP_DIR, exist_ok=True)
env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", TQDM_MININTERVAL="60")
train_proc = subprocess.Popen(TRAIN_CMD, shell=True, stdout=open(f"{EXP_DIR}/train.log", "a"),
                              stderr=subprocess.STDOUT, env=env, cwd=WORK)
print("PID", train_proc.pid)
"""),
        code("""
# Tiến độ train chạy nền: chạy lại ô này bất cứ lúc nào (WAIT giây: chờ trước khi đọc log)
import os, re, time
WAIT = 0
time.sleep(WAIT)
txt = open(f"{EXP_DIR}/train.log", errors="ignore").read()
lines = [l for l in re.split(r"[\\r\\n]+", txt) if l.strip()]
keep = [l for l in lines if re.search(r"loss|eval_wer|mix|resume|best|done|Error|error|Traceback|precision|params|it/s|s/it", l)]
print("\\n".join(keep[-12:]))
print("đang chạy:", train_proc.poll() is None if "train_proc" in globals() else "?")
if os.path.exists(f"{EXP_DIR}/post.log"):
    print("--- post.log (đánh giá + push) ---")
    print("\\n".join([l for l in re.split(r"[\\r\\n]+", open(f"{EXP_DIR}/post.log", errors="ignore").read()) if l.strip()][-10:]))
!nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
"""),
        code("""
# Lệnh đánh giá dùng ở mục 6, 6b và ô tự đánh giá sau train (chạy ô này trước các ô đó)
import os, sys
%cd {WORK}
sys.path.insert(0, "scripts")
from prep_public import LANG
PUBLIC_SETS = ["vivos", "cv", "fleurs", "viencs", "librispeech", "fleurs_en"]
MODELS = lambda exp: " ".join([BASE_MODEL] + ([V1_MODEL] if os.path.isdir(V1_MODEL) and not QUICK_TEST else [])
                              + [f"{exp}/final"])
EVAL_CMD = lambda exp: (f"python -u scripts/evaluate_wer.py --data data/asr/test.jsonl --train-file data/asr/train.jsonl "
                        f"--models {MODELS(exp)} --out-dir {exp}/eval --limit {N_EVAL}")
PUBLIC_CMD = lambda exp, s: (f"python -u scripts/evaluate_wer.py --data data/public/{s}/test.jsonl --language {LANG[s]} "
                             f"--models {MODELS(exp)} --out-dir {exp}/eval_public/{s}" + (" --limit 100" if QUICK_TEST else ""))
"""),
        code("""
# Sau khi train CHẠY NỀN xong: tự đánh giá mục 6 và 6b (model gốc, v1, bản mới). Ô trả về ngay. Không tự push:
# xem kết quả rồi chạy mục 7. Log: {EXP_DIR}/post.log
import os, subprocess, threading

def _after_train(proc=train_proc, exp=EXP_DIR):
    proc.wait()
    log = open(f"{exp}/post.log", "a")
    if "[done]" not in open(f"{exp}/train.log", errors="ignore").read():
        log.write(f"train dừng (mã {proc.returncode}) mà chưa xong: không đánh giá\\n"); log.close(); return
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    run = lambda c: subprocess.run(c, shell=True, cwd=WORK, env=env, stdout=log, stderr=subprocess.STDOUT)
    run(EVAL_CMD(exp))
    run(f"python -u scripts/prep_public.py --sets {' '.join(PUBLIC_SETS)} --out data/public")
    for s in PUBLIC_SETS:
        run(PUBLIC_CMD(exp, s))
    log.write("POST_DONE\\n"); log.close()

after_thread = threading.Thread(target=_after_train, daemon=True)
after_thread.start()
print("đã hẹn: train xong -> đánh giá test họp", N_EVAL, "câu + 6 tập công khai")
"""),
        md("## 6. Đánh giá: model gốc, v1, bản mới\n"
           "WER đã đổi số viết bằng chữ số sang chữ (`wer_raw`: không đổi, như cách tính của v1). Giới hạn token sinh "
           "theo độ dài audio (chặn vòng lặp). Kết quả từng câu: `EXP_DIR/eval/*.tsv`."),
        code("""
!{EVAL_CMD(EXP_DIR)}
"""),
        md("Thử vài câu test: transcript gốc (REF) và kết quả của model fine-tune (HYP)."),
        code("""
import json, random, torch
import soundfile as sf
from qwen_asr import Qwen3ASRModel
dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
asr = Qwen3ASRModel.from_pretrained(f"{EXP_DIR}/final", dtype=dtype, device_map="cuda:0")
rows = [json.loads(l) for l in open(f"{WORK}/data/asr/test.jsonl")]
for r in random.Random(1).sample(rows, 5):
    hyp = asr.transcribe(audio=sf.read(r["audio"], dtype="float32"), language="Vietnamese")[0].text
    print("REF:", r["text"].split("<asr_text>", 1)[1]); print("HYP:", hyp); print()
"""),
        md("## 6b. Đo trên dữ liệu công khai\n"
           "Tập test không dùng khi train. Tiếng Việt: VIVOS, Common Voice 17, FLEURS vi. Việt chen Anh: "
           "ViEn-CS-Speech. Tiếng Anh (ép `English`): LibriSpeech test-clean, FLEURS en. Tải ~7.5 GB, đổi audio "
           "sang wav 16 kHz. Kết quả: `EXP_DIR/eval_public/<tên>/`. Chạy lại ô thì bỏ qua tập đã đo."),
        code("""
%cd {WORK}
!python scripts/prep_public.py --sets {" ".join(PUBLIC_SETS)} --out data/public
for s in PUBLIC_SETS:
    if os.path.exists(f"{EXP_DIR}/eval_public/{s}/summary.json"):
        print(s, ": đã đo"); continue
    !{PUBLIC_CMD(EXP_DIR, s)}
"""),
        md("## 7. Push lên Hugging Face (tuỳ chọn)\n"
           "Đổi trọng số sang bf16, kèm model card có bảng WER ở mục 6 và 6b."),
        code("""
import glob, os
%cd {WORK}
if PUSH_TO_HF:
    pub = " ".join(f"{os.path.basename(os.path.dirname(f))}={f}"
                   for f in sorted(glob.glob(f"{EXP_DIR}/eval_public/*/summary.json")))
    cmd = (f"python scripts/push_to_hub.py {EXP_DIR}/final {HF_MODEL_REPO} --base {BASE_MODEL} "
           f"--summary {EXP_DIR}/eval/summary.json" + (f" --public {pub}" if pub else ""))
    !{cmd}
else:
    print("PUSH_TO_HF = False: bỏ qua")
"""),
    ]
    return out


def demo_cells() -> list[dict]:
    return [
        md(f"""
# Chạy thử Qwen3-ASR-0.6B tiếng Việt chen tiếng Anh

Model [`{HF_MODEL_REPO}`](https://huggingface.co/{HF_MODEL_REPO}): [`{BASE_MODEL}`](https://huggingface.co/{BASE_MODEL})
fine-tune cho tiếng Việt có chen từ tiếng Anh (GPU, deadline, fine-tuning...). Runtime → Change runtime type → **T4**
(bản miễn phí là đủ), rồi chạy các ô từ trên xuống. Không cần token Hugging Face.

1. Cài `qwen-asr` và nạp model (~1.5 GB).
2. Tải file audio của bạn lên và nhận dạng.
3. Giao diện web (Gradio): tải file lên hoặc ghi âm từ micro, so sánh với model gốc.

*Notebook này được sinh bởi `build_colab_notebook.py` của repo `qwen3-asr-vi`, đừng sửa code trực tiếp ở đây.*
"""),
        md("## 1. Cài đặt và nạp model\n"
           "`qwen-asr` ghim `transformers==4.57.6`, bản này cần `huggingface_hub<1`. Nếu pip báo cần restart thì "
           "Runtime → Restart session rồi chạy tiếp từ ô `%%writefile`."),
        code('!pip -q install -U qwen-asr "huggingface_hub<1"\n!nvidia-smi --query-gpu=name,memory.total --format=csv'),
        code("%%writefile /content/demo.py\n" + (ROOT / "scripts/demo.py").read_text(encoding="utf-8")),
        code(f"""
import sys
sys.path.insert(0, "/content")
from demo import load, transcribe
MODEL = "{HF_MODEL_REPO}"
asr = load(MODEL)
"""),
        md("## 2. Nhận dạng file của bạn\n"
           "wav, mp3, flac, m4a... bất kỳ tần số lấy mẫu nào; nên dưới 30 giây mỗi file (model train trên câu 0.5-30 s). "
           "`LANGUAGE = \"auto\"` để model tự nhận ngôn ngữ."),
        code("""
from google.colab import files
LANGUAGE = "Vietnamese"   # "Vietnamese", "English" hoặc "auto"
for name in files.upload():
    lang, text = transcribe(asr, name, LANGUAGE)
    print(f"{name} ({lang}): {text}")
"""),
        md("## 3. Giao diện web\n"
           "`COMPARE = True` nạp thêm model gốc để so sánh hai kết quả cạnh nhau. Ghi âm từ micro cần link "
           "`*.gradio.live` (`share=True`) mở trong trình duyệt."),
        code(f"""
from demo import gradio_app
COMPARE = False
models = {{MODEL: asr}}
if COMPARE:
    models["{BASE_MODEL}"] = load("{BASE_MODEL}")
gradio_app(models, share=True)
"""),
    ]


def write(name: str, cells_: list[dict], gpu: str) -> None:
    nb = {"cells": cells_, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": gpu},
                                        "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                        "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    path = ROOT / "notebooks" / name
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{path.relative_to(ROOT)}: {len(nb['cells'])} ô")


def main() -> None:
    write("colab_finetune.ipynb", cells(), "L4")
    write("colab_demo.ipynb", demo_cells(), "T4")


if __name__ == "__main__":
    main()
