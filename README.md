# qwen3-asr-vi

[![Demo trên Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hoannh2004/qwen3-asr-vi/blob/main/notebooks/colab_demo.ipynb)
[![Model trên Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Qwen3--ASR--0.6B--vi--en--cs-yellow)](https://huggingface.co/hoannh2004/Qwen3-ASR-0.6B-vi-en-cs-hn04)
[![CI](https://github.com/hoannh2004/qwen3-asr-vi/actions/workflows/ci.yml/badge.svg)](https://github.com/hoannh2004/qwen3-asr-vi/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

Fine-tune [Qwen/Qwen3-ASR-0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) cho tiếng Việt có chen tiếng Anh
(code-switching), trên Colab, dùng dữ liệu của [campplus-vi-spk](https://github.com/hoannh2004/campplus-vi-spk).
Model kết quả: [hoannh2004/Qwen3-ASR-0.6B-vi-en-cs-hn04](https://huggingface.co/hoannh2004/Qwen3-ASR-0.6B-vi-en-cs-hn04)
(hiện là bản [v3](#v3-bỏ-vlsp-2020), đẩy lên 2026-12-10; bản v1 vẫn ở commit `6c57647` của repo HF).

| | Link |
|---|---|
| Chạy thử model (Colab, GPU T4 miễn phí) | [notebooks/colab_demo.ipynb](https://colab.research.google.com/github/hoannh2004/qwen3-asr-vi/blob/main/notebooks/colab_demo.ipynb) |
| Model trên Hugging Face | [hoannh2004/Qwen3-ASR-0.6B-vi-en-cs-hn04](https://huggingface.co/hoannh2004/Qwen3-ASR-0.6B-vi-en-cs-hn04) |
| Fine-tune (Colab, L4/A100) | [notebooks/colab_finetune.ipynb](https://colab.research.google.com/github/hoannh2004/qwen3-asr-vi/blob/main/notebooks/colab_finetune.ipynb) |

Không train trên máy local cá nhân: máy local chỉ dùng để sinh file transcript. Train/đánh giá chạy trên máy có GPU
NVIDIA: Colab (notebook hoặc SSH), Kaggle, máy chủ GPU hoặc Docker (xem [Môi trường chạy](#môi-trường-chạy)).

## Dùng model

Model (bản v3) hợp với tiếng Việt có chen từ tiếng Anh: tên sản phẩm, thuật ngữ công việc/kỹ thuật. So với model gốc,
lỗi trên từ tiếng Anh (CS-WER) giảm từ 46.1% xuống 34.0% trên ViEn-CS (ghi âm thật từ web) và từ 49.3% xuống 23.3% trên
tập test họp (WER 10.68% → 6.56%). Với tiếng Việt chung (VIVOS, Common Voice, FLEURS) và tiếng Anh, WER ngang model gốc
(chênh nhiều nhất ~1 điểm). Bảng đầy đủ: [v3](#v3-bỏ-vlsp-2020).

### Demo trên Colab

Mở [notebook demo](https://colab.research.google.com/github/hoannh2004/qwen3-asr-vi/blob/main/notebooks/colab_demo.ipynb),
chọn Runtime → Change runtime type → **T4** rồi chạy các ô từ trên xuống. Không cần token Hugging Face. Notebook:

1. cài `qwen-asr`, nạp model (~1.5 GB);
2. tải file audio của bạn lên (wav, mp3, flac, m4a...) và in transcript;
3. mở giao diện web Gradio (link `*.gradio.live`): tải file lên hoặc ghi âm từ micro, `COMPARE = True` để xem kết
   quả của model gốc bên cạnh.

### Python

```bash
pip install -U qwen-asr "huggingface_hub<1"   # qwen-asr ghim transformers 4.57.6, bản này cần huggingface_hub < 1
```

```python
import torch
from qwen_asr import Qwen3ASRModel

asr = Qwen3ASRModel.from_pretrained("hoannh2004/Qwen3-ASR-0.6B-vi-en-cs-hn04",
                                    dtype=torch.bfloat16, device_map="cuda:0")   # T4: torch.float16
result = asr.transcribe(audio="audio.wav", language="Vietnamese")
print(result[0].text)
```

Truyền `language="Vietnamese"` như lúc train (`"English"` cho audio tiếng Anh, `None` để model tự nhận ngôn ngữ).
Audio 16 kHz mono; tần số khác được `qwen_asr` tự đổi. Model train trên câu 0.5-30 s: audio dài hơn nên cắt nhỏ.
Chạy được trên CPU (`device_map="cpu"`, `dtype=torch.float32`) nhưng chậm.

### Dòng lệnh và giao diện web

[`scripts/demo.py`](scripts/demo.py) dùng được ở mọi máy có `qwen-asr` (GPU nếu có, không thì CPU):

```bash
python scripts/demo.py audio1.wav audio2.mp3             # in transcript từng file
python scripts/demo.py audio.wav --language auto --compare   # tự nhận ngôn ngữ, so sánh với model gốc
python scripts/demo.py --gradio                         # giao diện web ở http://127.0.0.1:7860
python scripts/demo.py --gradio --share                 # thêm link công khai tạm thời (*.gradio.live)
python scripts/demo.py audio.wav --model exp/qwen3_asr_vi_v3/final   # checkpoint của bạn
```

Giới hạn số token sinh theo độ dài audio (10 token/giây + 16) như lúc đánh giá, để chặn vòng lặp.

## Dữ liệu

Cùng bộ dữ liệu với CAM++: 55,629 lượt nói (~58 giờ) của 600 giọng, cắt từ hội thoại họp mô phỏng. Text có nhiều thuật ngữ tiếng Anh (GPU, deadline, fine-tuning, runtime...), hợp với mục tiêu vi-en code-switching.

- Audio: `vi_spk_data_flac.tar` trong dataset private `hoannh2004/vi-spk-data` (đã có sẵn, notebook CAM++ cũng dùng).
- Transcript: dataset trên HF **chưa có** text. `scripts/build_transcripts.py` lấy cột `text` trong các
  `labels.jsonl` gốc (`../omnivoice_tts_vi_kaggle/*/data_mock/`), khớp với từng câu qua inode của hardlink
  (khớp đủ 55,629/55,629 câu), ghi ra `data/transcripts.tsv`.

Split giữ đúng như khi train CAM++ (theo speaker, seed 1234):

| Split | Speaker | Câu | Giờ |
|---|---:|---:|---:|
| train | 450 | 37,365 (đã bỏ 5,044 câu trùng text với val/test) | 42.0 |
| val | 50 | 3,901 | 4.3 |
| test | 100 | 9,317 | 9.7 |

Speaker val/test không có trong train, nhưng các cuộc họp dùng chung nên ~13% câu test trùng nguyên văn một câu
trong train. `make_jsonl.py` mặc định bỏ các câu train đó (`--keep-overlap` để giữ), và `evaluate_wer.py` in thêm
WER trên tập câu có text chưa thấy khi train.

Ngoài tập test trên, `prep_public.py` tải 6 tập test công khai (mục 6b của notebook): tiếng Việt (VIVOS,
Common Voice 17, FLEURS vi), Việt chen Anh (ViEn-CS-Speech, cắt thành đoạn 15-30 s theo mốc phụ đề) và tiếng Anh
(LibriSpeech test-clean, FLEURS en; ép ngôn ngữ `English`).

## Các bước

1. **Local** (một lần): sinh transcript và đưa lên dataset private.

   ```bash
   python scripts/build_transcripts.py ../omnivoice_tts_vi_kaggle/v6_374759308 \
       ../omnivoice_tts_vi_kaggle/v7_375991050 ../omnivoice_tts_vi_kaggle/v10_377873796 \
       --data-dir ../campplus-vi-spk/data --out data/transcripts.tsv
   ```

   ```bash
   huggingface-cli upload hoannh2004/vi-spk-data data/transcripts.tsv asr/transcripts.tsv --repo-type dataset
   ```

   Không muốn đưa lên HF thì chép `data/transcripts.tsv` lên Drive và đặt `TRANSCRIPTS` trong notebook là đường dẫn đó.

2. **Colab**: mở [`notebooks/colab_finetune.ipynb`](https://colab.research.google.com/github/hoannh2004/qwen3-asr-vi/blob/main/notebooks/colab_finetune.ipynb)
   trên Colab. Chọn GPU **L4** hoặc **A100**
   (T4 cũng chạy được), thêm secret `HF` (token đọc dataset private, quyền ghi nếu push). Nên chạy một lần với
   `QUICK_TEST = True` (200 câu, 30 bước) để kiểm tra pipeline, rồi đặt lại `False` để train thật.

| GPU | Precision | Batch × grad acc | Optimizer |
|---|---|---|---|
| T4 16 GB | fp16 autocast, trọng số fp32 | 4 × 16 | Adam 8-bit |
| L4 24 GB | bf16 | 8 × 8 | Adam 8-bit |
| A100 40/80 GB | bf16 | 16 × 4 / 32 × 2 | AdamW fused |

Checkpoint lưu ở `EXP_DIR` trên Drive (`USE_DRIVE = True`), mỗi `EVAL_STEPS` bước, giữ 2 cái (luôn có cái eval_loss
tốt nhất); mỗi checkpoint vài GB nên Drive cần trống ~10 GB. Colab ngắt thì chạy lại notebook: mục 5 tự train tiếp
từ checkpoint mới nhất. `MAX_HOURS` cho phép dừng êm trước khi phiên Colab hết giờ.

### Chạy qua SSH (tuỳ chọn, Colab trả phí)

Để train/đánh giá từ máy mình mà không giữ ô notebook mở: chạy ô **SSH** trong notebook (khoá công khai của máy mình
trong `SSH_PUBKEY`; ô dựng một sshd riêng ở `127.0.0.1:2200`, chỉ đăng nhập bằng khoá, và một tunnel Cloudflare
tạm thời), rồi ở máy mình (cần `cloudflared`):

```
Host colab
    HostName <host ô SSH in ra>.trycloudflare.com
    User root
    IdentityFile ~/.ssh/colab_ed25519
    ProxyCommand cloudflared access ssh --hostname %h
```

```bash
ssh colab 'mkdir -p /content/qwen3-asr-vi/scripts'
scp requirements.txt colab:/content/qwen3-asr-vi/
scp scripts/*.py scripts/*.sh colab:/content/qwen3-asr-vi/scripts/
```

```bash
ssh colab 'cd /content/qwen3-asr-vi && RUN=v3 nohup setsid bash scripts/run_pipeline.sh >/dev/null 2>&1 </dev/null &'
```

`run_pipeline.sh` chạy cài đặt → dữ liệu → train → đánh giá (bỏ qua bước đã xong), log ở
`MyDrive/qwen3_asr_vi_<RUN>/pipeline.log`. Vẫn phải mount Drive và đổi loại GPU trên giao diện Colab; đổi GPU là máy
mới nên phải chạy lại ô SSH (host đổi). Token HF đặt ở `/root/.cache/huggingface/token` của runtime.

## Môi trường chạy

Mọi môi trường dùng chung `scripts/run_pipeline.sh` (trừ notebook Colab, nhúng code bằng `%%writefile`). Script tự
chọn nơi lưu kết quả và chọn batch theo VRAM; bước nào xong rồi thì bỏ qua, nên chạy lại sau khi máy ngắt sẽ train tiếp
từ checkpoint mới nhất.

| Môi trường | Cách chạy | Kết quả (`EXP`) |
|---|---|---|
| Colab, notebook | chạy các ô từ trên xuống (mục [Các bước](#các-bước)) | `MyDrive/qwen3_asr_vi_<RUN>` |
| Colab, SSH | ô SSH + `run_pipeline.sh` (mục [Chạy qua SSH](#chạy-qua-ssh-tuỳ-chọn-colab-trả-phí)) | `MyDrive/qwen3_asr_vi_<RUN>` |
| Kaggle (GPU, bật Internet) | clone repo vào `/tmp`, `HF_TOKEN` từ Kaggle Secrets, `!bash scripts/run_pipeline.sh` | `/kaggle/working/qwen3_asr_vi_<RUN>` |
| Máy chủ GPU | `pip install torch` rồi `RUN=v3 bash scripts/run_pipeline.sh` | `exp/qwen3_asr_vi_<RUN>` |
| Docker | `HF_TOKEN=... RUN=v3 docker compose up --build` | `./exp/qwen3_asr_vi_<RUN>` |

Biến môi trường của `run_pipeline.sh`: `RUN` (tên lần train), `EXP_ROOT`/`EXP` (nơi lưu), `STEPS` (chọn bước, mặc
định `install data mix train eval`), `INSTALL=0` (bỏ pip install), `V1_MODEL`, `EVAL_LIMIT`. Token HF lấy từ
`HF_TOKEN` hoặc `~/.cache/huggingface/token`.

Kaggle chỉ giữ 20 GB trong `/kaggle/working` và phiên GPU có giới hạn giờ: để dữ liệu (~15-20 GB) ở `/tmp` (repo clone
vào đó), chỉ checkpoint/kết quả ở `/kaggle/working`; mỗi checkpoint vài GB, script giữ 2 cái gần nhất.

### Docker

Image dựa trên `pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime`, cài sẵn `requirements.txt` và `ffmpeg`. Cần
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/).

```bash
HF_TOKEN=hf_xxx RUN=v3 docker compose up --build
```

```bash
docker run --rm --gpus all qwen3-asr-vi python scripts/evaluate_wer.py --help
```

`./data` (dữ liệu, ~15-20 GB sau khi tải đủ) và `./exp` (checkpoint, kết quả) gắn vào container; cache model/dataset
của Hugging Face nằm trong volume `hf-cache`. Chỉ chạy vài bước: `STEPS="data mix" docker compose up`.

### Kiểm tra (CI)

GitHub Actions ([.github/workflows/ci.yml](.github/workflows/ci.yml)) chạy ở mỗi push/PR, không cần GPU:

- `pytest` (VI-WER/CS-WER, chuẩn hoá text) và `ruff` trên Python 3.10-3.13 (Ubuntu), Python 3.12 (macOS, Windows)
- notebook khớp với `scripts/` (`build_colab_notebook.py` không sinh thay đổi), `shellcheck`
- build image Docker và thử import trong image

Chạy trên máy mình:

```bash
pip install -r requirements-dev.txt && pytest -q
```

## Chạy thử (QUICK_TEST, L4, 2026-12-05)

200 câu train, 30 bước (~4 phút): eval_loss 1.14 (model gốc) → 0.25; WER trên 100 câu test 9.80% → 6.71%
(CER 6.44% → 4.50%). Model gốc viết thường, không dấu câu; sau fine-tune có dấu câu và chữ hoa như transcript.
Tốc độ ~7.3 s/bước (64 câu) trên L4, nên 2 epoch đầy đủ (~1,170 bước) mất khoảng 2.5 giờ.

Hai lỗi của script fine-tune gốc của Qwen đã sửa trong `train_sft.py`:
- Processor của Qwen3-ASR đệm bên **trái**, nên che nhãn theo vị trí từ 0 làm loss tính cả phần prompt/audio
  (eval_loss 4.4 thay vì 0.25). Giờ nhãn là n token thật cuối cùng của mỗi câu.
- `forward(**kwargs)` khiến Trainer không chia loss cho `grad_acc` (loss log ra bị nhân 8).

## Train thật (L4, 2026-12-05)

2 epoch, 1,168 bước, batch 8 × 8, lr 2e-5, ~2 giờ 48 phút. eval_loss trên val: 0.115 (bước 500) → 0.098 (bước 1000,
checkpoint tốt nhất, được giữ làm `final`). Đánh giá trên 2,000 câu test ngẫu nhiên (seed 0):

| Model | WER | CER |
|---|---:|---:|
| Qwen/Qwen3-ASR-0.6B | 12.83 | 8.32 |
| fine-tune (v1) | **4.99** | **3.75** |

Vì `make_jsonl.py` đã bỏ các câu train trùng text với test, toàn bộ câu test đều là text chưa thấy khi train
(cột "unseen" bằng cột chính).

Trên 6 tập công khai (mục 6b) thì v1 **kém hơn** model gốc ở mọi tập (WER %, cách chuẩn hoá cũ: chưa đổi chữ số):

| Model | VIVOS (760) | CV17 vi (1,274) | FLEURS vi (857) | ViEn-CS (610) | LibriSpeech clean (2,620) | FLEURS en (647) |
|---|---:|---:|---:|---:|---:|---:|
| Qwen/Qwen3-ASR-0.6B | 10.22 | 16.02 | 9.15 | 15.06 | 2.29 | 4.98 |
| fine-tune (v1) | 22.71 | 23.85 | 25.41 | 20.08 | 3.18 | 7.27 |

Phân tích từng câu VIVOS: phần lớn câu bằng hoặc tốt hơn model gốc, nhưng một số câu model **bịa thêm câu kiểu hội
thoại họp** ("em sẽ kiểm tra…", "mảng quảng cáo…") hoặc lặp vô hạn, kéo WER lên (504 lỗi chèn từ). Model đã quá
khớp với miền họp: chỉ một kiểu văn bản, audio sạch không có khoảng lặng/tạp âm. Ngoài ra số được viết bằng chữ số
("9 18" thay cho "chín mươi tám") như transcript train, trong khi VIVOS viết bằng chữ. Hướng sửa cho v2: trộn dữ liệu
công khai (tiếng Việt và một phần tiếng Anh) vào train, thêm tạp âm/khoảng lặng, lr thấp hơn hoặc ít bước hơn.

## v2: trộn dữ liệu công khai

- **Dữ liệu** (`prep_train_mix.py`, mục 3b): mỗi epoch lấy ~48 giờ theo `MIX`: họp 14 giờ + 3 giờ đoạn ghép 2-5 lượt
  nói liền nhau (12-28 s), VIVOS 6, Common Voice 2, FLEURS vi 5, VLSP 2020 (4 phần, ~12 giờ) 8, ViEn-CS (chỉ phần ghi
  âm thật) 4, FLEURS en 5, câu chỉ có tạp âm/khoảng lặng 0.6 (nhãn rỗng `language None`). Không dùng tập test nào
  của mục 6b.
- **Tăng cường audio** (`augment.py`): khoảng lặng có nền nhiễu ở hai đầu, nhiễu màu / tiếng nói lẫn (SNR 5-30 dB),
  vang, tốc độ 0.9/1.1, băng thông điện thoại, âm lượng. Không làm câu dài quá 30 s.
- **Train**: 3 epoch, lr 1e-5, cosine, chỉ train phần LLM (audio encoder đóng băng). Mỗi 250 bước đo WER khi sinh văn
  bản thật trên 4 tập dev (họp, CV dev, FLEURS vi/en dev, 250 câu mỗi tập; bước 0 là model gốc), giữ checkpoint có
  WER trung bình thấp nhất.
- **WER**: từ v2 đổi số viết bằng chữ số sang chữ trước khi tính (num2words), để "98" và "chín mươi tám" khớp nhau;
  cột `wer_raw` là cách tính cũ. Số token sinh tối đa theo độ dài audio (10 token/giây + 16) để chặn vòng lặp.
- **VI-WER / CS-WER** (`cs_metrics.py`, tính cho mọi tập tiếng Việt): mỗi từ trong ref là tiếng Việt nếu là âm tiết
  tiếng Việt hợp lệ (phụ âm đầu + vần + phụ âm cuối, sau khi bỏ dấu), còn lại là tiếng Anh chen vào ("deadline",
  "gpu", "nvidia"...). Căn ref/hyp như WER thường; lỗi thay thế/xoá tính cho ngôn ngữ của từ trong ref, lỗi chèn tính
  cho ngôn ngữ của từ được chèn. VI-WER = lỗi trên từ Việt / số từ Việt, CS-WER = lỗi trên từ Anh / số từ Anh.
  Hạn chế: từ Anh có dạng giống âm tiết Việt ("an", "ban", "chat") bị tính là Việt; chữ cái đơn ("x", "s") và vài
  địa danh ("Lắk") bị tính là Anh. Ví dụ trên ViEn-CS (2,302 từ Anh): model gốc VI-WER 10.34, CS-WER 46.18; v1
  17.31 / 46.00. Lỗi từ Anh chủ yếu là tên riêng/sản phẩm viết theo phiên âm (nvidia → envidia, gas → ga).

Chạy thử 30 bước (2026-12-05, 100 câu mỗi tập, chỉ trộn họp + Common Voice + tạp âm) cho thấy hai điều:
- Chỉ sau 15 bước với lr rất nhỏ, WER test họp giảm (10.55 → 8.22) nhưng VIVOS và CV tăng (8.92 → 12.62,
  14.03 → 17.50). Trên VIVOS model gốc viết thường không dấu câu, model fine-tune chuyển sang viết hoa có dấu câu
  như transcript họp ở 92/100 câu, và gần như toàn bộ lỗi tăng thêm nằm ở các câu này. Vì vậy v2 giảm tỷ lệ dữ liệu
  họp (46% → 36%) và trộn VIVOS/VLSP (viết thường) cùng CV/FLEURS (viết hoa).
- Đóng băng audio encoder tốt hơn một chút trên cả ba tập (họp 7.75, VIVOS 12.33, CV 17.08), tốn ít VRAM hơn
  (15.7 so với 19.0 GB với batch 8), nên v2 dùng `AUDIO_LR = 0`.

### Kết quả v2 (L4, 2026-12-05)

1,410 bước (3 epoch, 469 bước/epoch, ~1 giờ 30 phút, đỉnh VRAM 16.2 GB). WER trung bình trên dev: 8.93 (model gốc,
bước 0) → 8.43 / 8.22 / 8.30 / **8.19** (bước 1000, được chọn) / 8.21. Đánh giá (WER %, chuẩn hoá mới có đổi số):

| Tập | Model gốc | v1 | v2 |
|---|---:|---:|---:|
| Họp (2,000 câu): WER | 10.68 | **4.17** | 6.51 |
| Họp: VI-WER | 9.45 | **3.94** | 5.98 |
| Họp: CS-WER (947 từ Anh) | 49.31 | **11.51** | 23.23 |
| VIVOS (760) | 10.22 | 18.52 | **10.01** |
| CV17 vi (1,274) | 15.98 | 23.67 | **15.19** |
| FLEURS vi (857) | **8.50** | 22.38 | 9.69 |
| ViEn-CS (610): WER | **12.18** | 18.10 | 18.30 |
| ViEn-CS: VI-WER | **10.34** | 16.61 | 14.25 |
| ViEn-CS: CS-WER (2,302 từ Anh) | 46.18 | **45.70** | 93.57 |
| LibriSpeech clean (2,620) | **2.29** | 2.87 | 2.46 |
| FLEURS en (647) | 4.59 | 5.97 | **4.34** |

v2 không còn tụt mạnh như v1 trên tiếng Việt chung (VIVOS, CV tốt hơn model gốc), nhưng **CS-WER trên ViEn-CS tăng
gấp đôi**: v2 phiên âm từ tiếng Anh sang âm tiết Việt (google → "gô", oppo → "ôpô", gas → "ga", carbon → "bôn").
Nguyên nhân: transcript VLSP 2020 viết từ nước ngoài theo phiên âm ("vi đê ô", "diu túp", "phây búc",
"rô đi gô đu téc tê"), và VLSP chiếm 8/48 giờ mỗi epoch. Ngoài ra vẫn còn vài câu lặp kiểu hội thoại họp trên audio
dài ("em có một cái ý tưởng hay là…" lặp lại). Chưa đẩy v2 lên HF.

Ngoài ra `train_sft.py` chỉ tính logits ở phần nhãn cuối chuỗi (không tính cho phần audio/prompt), tránh thiếu VRAM
với batch audio dài, và chạy batch dài nhất ở bước đầu tiên để lỗi thiếu VRAM (nếu có) hiện ngay.

## v3: bỏ VLSP 2020

**Đang là bản trên Hugging Face** (đẩy lên 2026-12-10, thay v1; v1 vẫn ở commit `6c57647` của repo HF).

- **Dữ liệu**: như v2 nhưng bỏ hẳn VLSP 2020 (transcript phiên âm từ tiếng Anh, nguyên nhân CS-WER của v2 tăng gấp
  đôi), bù bằng nguồn giữ nguyên chính tả tiếng Anh. Mỗi epoch ~45 giờ theo `MIX`: họp 14 + đoạn ghép 3, VIVOS 7,
  Common Voice 2, FLEURS vi 7, ViEn-CS (phần ghi âm thật) 6.5, FLEURS en 5, tạp âm/khoảng lặng 0.6.
- **Train**: 3 epoch, lr 1e-5, audio encoder đóng băng, 1,377 bước. WER trung bình trên 4 tập dev: 8.93 (model gốc,
  bước 0) → **7.89** ở bước 750 (được chọn làm `final`).

Đánh giá (WER %, chuẩn hoá có đổi số; test họp đo 2026-12-08, tập công khai đo lại cho model gốc, v1, v3 trên T4 ngày
2026-12-10; cột v2 lấy từ [Kết quả v2](#kết-quả-v2-l4-2026-12-05)):

| Tập | Model gốc | v1 | v2 | v3 |
|---|---:|---:|---:|---:|
| Họp (2,000 câu): WER | 10.68 | **4.17** | 6.51 | 6.56 |
| Họp: VI-WER | 9.45 | **3.94** | 5.98 | 6.03 |
| Họp: CS-WER (947 từ Anh) | 49.31 | **11.51** | 23.23 | 23.34 |
| VIVOS (760) | 10.35 | 18.19 | 10.01 | **9.98** |
| CV17 vi (1,274) | 16.06 | 23.86 | **15.19** | 15.77 |
| FLEURS vi (857) | **8.45** | 23.12 | 9.69 | 9.49 |
| ViEn-CS (610): WER | **12.07** | 17.40 | 18.30 | 12.83 |
| ViEn-CS: VI-WER | **10.23** | 15.81 | 14.25 | 11.69 |
| ViEn-CS: CS-WER (2,302 từ Anh) | 46.13 | 46.87 | 93.57 | **33.97** |
| LibriSpeech clean (2,620) | **2.30** | 2.87 | 2.46 | 2.52 |
| FLEURS en (647) | 4.49 | 5.88 | 4.34 | **4.30** |

- Bỏ VLSP sửa được lỗi của v2: CS-WER trên ViEn-CS từ 93.57 xuống **33.97**, thấp nhất trong mọi bản và thấp hơn model
  gốc 26%.
- Tiếng Việt chung và tiếng Anh: ngang model gốc (VIVOS, CV, FLEURS en tốt hơn chút; FLEURS vi, ViEn-CS VI-WER,
  LibriSpeech kém hơn chút), không còn tụt mạnh như v1.
- Trên miền họp, v3 kém v1 (v1 chỉ học dữ liệu họp) nhưng vẫn giảm WER 39% và CS-WER 53% so với model gốc.

## Cấu trúc

```
qwen3-asr-vi/
├── build_colab_notebook.py     # sinh 2 notebook Colab, nhúng code scripts/ bằng %%writefile
├── notebooks/
│   ├── colab_demo.ipynb        # chạy thử model: tải file lên, ghi âm, Gradio
│   └── colab_finetune.ipynb    # train + đánh giá + push
├── requirements.txt            # dùng chung Colab/Kaggle/máy chủ/Docker
├── requirements-dev.txt        # test, lint (không cần GPU)
├── Dockerfile, docker-compose.yml, .dockerignore
├── .github/workflows/ci.yml    # test nhiều phiên bản Python/hệ điều hành, notebook, shellcheck, build Docker
├── tests/                      # pytest: cs_metrics, chuẩn hoá text
├── LICENSE                     # Apache-2.0
├── data/                       # KHÔNG commit: transcripts.tsv
└── scripts/
    ├── build_transcripts.py    # (local) labels.jsonl gốc -> data/transcripts.tsv
    ├── make_jsonl.py           # transcripts + audio -> train/val/test.jsonl ("language Vietnamese<asr_text>...")
    ├── train_sft.py            # SFT dựa trên finetuning/qwen3_asr_sft.py của Qwen: trộn nguồn, chọn checkpoint theo WER dev
    ├── augment.py              # tăng cường audio khi train (khoảng lặng, tạp âm, vang, tốc độ...)
    ├── prep_train_mix.py       # dữ liệu công khai để trộn vào train + tập dev -> data/mix/<tên>/
    ├── evaluate_wer.py         # WER/CER (+ VI-WER, CS-WER) của nhiều model trên test (+ tập câu chưa thấy khi train)
    ├── cs_metrics.py           # tách lỗi theo ngôn ngữ: VI-WER (từ Việt), CS-WER (từ Anh chen vào)
    ├── run_pipeline.sh         # cả pipeline (dữ liệu -> train -> đánh giá) trên Colab/Kaggle/máy chủ/Docker
    ├── prep_public.py          # 6 tập test công khai (vi / vi-en / en) -> data/public/<tên>/test.jsonl
    ├── push_to_hub.py          # đổi sang bf16, viết model card, push lên HF
    └── demo.py                 # nhận dạng file audio (dòng lệnh) hoặc giao diện web Gradio
```

Sửa code trong `scripts/` thì chạy lại `python build_colab_notebook.py` để cập nhật hai notebook.

## Định dạng huấn luyện

Mỗi câu là một lượt chat của Qwen3-ASR: system rỗng, user chứa audio, assistant trả lời
`language Vietnamese<asr_text><transcript>`. Loss chỉ tính trên phần trả lời. Text giữ nguyên chữ hoa, dấu câu và
số như transcript gốc; WER/CER được tính sau khi chuẩn hoá (chữ thường, bỏ dấu câu). Khi dùng model, truyền
`language="Vietnamese"` cho `transcribe(...)` giống lúc train.

## Giấy phép

Code: [Apache-2.0](LICENSE). `scripts/train_sft.py` dựa trên `finetuning/qwen3_asr_sft.py` của
[Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR) (Apache-2.0); model gốc `Qwen/Qwen3-ASR-0.6B` cũng Apache-2.0.

Dữ liệu không nằm trong repo và có giấy phép riêng: bộ dữ liệu họp `hoannh2004/vi-spk-data` là dữ liệu giọng nói cá
nhân, private, không phân phối lại; VIVOS (CC BY-NC-SA 4.0), Common Voice 17 (CC0), FLEURS (CC BY 4.0),
ViEn-CS-Speech (CC BY-NC 4.0), LibriSpeech (CC BY 4.0). Model train có dùng ViEn-CS và VIVOS (giấy phép phi thương
mại): cân nhắc điều này trước khi dùng model cho mục đích thương mại.
