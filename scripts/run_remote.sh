#!/usr/bin/env bash
# Chạy cả pipeline trên runtime Colab qua SSH (ô SSH trong notebook), không cần giữ ô nào mở:
# cài đặt -> dữ liệu -> dữ liệu trộn -> train -> đánh giá test họp + 6 tập công khai. Mỗi bước bỏ qua nếu đã xong,
# nên chạy lại sau khi Colab ngắt sẽ train tiếp từ checkpoint trên Drive. Không push lên HF.
#
#   scp scripts/*.py scripts/run_remote.sh colab:/content/qwen3-asr-vi/scripts/
#   ssh colab 'cd /content/qwen3-asr-vi && RUN=v3 nohup setsid bash scripts/run_remote.sh >/dev/null 2>&1 &'
#   ssh colab 'tail -f /content/drive/MyDrive/qwen3_asr_vi_v3/pipeline.log'
#
# Cần: Drive đã mount (ô trong notebook), token HF ở /root/.cache/huggingface/token. Cấu hình giống ô "Cấu hình".
set -euo pipefail
RUN=${RUN:-v3}
WORK=/content/qwen3-asr-vi
EXP=/content/drive/MyDrive/qwen3_asr_vi_$RUN
BASE=Qwen/Qwen3-ASR-0.6B
V1=/content/drive/MyDrive/qwen3_asr_vi_exp/final
DATA_REPO=nhuyhoan2004/vi-spk-data
EVAL_LIMIT=2000
# số giờ mỗi epoch (v3: không có VLSP 2020, transcript của nó phiên âm từ tiếng Anh)
MIX="data/asr/train.jsonl:14 data/mix/meeting_concat/train.jsonl:3 data/mix/vivos/train.jsonl:7
     data/mix/cv/train.jsonl:2 data/mix/fleurs/train.jsonl:7 data/mix/viencs/train.jsonl:6.5
     data/mix/fleurs_en/train.jsonl:5 data/mix/noise/train.jsonl:0.6"
DEV="meeting=data/asr/val.jsonl:Vietnamese cv=data/mix/cv/dev.jsonl:Vietnamese
     fleurs=data/mix/fleurs/dev.jsonl:Vietnamese fleurs_en=data/mix/fleurs_en/dev.jsonl:English"
PUBLIC="vivos cv fleurs viencs librispeech fleurs_en"

[ -d /content/drive/MyDrive ] || { echo "chưa mount Drive"; exit 1; }
mkdir -p "$EXP"
exec >> "$EXP/pipeline.log" 2>&1
cd "$WORK"
step() { echo "=== $(date '+%F %T') $*"; }

step install
pip -q install -U qwen-asr "huggingface_hub<1" "datasets>=3" jiwer soundfile bitsandbytes num2words peft

step "dữ liệu họp"
dl() { python -c "from huggingface_hub import hf_hub_download as d; print(d('$DATA_REPO', '$1', repo_type='dataset', local_dir='/content/dl'))"; }
if [ ! -d data/raw ]; then
    tar=$(dl vi_spk_data_flac.tar)
    mkdir -p data && tar -xf "$tar" -C data && rm -f "$tar"
fi
if [ ! -f data/asr/test.jsonl ]; then
    cp "$(dl asr/transcripts.tsv)" data/transcripts.tsv
    python scripts/make_jsonl.py --transcripts data/transcripts.tsv --raw-dir data/raw --out-dir data/asr
fi

step "dữ liệu trộn"
python scripts/prep_train_mix.py --meeting data/asr/train.jsonl --out data/mix \
    --sets meeting_concat vivos cv fleurs viencs fleurs_en noise

step train
mem=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
if   [ "$mem" -gt 61000 ]; then BATCH=32; ACC=2; OPTIM=adamw_torch_fused
elif [ "$mem" -gt 30000 ]; then BATCH=16; ACC=4; OPTIM=adamw_torch_fused
elif [ "$mem" -gt 20000 ]; then BATCH=8;  ACC=8; OPTIM=adamw_bnb_8bit
else                             BATCH=4;  ACC=16; OPTIM=adamw_bnb_8bit; fi
if ! grep -q "\[done\]" "$EXP/train.log" 2>/dev/null; then
    # shellcheck disable=SC2086
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TQDM_MININTERVAL=60 python -u scripts/train_sft.py \
        --model_path $BASE --output_dir "$EXP" --train_mix $MIX --dev $DEV --dev_n 250 --augment 1 \
        --batch_size $BATCH --grad_acc $ACC --eval_batch_size $((BATCH * 2)) --lr 1e-5 --epochs 3 --optim $OPTIM \
        --grad_ckpt 0 --lora_r 0 --audio_lr 0 --num_workers 4 --eval_steps 250 --max_hours 0 >> "$EXP/train.log" 2>&1
fi
grep -q "\[done\]" "$EXP/train.log" || { step "train dừng mà chưa xong: không đánh giá"; exit 1; }

step "đánh giá test họp"
MODELS="$BASE $( [ -d "$V1" ] && echo "$V1" || true ) $EXP/final"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# shellcheck disable=SC2086
[ -f "$EXP/eval/summary.json" ] || python -u scripts/evaluate_wer.py --data data/asr/test.jsonl \
    --train-file data/asr/train.jsonl --models $MODELS --out-dir "$EXP/eval" --limit $EVAL_LIMIT

step "đánh giá tập công khai"
# shellcheck disable=SC2086
python -u scripts/prep_public.py --sets $PUBLIC --out data/public
for s in $PUBLIC; do
    case $s in librispeech|fleurs_en) lang=English ;; *) lang=Vietnamese ;; esac
    [ -f "$EXP/eval_public/$s/summary.json" ] && continue
    # shellcheck disable=SC2086
    python -u scripts/evaluate_wer.py --data "data/public/$s/test.jsonl" --language $lang --models $MODELS \
        --out-dir "$EXP/eval_public/$s"
done
step POST_DONE
