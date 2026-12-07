#!/usr/bin/env bash
# Cả pipeline trên một máy có GPU NVIDIA: cài đặt -> dữ liệu họp -> dữ liệu trộn -> train -> đánh giá test họp + 6 tập
# công khai. Mỗi bước bỏ qua nếu đã xong; chạy lại sau khi máy ngắt thì train tiếp từ checkpoint mới nhất trong EXP.
# Không push lên Hugging Face (xem push_to_hub.py).
#
# Chạy được trên Colab (qua SSH hoặc ô notebook), Kaggle, máy chủ GPU, Docker. Đường dẫn tự chọn theo môi trường,
# đổi bằng biến môi trường:
#   RUN=v3             tên lần train
#   WORK=...           thư mục repo (mặc định: thư mục cha của scripts/)
#   EXP_ROOT=...       nơi lưu checkpoint/kết quả: Drive trên Colab nếu đã mount, /kaggle/working trên Kaggle,
#                      còn lại $WORK/exp. EXP=$EXP_ROOT/qwen3_asr_vi_$RUN (đặt EXP để ghi đè)
#   STEPS="install data mix train eval"   chỉ chạy các bước này
#   INSTALL=0          bỏ bước pip install (Docker đã cài sẵn)
#   V1_MODEL=...       model thêm vào bảng so sánh (bỏ qua nếu không có)
#   EVAL_LIMIT=2000    số câu test họp
# Token HF (dataset private nhuyhoan2004/vi-spk-data): biến HF_TOKEN hoặc ~/.cache/huggingface/token.
#
#   RUN=v3 bash scripts/run_pipeline.sh                       # chạy, log ra màn hình và $EXP/pipeline.log
#   RUN=v3 nohup setsid bash scripts/run_pipeline.sh >/dev/null 2>&1 </dev/null &   # chạy nền (qua SSH)
set -euo pipefail

RUN=${RUN:-v3}
WORK=${WORK:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
if [ -z "${EXP_ROOT:-}" ]; then
    if   [ -d /content/drive/MyDrive ]; then EXP_ROOT=/content/drive/MyDrive
    elif [ -d /kaggle/working ];        then EXP_ROOT=/kaggle/working
    else                                     EXP_ROOT=$WORK/exp; fi
fi
EXP=${EXP:-$EXP_ROOT/qwen3_asr_vi_$RUN}
STEPS=${STEPS:-install data mix train eval}
[ "${INSTALL:-1}" = 0 ] && STEPS=${STEPS//install/}
BASE=${BASE_MODEL:-Qwen/Qwen3-ASR-0.6B}
V1=${V1_MODEL:-/content/drive/MyDrive/qwen3_asr_vi_exp/final}
DATA_REPO=${DATA_REPO:-nhuyhoan2004/vi-spk-data}
EVAL_LIMIT=${EVAL_LIMIT:-2000}
DL_DIR=${DL_DIR:-$WORK/dl}
# số giờ mỗi epoch (v3: không có VLSP 2020, transcript của nó phiên âm từ tiếng Anh)
MIX="data/asr/train.jsonl:14 data/mix/meeting_concat/train.jsonl:3 data/mix/vivos/train.jsonl:7
     data/mix/cv/train.jsonl:2 data/mix/fleurs/train.jsonl:7 data/mix/viencs/train.jsonl:6.5
     data/mix/fleurs_en/train.jsonl:5 data/mix/noise/train.jsonl:0.6"
DEV="meeting=data/asr/val.jsonl:Vietnamese cv=data/mix/cv/dev.jsonl:Vietnamese
     fleurs=data/mix/fleurs/dev.jsonl:Vietnamese fleurs_en=data/mix/fleurs_en/dev.jsonl:English"
PUBLIC="vivos cv fleurs viencs librispeech fleurs_en"

mkdir -p "$EXP"
exec > >(tee -a "$EXP/pipeline.log") 2>&1
cd "$WORK"
step() { echo "=== $(date '+%F %T') $*"; }
want() { [[ " $STEPS " == *" $1 "* ]]; }
step "RUN=$RUN EXP=$EXP STEPS=$STEPS"

if want install; then
    step install
    pip -q install -r requirements.txt
fi

if want data; then
    step "dữ liệu họp"
    dl() { python -c "from huggingface_hub import hf_hub_download as d; print(d('$DATA_REPO', '$1', repo_type='dataset', local_dir='$DL_DIR'))"; }
    if [ ! -d data/raw ]; then
        tar=$(dl vi_spk_data_flac.tar)
        mkdir -p data && tar -xf "$tar" -C data && rm -f "$tar"
    fi
    if [ ! -f data/asr/test.jsonl ]; then
        cp "$(dl asr/transcripts.tsv)" data/transcripts.tsv
        python scripts/make_jsonl.py --transcripts data/transcripts.tsv --raw-dir data/raw --out-dir data/asr
    fi
fi

if want mix; then
    step "dữ liệu trộn"
    python -u scripts/prep_train_mix.py --meeting data/asr/train.jsonl --out data/mix \
        --sets meeting_concat vivos cv fleurs viencs fleurs_en noise
fi

if want train; then
    step train
    mem=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
    if   [ "$mem" -gt 61000 ]; then BATCH=32; ACC=2;  OPTIM=adamw_torch_fused
    elif [ "$mem" -gt 30000 ]; then BATCH=16; ACC=4;  OPTIM=adamw_torch_fused
    elif [ "$mem" -gt 20000 ]; then BATCH=8;  ACC=8;  OPTIM=adamw_bnb_8bit
    else                             BATCH=4;  ACC=16; OPTIM=adamw_bnb_8bit; fi
    step "GPU ${mem} MiB -> batch $BATCH x $ACC, $OPTIM"
    if ! grep -q "\[done\]" "$EXP/train.log" 2>/dev/null; then
        # shellcheck disable=SC2086
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TQDM_MININTERVAL=60 python -u scripts/train_sft.py \
            --model_path "$BASE" --output_dir "$EXP" --train_mix $MIX --dev $DEV --dev_n 250 --augment 1 \
            --batch_size $BATCH --grad_acc $ACC --eval_batch_size $((BATCH * 2)) --lr 1e-5 --epochs 3 \
            --optim $OPTIM --grad_ckpt 0 --lora_r 0 --audio_lr 0 --num_workers 4 --eval_steps 250 --max_hours 0 \
            >> "$EXP/train.log" 2>&1
    fi
    grep -q "\[done\]" "$EXP/train.log" || { step "train dừng mà chưa xong: không đánh giá"; exit 1; }
fi

if want eval; then
    MODELS="$BASE $( [ -d "$V1" ] && echo "$V1" || true ) $EXP/final"
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    step "đánh giá test họp"
    # shellcheck disable=SC2086
    [ -f "$EXP/eval/summary.json" ] || python -u scripts/evaluate_wer.py --data data/asr/test.jsonl \
        --train-file data/asr/train.jsonl --models $MODELS --out-dir "$EXP/eval" --limit "$EVAL_LIMIT"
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
fi
