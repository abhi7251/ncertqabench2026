import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import torch
from unsloth import FastLanguageModel
from trl import SFTTrainer
from transformers import TrainingArguments
from datasets import load_dataset
import time
import os

# ============================================
# CONFIGURATION
# ============================================
MODEL_NAME     = "unsloth/Qwen2.5-3B-Instruct"
MAX_SEQ_LENGTH = 1024          # Increased — handles longer Hindi+context samples
LOAD_IN_4BIT   = True         # False = LoRA in bfloat16 (L4 has 24GB, can handle it)

# LoRA Configuration
LORA_R       = 32
LORA_ALPHA   = 64             # Rule of thumb: 2x LORA_R
LORA_DROPOUT = 0

# Training Configuration
BATCH_SIZE            = 4      # L4 24GB can handle 8 with 3B model
GRADIENT_ACCUMULATION = 8      # Effective batch = 8x4 = 32
LEARNING_RATE         = 2e-4
NUM_EPOCHS            = 2
WARMUP_RATIO          = 0.05
MAX_GRAD_NORM         = 1.0

# Paths
TRAIN_FILE = "training/sharegpt_train.jsonl"
VAL_FILE   = "training/sharegpt_val.jsonl"
OUTPUT_DIR = "./ncert_model"

# ============================================
# LOGGING HELPER
# ============================================
def log(msg, sep=False):
    if sep:
        print("=" * 60)
    print(msg)
    if sep:
        print("=" * 60)

# ============================================
# GPU INFO
# ============================================
log("\n🖥️  GPU INFO", sep=True)
if torch.cuda.is_available():
    gpu = torch.cuda.get_device_properties(0)
    log(f"   Device     : {gpu.name}")
    log(f"   VRAM       : {gpu.total_memory / 1024**3:.1f} GB")
    log(f"   BF16       : {torch.cuda.is_bf16_supported()}")
else:
    log("   ⚠️  No GPU detected!")
log("", sep=True)

# ============================================
# LOAD MODEL
# ============================================
log("📦 Loading model...")
t0 = time.time()

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name      = MODEL_NAME,
    max_seq_length  = MAX_SEQ_LENGTH,
    dtype           = torch.bfloat16,
    load_in_4bit    = LOAD_IN_4BIT,
    attn_implementation = "flash_attention_2",  # Faster on L4
)

log(f"   ✅ Model loaded in {time.time()-t0:.1f}s")

# ============================================
# CONFIGURE LoRA
# ============================================
log("\n🔧 Configuring LoRA...")

model = FastLanguageModel.get_peft_model(
    model,
    r             = LORA_R,
    lora_alpha    = LORA_ALPHA,
    lora_dropout  = LORA_DROPOUT,
    target_modules= [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    bias                    = "none",
    use_gradient_checkpointing = "unsloth",   # Saves ~30% VRAM
    random_state            = 42,
)

model.print_trainable_parameters()

# ============================================
# LOAD DATASET
# ============================================
log("\n📂 Loading dataset...")

dataset = load_dataset(
    "json",
    data_files={
        "train"     : TRAIN_FILE,
        "validation": VAL_FILE,
    }
)

log(f"   Train   : {len(dataset['train']):,} samples")
log(f"   Val     : {len(dataset['validation']):,} samples")

# ============================================
# FORMAT — ShareGPT → Qwen ChatML
# ============================================
def format_sharegpt(examples):
    texts = []
    for conversations in examples["conversations"]:
        text = ""
        for turn in conversations:
            role    = turn["from"]
            content = turn["value"]
            if role == "system":
                text += f"<|im_start|>system\n{content}<|im_end|>\n"
            elif role == "human":
                text += f"<|im_start|>user\n{content}<|im_end|>\n"
            elif role == "gpt":
                text += f"<|im_start|>assistant\n{content}<|im_end|>\n"
        texts.append(text)
    return {"text": texts}

log("\n🔄 Formatting dataset...")
dataset = dataset.map(
    format_sharegpt,
    batched        = True,
    num_proc       = 4,
    remove_columns = dataset["train"].column_names,
    desc           = "Formatting"
)

# Quick length check
sample_lengths = [len(s.split()) for s in dataset["train"]["text"][:1000]]
log(f"   Sample token lengths (first 1k):")
log(f"   Min: {min(sample_lengths)}  |  Avg: {sum(sample_lengths)//len(sample_lengths)}  |  Max: {max(sample_lengths)}")

# ============================================
# TRAINING ARGUMENTS
# ============================================
log("\n⚙️  Setting up trainer...")

steps_per_epoch = len(dataset["train"]) // (BATCH_SIZE * GRADIENT_ACCUMULATION)
total_steps     = steps_per_epoch * NUM_EPOCHS

log(f"   Steps per epoch : {steps_per_epoch:,}")
log(f"   Total steps     : {total_steps:,}")
log(f"   Effective batch : {BATCH_SIZE} x {GRADIENT_ACCUMULATION} = {BATCH_SIZE * GRADIENT_ACCUMULATION}")

training_args = TrainingArguments(
    output_dir                  = OUTPUT_DIR,
    num_train_epochs            = NUM_EPOCHS,
    per_device_train_batch_size = BATCH_SIZE,
    per_device_eval_batch_size  = BATCH_SIZE,
    gradient_accumulation_steps = GRADIENT_ACCUMULATION,
    learning_rate               = LEARNING_RATE,
    lr_scheduler_type           = "cosine",
    warmup_ratio                = WARMUP_RATIO,
    max_grad_norm               = MAX_GRAD_NORM,
    bf16                        = True,
    tf32                        = True,             # L4 supports TF32 — faster matmuls

    # Logging
    logging_steps               = 50,
    logging_first_step          = True,
    report_to                   = "none",           # No wandb

    # Saving
    save_strategy               = "steps",
    save_steps                  = 2000,
    save_total_limit            = 3,

    # Evaluation
    eval_strategy               = "steps",
    eval_steps                  = 2000,
    load_best_model_at_end      = True,
    metric_for_best_model       = "eval_loss",
    greater_is_better           = False,

    # Performance
    dataloader_num_workers      = 4,
    dataloader_pin_memory       = True,
    group_by_length             = True,    # Groups similar-length samples → less padding waste
    optim                       = "adamw_8bit",
    seed                        = 42,
)

# ============================================
# TRAINER
# ============================================
trainer = SFTTrainer(
    model              = model,
    tokenizer          = tokenizer,
    train_dataset      = dataset["train"],
    eval_dataset       = dataset["validation"],
    args               = training_args,
    dataset_text_field = "text",
    max_seq_length     = MAX_SEQ_LENGTH,
    packing            = True,   # Packs short sequences → no wasted compute
)

# ============================================
# VRAM CHECK BEFORE TRAINING
# ============================================
log("\n📊 VRAM before training:")
allocated = torch.cuda.memory_allocated(0) / 1024**3
reserved  = torch.cuda.memory_reserved(0)  / 1024**3
total     = torch.cuda.get_device_properties(0).total_memory / 1024**3
log(f"   Allocated : {allocated:.2f} GB")
log(f"   Reserved  : {reserved:.2f} GB")
log(f"   Total     : {total:.2f} GB")
log(f"   Free      : {total - reserved:.2f} GB")

# ============================================
# TRAIN
# ============================================
log("\n🚀 Starting training...", sep=True)
log(f"   Model      : {MODEL_NAME}")
log(f"   Epochs     : {NUM_EPOCHS}")
log(f"   Batch      : {BATCH_SIZE} x {GRADIENT_ACCUMULATION} = {BATCH_SIZE * GRADIENT_ACCUMULATION}")
log(f"   LR         : {LEARNING_RATE}")
log(f"   LoRA r     : {LORA_R}  |  alpha: {LORA_ALPHA}")
log(f"   Max seq    : {MAX_SEQ_LENGTH}")
log(f"   Train size : {len(dataset['train']):,}")
log(f"   Val size   : {len(dataset['validation']):,}")
log("", sep=True)

train_start = time.time()
trainer_output = trainer.train()
train_time = time.time() - train_start

# ============================================
# TRAINING SUMMARY
# ============================================
log("\n📋 TRAINING SUMMARY", sep=True)
log(f"   Total time       : {train_time/3600:.2f} hrs  ({train_time/60:.1f} mins)")
log(f"   Train loss       : {trainer_output.training_loss:.4f}")
log(f"   Samples/sec      : {len(dataset['train']) * NUM_EPOCHS / train_time:.1f}")

peak_vram = torch.cuda.max_memory_allocated(0) / 1024**3
log(f"   Peak VRAM used   : {peak_vram:.2f} GB")
log("", sep=True)

# ============================================
# SAVE MODEL
# ============================================
log("\n💾 Saving model...")

# Save LoRA adapters
adapter_path = f"{OUTPUT_DIR}/lora_adapter"
model.save_pretrained(adapter_path)
tokenizer.save_pretrained(adapter_path)
log(f"   ✅ LoRA adapter → {adapter_path}")

# Save merged model
merged_path = f"{OUTPUT_DIR}/merged_model"
log("   🔀 Merging LoRA into base model...")
model.save_pretrained_merged(
    merged_path,
    tokenizer,
    save_method="merged_16bit",
)
log(f"   ✅ Merged model → {merged_path}")

log("\n🎉 Training complete!", sep=True)