from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import get_peft_model, LoraConfig, TaskType
import torch


dataset = load_dataset(
    "json", data_files="../datasets/command_dataset.jsonl", split="train"
)
split_dataset = dataset.train_test_split(test_size=0.2)
train_ds = split_dataset["train"]
eval_ds = split_dataset["test"]

print("🔍 Örnek veri:", train_ds[0])


model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
tokenizer = AutoTokenizer.from_pretrained(model_name)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🚀 Eğitim cihazı: {device}")

model = AutoModelForCausalLM.from_pretrained(model_name).to(device)


peft_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],
)
model = get_peft_model(model, peft_config)


def preprocess(example):
    prompt = f"User: {example['instruction']}\nBot:"
    response = example["output"]

    inputs = tokenizer(
        prompt,
        truncation=True,
        padding="max_length",
        max_length=256,
    )
    labels = tokenizer(
        response,
        truncation=True,
        padding="max_length",
        max_length=256,
    )

    inputs["labels"] = labels["input_ids"]
    return inputs


train_ds = train_ds.map(
    preprocess, batched=False, remove_columns=["instruction", "output"]
)
eval_ds = eval_ds.map(
    preprocess, batched=False, remove_columns=["instruction", "output"]
)


training_args = TrainingArguments(
    output_dir="../models/fine_tuned_tinyllama",
    eval_strategy="epoch",
    per_device_train_batch_size=4,
    num_train_epochs=10,
    save_steps=10,
    learning_rate=3e-5,
    warmup_steps=10,
    logging_dir="../logs",
    logging_steps=5,
    fp16=True,
    remove_unused_columns=False,
)


trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=eval_ds,
    data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
)


trainer.train()

model.save_pretrained("../models/fine_tuned_tinyllama")
tokenizer.save_pretrained("../models/fine_tuned_tinyllama")
print("Train is done and model saved.")
