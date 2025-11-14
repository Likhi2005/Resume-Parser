import os
import json
from datasets import load_from_disk, DatasetDict
from transformers import AutoTokenizer, AutoModelForTokenClassification, TrainingArguments, Trainer
import numpy as np
import evaluate
from ml.utils import align_labels_with_tokenization

MODEL_NAME = os.environ.get("PRETRAINED", "bert-base-cased")
DATA_DIR = "data/hf_dataset"
OUT_DIR = "models/ner-model"

# 1) Load dataset
ds = load_from_disk(DATA_DIR)
# If dataset already split: ds = DatasetDict({"train":..., "validation":...})
# For demo, split:
ds = ds.train_test_split(test_size=0.1)
ds = DatasetDict({"train": ds["train"], "validation": ds["test"]})

# 2) Labels
# collect unique labels from dataset
unique_labels = set()
for ex in ds["train"]:
    unique_labels.update(ex["ner_tags"])
label_list = sorted(unique_labels, key=lambda x: (x!="O", x))  # ensure 'O' maybe first
label2id = {l:i for i,l in enumerate(label_list)}
id2label = {i:l for l,i in label2id.items()}

# 3) tokenizer & model
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
model = AutoModelForTokenClassification.from_pretrained(MODEL_NAME, num_labels=len(label_list), id2label=id2label, label2id=label2id)

# 4) tokenization + label alignment
def tokenize_and_align(examples):
    tokens = examples["tokens"]
    labels = examples["ner_tags"]
    out = align_labels_with_tokenization(labels, tokens, tokenizer, label2id)
    return out

ds_tokenized = ds.map(tokenize_and_align, batched=False)

# 5) metrics
seqeval = evaluate.load("seqeval")
def compute_metrics(p):
    predictions, labels = p
    preds = np.argmax(predictions, axis=2)
    true_labels = [[id2label[l] for l in label if l != -100] for label in labels]
    pred_labels = []
    for pr, lab in zip(preds, labels):
        prf = []
        for p_i, l in zip(pr, lab):
            if l != -100:
                prf.append(id2label[p_i])
        pred_labels.append(prf)
    results = seqeval.compute(predictions=pred_labels, references=true_labels)
    return {
        "precision": results["overall_precision"],
        "recall": results["overall_recall"],
        "f1": results["overall_f1"]
    }

# 6) training args
training_args = TrainingArguments(
    output_dir=OUT_DIR,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=3,
    weight_decay=0.01,
    push_to_hub=False,
    logging_dir='./logs',
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=ds_tokenized["train"],
    eval_dataset=ds_tokenized["validation"],
    tokenizer=tokenizer,
    compute_metrics=compute_metrics
)

trainer.train()
trainer.save_model(OUT_DIR)
tokenizer.save_pretrained(OUT_DIR)
