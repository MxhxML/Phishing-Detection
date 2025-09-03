import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, DataCollatorForSeq2Seq, Seq2SeqTrainer, Seq2SeqTrainingArguments

def finetune_t5(train_df, test_df, model_name, device="cuda", output_dir="results/finetune"):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)

    train_ds = Dataset.from_pandas(train_df)
    test_ds = Dataset.from_pandas(test_df)

    def preprocess(batch):
        inputs = tokenizer(batch["input"], padding="max_length", truncation=True, max_length=512)
        targets = tokenizer(batch["target"], padding="max_length", truncation=True, max_length=10)
        inputs["labels"] = targets["input_ids"]
        return inputs

    train_ds = train_ds.map(preprocess, batched=True).remove_columns(["text", "label", "input", "target"])
    test_ds = test_ds.map(preprocess, batched=True).remove_columns(["text", "label", "input", "target"])

    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        num_train_epochs=3,
        save_total_limit=2,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=5e-5,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        report_to="none"
    )

    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)
    trainer = Seq2SeqTrainer(model=model, args=training_args, train_dataset=train_ds, eval_dataset=test_ds, tokenizer=tokenizer, data_collator=data_collator)
    trainer.train()
    return trainer
