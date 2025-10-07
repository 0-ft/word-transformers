from datasets import Dataset
from transformers import (
    Trainer,
    PreTrainedTokenizerFast,
    DataCollatorForSeq2Seq,
    TrainerCallback,
    Seq2SeqTrainingArguments,
    BartConfig,
    BartForConditionalGeneration
) 
from optimum.exporters.onnx import main_export
from tokenizers import Tokenizer, normalizers
from tokenizers.trainers import BpeTrainer
from tokenizers.models import BPE
from tokenizers.normalizers import NFC, StripAccents
import torch
from pynvml import (nvmlInit, nvmlDeviceGetHandleByIndex, nvmlDeviceGetMemoryInfo)
from random import randint, sample
from datetime import datetime

import pandas as pd
import os
os.environ["WANDB_DISABLED"] = "true"

def print_gpu_utilization():
    nvmlInit()
    handle = nvmlDeviceGetHandleByIndex(0)
    info = nvmlDeviceGetMemoryInfo(handle)
    print(f"GPU memory occupied: {info.used//1024**2} MB.")


def print_summary(result):
    print(f"Time: {result.metrics['train_runtime']:.2f}")
    print(f"Samples/second: {result.metrics['train_samples_per_second']:.2f}")
    print_gpu_utilization()


def print_model_stats(model, print_layers=False):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable_params = total_params - trainable_params

    print(f"Total parameters: {total_params}")
    print(f"Trainable parameters: {trainable_params}")
    print(f"Non-trainable parameters: {non_trainable_params}")

    if print_layers:    
        for name, param in model.named_parameters():
            print(f"Layer: {name} | Size: {param.size()} | Number of parameters: {param.numel()}")

class PrintTranslationsCallback(TrainerCallback):
    def __init__(self, tokenizer, model, train_examples, test_examples):
        super().__init__()
        self.tokenizer = tokenizer
        self.model = model
        self.train_examples = train_examples
        self.test_examples = test_examples

    def print_comparisons(self, examples):
        with torch.no_grad():
            max_length = max(len(ids) for ids in examples["input_ids"])
            padded_input_ids = [ids + [self.tokenizer.pad_token_id] * (max_length - len(ids)) for ids in examples["input_ids"]]
            input_ids_tensor = torch.tensor(padded_input_ids).to("cuda")
            outputs = self.model.generate(input_ids_tensor, max_new_tokens=max_length + 2)
            input_tokens = self.tokenizer.batch_decode(input_ids_tensor, skip_special_tokens=True)
            translation_tokens = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
            for input_tokens, translation in zip(input_tokens, translation_tokens):
                print(f"{input_tokens} -> {translation}")

    def print_examples(self):
        print("\n--- Train examples ---")
        self.print_comparisons(self.train_examples)

        print("\n--- Test examples ---")
        self.print_comparisons(self.test_examples)

    def on_train_begin(self, args, state, control, **kwargs):
        print(f"\n--- Training started ---")
        self.print_examples()

    def on_epoch_end(self, args, state, control, **kwargs):
        print(f"\n--- Epoch {state.epoch} completed ---")
        self.model.eval()  # Set the model to evaluation mode
        print_gpu_utilization()
        self.print_examples()

        self.model.train()  # Switch back to training mode

def train_bart(model_name: str, tokenized_dataset: Dataset, tokenizer: PreTrainedTokenizerFast, epochs: int) -> BartForConditionalGeneration:
    split_dataset = tokenized_dataset.train_test_split(test_size=0.1)
    config = BartConfig(
        vocab_size=tokenizer.vocab_size,
        encoder_layers=4,
        decoder_layers=6,
        d_model=128,
        encoder_attention_heads=4,
        decoder_attention_heads=4,
        encoder_ffn_dim=256,
        decoder_ffn_dim=256,
        decoder_start_token_id=tokenizer.convert_tokens_to_ids("<es>"),
        pad_token_id=tokenizer.convert_tokens_to_ids("<pad>"),
        eos_token_id=tokenizer.convert_tokens_to_ids("<eos>"),
    )
    print(config)
    model = BartForConditionalGeneration(config)
    train_examples = split_dataset["train"].select(sample(range(len(split_dataset["train"])), 5))
    test_examples = split_dataset["test"].select(sample(range(len(split_dataset["test"])), 20))

    print_model_stats(model)


    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model, return_tensors="pt")

    training_args = Seq2SeqTrainingArguments(
        output_dir="./results",
        eval_strategy="epoch",
        learning_rate=1e-4,
        per_device_train_batch_size=128,
        per_device_eval_batch_size=64,
        num_train_epochs=epochs,
        weight_decay=0.01,
        fp16=True,
        predict_with_generate=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=split_dataset["train"],
        eval_dataset=split_dataset["test"],
        data_collator=data_collator,
        callbacks=[PrintTranslationsCallback(tokenizer, model, train_examples, test_examples)],
    )

    result = trainer.train()

    print(result.metrics)
    print_summary(result)

    return model


def train_bart_tokenizer(vocab_size: int, dataset: Dataset) -> PreTrainedTokenizerFast:
    lang_names = dataset.features.keys()
    special_tokens = ["<pad>", "<bos>", "<eos>"] + [f"<{lang}>" for lang in lang_names]

    # Train the tokenizer
    tokenizer = Tokenizer(BPE())
    tokenizer.normalizer = normalizers.Sequence([NFC(), StripAccents()])
    tokenizer_trainer = BpeTrainer(vocab_size=vocab_size, special_tokens=special_tokens, min_frequency=2)

    all_data = (w for lang in lang_names for w in dataset[lang])
    tokenizer.train_from_iterator(all_data, trainer=tokenizer_trainer)

    # Load the tokenizer in Hugging Face format
    hf_tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer)

    hf_tokenizer.add_special_tokens({
        "pad_token": "<pad>",
        "bos_token": "<bos>",
        "eos_token": "<eos>"
    })

    normal_tokens = [token for token in hf_tokenizer.vocab if token not in special_tokens]
    print(f"{len(normal_tokens)} tokens: {sorted(normal_tokens, key=len)}")

    return hf_tokenizer
