# %%
import random
from transformers import EncoderDecoderConfig, BertConfig, EncoderDecoderModel, Seq2SeqTrainingArguments, Seq2SeqTrainer, PreTrainedTokenizerFast
import numpy as np
import re
import xml.etree.ElementTree as ET
import pandas as pd
import datasets
import os
from tokenizers import Tokenizer, normalizers, processors
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.normalizers import NFD, StripAccents

os.environ["WANDB_DISABLED"] = "true"

# %%
def load_translation_pairs(file_path):
    tree = ET.parse(file_path)
    root = tree.getroot()
    
    translation_pairs = []
    
    for word in root.findall('.//w'):
        en_word = word.find('c').text
        es_word = word.find('d').text
        translation_pairs.append((en_word, es_word))
    

    translation_pairs = [(a, b) for a, b in translation_pairs if a and b]
    translation_pairs = [(a.lower(), b.lower()) for a, b in translation_pairs if a[0].islower() and b[0].islower()]
    translation_pairs = [(a, b) for a, b in translation_pairs if a.isalpha()]
    translation_pairs = [(a, re.sub(r'\s?\{[mf]\}', '', b)) for a, b in translation_pairs if a.isalpha()]
    translation_pairs = [(a, b) for a, _b in translation_pairs for b in _b.split(", ")]
    translation_pairs = [(a, b) for a, b in translation_pairs if b.isalpha()]
    df = pd.DataFrame(translation_pairs, columns=["en", "es"])
    return df

# Example usage
file_path = 'en-es.xml'
df = load_translation_pairs(file_path)
dataset = datasets.Dataset.from_pandas(df)

dataset = dataset.filter(lambda x: len(x["en"]) < 64 and len(x["es"]) < 64)

print(dataset)
print("Max en length: ", max([len(x["en"]) for x in dataset]))
print("Max es length: ", max([len(x["es"]) for x in dataset]))

max_word_length = 48

# %%

tokenizer = Tokenizer(BPE(unk_token="<unk>"))
tokenizer.normalizer = normalizers.Sequence([NFD(), StripAccents()])

tokenizer_trainer = BpeTrainer(vocab_size=200, min_frequency=2)
tokenizer.train_from_iterator(dataset["en"] + dataset["es"], trainer=tokenizer_trainer)
tokenizer.add_special_tokens(["<en>", "<es>", "<eos>", "<pad>"])
tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer)

tokenizer.pad_token = "<pad>"
tokenizer.eos_token = "<eos>"

en_token_id = tokenizer.convert_tokens_to_ids("<en>")
es_token_id = tokenizer.convert_tokens_to_ids("<es>")
print(en_token_id, es_token_id)
tokenizer.save_pretrained("tokenizer")

# %%
prefixed = dataset.map(
    lambda x: {
        "en": "<en>" + x["en"],
        "es": "<es>" + x["es"] + "<eos>"
    }
)
tokenized = prefixed.map(
    lambda x: {
        "input_ids": tokenizer(x["en"], max_length=max_word_length, truncation=True, padding="max_length").input_ids,
        "labels": tokenizer(x["es"], max_length=max_word_length, truncation=True, padding="max_length").input_ids
    },
    batched=True,
    batch_size=16,
    remove_columns=dataset.column_names
)
tokenized.set_format(type="torch", columns=["input_ids", "labels"])
tokenized = tokenized.shuffle(seed=42)
tokenized = tokenized.train_test_split(test_size=0.1)

# %%

config_encoder = BertConfig(
    num_attention_heads=4,
    num_hidden_layers=4,
    hidden_size=128,
    intermediate_size=512,
    vocab_size=tokenizer.vocab_size
)
config_decoder = BertConfig(
    num_attention_heads=4,
    num_hidden_layers=6,
    hidden_size=128,
    intermediate_size=512,
    vocab_size=tokenizer.vocab_size
)
config = EncoderDecoderConfig.from_encoder_decoder_configs(config_encoder, config_decoder)
config.decoder_start_token_id = es_token_id

model = EncoderDecoderModel(config=config).to("cuda")

training_args = Seq2SeqTrainingArguments(
    output_dir="./en_es_model",
    evaluation_strategy="epoch",
    learning_rate=1e-4,
    per_device_train_batch_size=128,
    per_device_eval_batch_size=64,
    num_train_epochs=1,
    weight_decay=0.01,
    save_total_limit=3,
    predict_with_generate=True
)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["test"],
)

# %%
test_in = random.sample(range(len(tokenized["test"])), 1)
test_in = tokenized["test"].select(test_in)
test_label = test_in["labels"][0]
test_in_raw = tokenizer.decode(test_in["input_ids"][0], skip_special_tokens=True)
print(test_in_raw, "|", tokenizer.decode(test_label, skip_special_tokens=True))

test_out = model.generate(input_ids=test_in["input_ids"].to("cuda"), max_new_tokens=100)
test_out = tokenizer.decode(test_out[0], skip_special_tokens=False)
print(test_out)


# %%
trainer.train()

