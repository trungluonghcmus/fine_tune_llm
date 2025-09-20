from datasets import load_dataset

dataset = load_dataset("ankner/math-500",split="train")

def format_example(example):
        texts = []
        prompt_lengths = []
        for question, response in zip(example["problem"], example["solution"]):
            messages = [{"role": "user", "content": question}]
            #  prompt text
            prompt_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
            # response test
            answer_text = response + "\n</think>" + tokenizer.eos_token
            # complete text
            full_text = prompt_text + answer_text
            texts.append(full_text)
            # Calculate the number of tokens in the prompt part
            prompt_token_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            prompt_lengths.append(len(prompt_token_ids))
        return {"text": texts, "prompt_length": prompt_lengths}

import requests
import json
from datasets import Dataset, DatasetDict

url = 'https://raw.githubusercontent.com/hemingkx/TokenSkip/refs/heads/main/datasets/math-500/train.jsonl'
response = requests.get(url)
response.raise_for_status()

# Each line in the file is a JSON object
data = [json.loads(line) for line in response.text.strip().split('\n')]

def clean_data_for_arrow(data_list):
    """Làm sạch dữ liệu để tương thích với Arrow/datasets"""
    cleaned_data = []

    for item in data_list:
        cleaned_item = {}
        for key, value in item.items():
            if isinstance(value, list):
                # Convert list to string
                cleaned_item[key] = str(value)
            elif isinstance(value, dict):
                # Convert dict to string
                cleaned_item[key] = str(value)
            elif value is None:
                # Convert None to empty string
                cleaned_item[key] = ""
            else:
                # Keep as is for basic types (str, int, float, bool)
                cleaned_item[key] = value
        cleaned_data.append(cleaned_item)

    return cleaned_data

hf_dataset = Dataset.from_list(clean_data_for_arrow(data))


dataset = hf_dataset.map(format_example, batched=True)

def tokenize_and_mask(example):
        tokenized = tokenizer(
            example["text"],
            truncation=True,
            max_length=max_seq_length,
            add_special_tokens=False
        )
        labels = []
        for ids, pl in zip(tokenized["input_ids"], example["prompt_length"]):
            lab = ids.copy()
            # Set the label of the prompt part to -100 (do not calculate loss)
            lab[:pl] = [-100] * pl
            labels.append(lab)
        tokenized["labels"] = labels
        return tokenized

dataset = dataset.map(tokenize_and_mask, batched=True)


from transformers import DataCollatorWithPadding
# 6. Create a custom data collator to ensure dynamic padding to the maximum length in the batch
class DataCollatorForChat(DataCollatorWithPadding):
      def __call__(self, features):
          labels = [feature.pop("labels") for feature in features]
          batch = super().__call__(features)
          max_label_len = max(len(label) for label in labels)
          padded_labels = [
              [-100] * (max_label_len - len(label))+label
              for label in labels
          ]
          batch["labels"] = torch.tensor(padded_labels, dtype=torch.long)
          return batch


# data collator
data_collator = DataCollatorForChat(
    tokenizer=tokenizer,
    padding=True,
    return_tensors="pt"
)

