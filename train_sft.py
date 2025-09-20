import torch
import yaml
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorWithPadding,
)
from peft import (
    LoraConfig,
    get_peft_model
)
import requests
import json
from datasets import Dataset, DatasetDict
from trl import SFTTrainer, SFTConfig
from typing import Dict, Any

def load_config(config_path: str) -> Dict[str, Any]:
    """Loading a YAML Configuration File"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def prepare_model(config: Dict[str, Any]):
    """Prepare the model and tokenizer according to the configuration"""

    # Setting torch dtype
    torch_dtype = getattr(torch, config['model']['torch_dtype'])
    
    # Loading the model and tokenizer
    model = AutoModelForCausalLM.from_pretrained(
        config['model']['name'],
        torch_dtype=torch_dtype,
        trust_remote_code=config['model']['trust_remote_code'],
        use_cache=False,
        attn_implementation="flash_attention_2"  # Flash Attention 2.0
    )

    model.gradient_checkpointing_enable()

    tokenizer = AutoTokenizer.from_pretrained(
        config['model']['name'],
        trust_remote_code=config['model']['trust_remote_code']
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Configuring LoRA
    lora_config = LoraConfig(
        r=config['lora']['r'],
        lora_alpha=config['lora']['lora_alpha'],
        target_modules=config['lora']['target_modules'],
        lora_dropout=config['lora']['lora_dropout'],
        bias=config['lora']['bias'],
        task_type=config['lora']['task_type']
    )

    # Preparing the model for training
    model = get_peft_model(model, lora_config)
    
    # Print the number of trainable parameters
    model.print_trainable_parameters()
    
    return model, tokenizer

def main():
    # 1. Loading configuration, model and tokenizer
    config = load_config('config/lora_1_5b.yaml')

    # 2. Setting training parameters for single GPU (no DeepSpeed)
    training_args = SFTConfig(
        **config['training'],
        max_seq_length=5000,
        label_names=["labels"]
    )

    model, tokenizer = prepare_model(config)

    # 3. Load the original dataset
    url = 'https://raw.githubusercontent.com/hemingkx/TokenSkip/refs/heads/main/datasets/math-500/train.jsonl'
    response = requests.get(url)
    response.raise_for_status()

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


    # 4. Format each sample, generate the complete text and record the number of tokens in the prompt section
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

    dataset = dataset.map(format_example, batched=True)

    # 5. Tokenize the complete text and modify labels
    def tokenize_and_mask(example):
        tokenized = tokenizer(
            example["text"],
            truncation=True,
            max_length=training_args.max_seq_length,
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

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        args=training_args,
        data_collator=data_collator,  
    )

    trainer.train()
    
    model = trainer.model

if __name__ == "__main__":
    main()