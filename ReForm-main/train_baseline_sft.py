import json
import torch
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model

# 1. 基础数据集（剔除了 User ID 的逻辑，仅作文本微调）
class StandardSFTDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_length=128):
        self.data = []
        with open(data_path, 'r', encoding='utf-8') as f:
            for line in f:
                self.data.append(json.loads(line))
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        prompt = f"User's recent click history: {item['history']}. Guess the exact specific item category they will buy next:"
        target = item['intent'] 
        full_text = prompt + " " + target + self.tokenizer.eos_token
        
        encoded = self.tokenizer(full_text, truncation=True, max_length=self.max_length, padding="max_length", return_tensors="pt")
        input_ids = encoded["input_ids"].squeeze(0)
        attention_mask = encoded["attention_mask"].squeeze(0)
        
        prompt_len = len(self.tokenizer(prompt)["input_ids"])
        labels = input_ids.clone()
        labels[:prompt_len] = -100 
        labels[input_ids == self.tokenizer.pad_token_id] = -100
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }

if __name__ == "__main__":
    MODEL_PATH = "Qwen/Qwen2.5-7B-Instruct" 
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    
    train_dataset = StandardSFTDataset("sft_data_with_uid.jsonl", tokenizer)
    
    print("正在加载基线模型并注入 LoRA...")
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, torch_dtype=torch.bfloat16)
    lora_config = LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    model = get_peft_model(model, lora_config)
    
    # 2. 使用标准的 HuggingFace Trainer（不重写 compute_loss，仅使用原生交叉熵）
    training_args = TrainingArguments(
        output_dir="./output_baseline_sft", # 输出到新的文件夹
        num_train_epochs=3,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=4,
        learning_rate=2e-5,
        save_strategy="epoch",
        logging_steps=5,
        bf16=True,
    )
    
    trainer = Trainer(model=model, args=training_args, train_dataset=train_dataset)
    print("开始 Vanilla SFT 基线模型微调...")
    trainer.train()
