import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import AutoTokenizer, TrainingArguments, Trainer
from train_reflective import ParameterizedReflectiveModel
from safetensors.torch import load_file
import os

# ================= 1. DPO 偏好数据集 =================
class DPORecDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_length=128):
        self.data = []
        with open(data_path, 'r', encoding='utf-8') as f:
            for line in f: self.data.append(json.loads(line))
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self): return len(self.data)

    def _process_text(self, prompt, response):
        full_text = prompt + " " + response + self.tokenizer.eos_token
        encoded = self.tokenizer(full_text, truncation=True, max_length=self.max_length, padding="max_length", return_tensors="pt")
        input_ids = encoded["input_ids"].squeeze(0)
        attention_mask = encoded["attention_mask"].squeeze(0)
        
        prompt_len = len(self.tokenizer(prompt)["input_ids"])
        labels = input_ids.clone()
        labels[:prompt_len] = -100 
        labels[input_ids == self.tokenizer.pad_token_id] = -100
        return input_ids, attention_mask, labels

    def __getitem__(self, idx):
        item = self.data[idx]
        prompt, chosen, rejected = item['prompt'], item['chosen'], item['rejected']
        
        c_ids, c_mask, c_labels = self._process_text(prompt, chosen)
        r_ids, r_mask, r_labels = self._process_text(prompt, rejected)
        
        return {
            "c_input_ids": c_ids, "c_attention_mask": c_mask, "c_labels": c_labels,
            "r_input_ids": r_ids, "r_attention_mask": r_mask, "r_labels": r_labels,
            "user_ids": torch.tensor(item['user_id'], dtype=torch.long)
        }

# ================= 2. 序列 LogProb 计算 =================
def get_batch_logps(logits, labels):
    """计算生成序列的真实对数概率"""
    # 【核心修复】：由于我们在头部拼接了 User Vector，logits 长度比 labels 刚好长 1
    # logits: [batch_size, seq_len + 1, vocab_size]
    # labels: [batch_size, seq_len]
    shift_logits = logits[..., :-1, :].contiguous() # 丢掉最后一个没用的预测
    shift_labels = labels.contiguous() # 🚨 这里的 labels 不再需要错位，直接完美对齐
    
    loss_fct = nn.CrossEntropyLoss(reduction='none')
    loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
    loss = loss.view(shift_labels.size())
    
    mask = (shift_labels != -100)
    logps = -(loss * mask).sum(dim=-1) # 负对数似然取负 = 对数似然
    return logps

# ================= 3. 自定义 DPO Trainer =================
class CustomDPOTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        user_ids = inputs["user_ids"]
        beta = 0.1 # DPO 偏好惩罚系数

        # --- A. 策略模型 (Policy) 前向传播 ---
        out_c = model(input_ids=inputs["c_input_ids"], attention_mask=inputs["c_attention_mask"], user_ids=user_ids, labels=None)
        out_r = model(input_ids=inputs["r_input_ids"], attention_mask=inputs["r_attention_mask"], user_ids=user_ids, labels=None)
        
        pi_logps_c = get_batch_logps(out_c["logits"], inputs["c_labels"])
        pi_logps_r = get_batch_logps(out_r["logits"], inputs["r_labels"])

        # --- B. 参考模型 (Reference) 前向传播 ---
        with model.llm.disable_adapter():
            with torch.no_grad():
                ref_c = model(input_ids=inputs["c_input_ids"], attention_mask=inputs["c_attention_mask"], user_ids=user_ids, labels=None)
                ref_r = model(input_ids=inputs["r_input_ids"], attention_mask=inputs["r_attention_mask"], user_ids=user_ids, labels=None)
                
        ref_logps_c = get_batch_logps(ref_c["logits"], inputs["c_labels"])
        ref_logps_r = get_batch_logps(ref_r["logits"], inputs["r_labels"])

        # --- C. 计算 DPO 损失 ---
        pi_diff = pi_logps_c - pi_logps_r
        ref_diff = ref_logps_c - ref_logps_r
        
        loss = -F.logsigmoid(beta * (pi_diff - ref_diff)).mean()

        return (loss, {"loss": loss}) if return_outputs else loss

# ================= 4. 启动训练 =================
if __name__ == "__main__":
    MODEL_PATH = "Qwen/Qwen2.5-7B-Instruct"
    NUM_USERS = 3445
    SFT_CKPT = "./output_reflective_sft/checkpoint-321" 
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    
    print(f"📂 加载 SFT 最佳检查点，准备进行 DPO 对齐...")
    model = ParameterizedReflectiveModel(MODEL_PATH,  user_embed_dim=3584)
    
    state_dict = load_file(os.path.join(SFT_CKPT, "model.safetensors"))
    new_state_dict = {k.replace("model.", "") if k.startswith("model.") else k: v for k, v in state_dict.items()}
    model.load_state_dict(new_state_dict, strict=False)
    
    train_dataset = DPORecDataset("dpo_train_data.jsonl", tokenizer)
    
    training_args = TrainingArguments(
        output_dir="./output_dpo_aligned",
        num_train_epochs=3,
        per_device_train_batch_size=2, 
        gradient_accumulation_steps=8,
        learning_rate=1e-6, 
        save_strategy="epoch",
        logging_steps=2,
        remove_unused_columns=False,
        bf16=True,
    )
    
    trainer = CustomDPOTrainer(model=model, args=training_args, train_dataset=train_dataset)
    print("🚀 开始自定义 Parameterized DPO 强化学习对齐...")
    trainer.train()
