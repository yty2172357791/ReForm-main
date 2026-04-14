import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model

# ================= 1. 数据集定义 =================
class ReflectiveRecDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_length=128):
        self.data = []
        with open(data_path, 'r', encoding='utf-8') as f:
            for line in f:
                self.data.append(json.loads(line))
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self): return len(self.data)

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
        
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels, "user_ids": torch.tensor(item['user_id'], dtype=torch.long)}

# ================= 2. 核心模型定义 (beta=0.0 消融掉多样性) =================
class ParameterizedReflectiveModel(nn.Module):
    def __init__(self, base_model_name, num_users, user_embed_dim=3584, beta=0.0): # 🚨 注意这里 beta=0.0
        super().__init__()
        llm = AutoModelForCausalLM.from_pretrained(base_model_name, torch_dtype=torch.bfloat16)
        lora_config = LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
        self.llm = get_peft_model(llm, lora_config)
        self.user_embedding = nn.Embedding(num_embeddings=num_users, embedding_dim=user_embed_dim)
        nn.init.normal_(self.user_embedding.weight, std=0.02)
        self.beta = beta 

    def forward(self, input_ids, attention_mask, user_ids, labels=None):
        inputs_embeds = self.llm.get_base_model().get_input_embeddings()(input_ids) 
        user_vecs = self.user_embedding(user_ids).unsqueeze(1).to(inputs_embeds.dtype)
        
        inputs_embeds = torch.cat([user_vecs, inputs_embeds], dim=1)
        ext_mask = torch.cat([torch.ones((attention_mask.size(0), 1), device=attention_mask.device), attention_mask], dim=1)
        
        if labels is not None:
            ext_labels = torch.cat([torch.full((labels.size(0), 1), -100, device=labels.device), labels], dim=1)
            
        outputs = self.llm(inputs_embeds=inputs_embeds, attention_mask=ext_mask, output_hidden_states=True)
        logits = outputs.logits
        loss_total = None
        
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = ext_labels[..., 1:].contiguous()
            loss_sft = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100)
            
            # 多样性 Push Loss (由于 beta=0，这里仅保留逻辑但不产生梯度影响)
            hidden_states = outputs.hidden_states[-1] 
            sentence_reps = hidden_states[:, -1, :] 
            sim_matrix = F.cosine_similarity(sentence_reps.unsqueeze(1), sentence_reps.unsqueeze(0), dim=2)
            triu_indices = torch.triu_indices(row=sim_matrix.size(0), col=sim_matrix.size(1), offset=1)
            loss_div = sim_matrix[triu_indices[0], triu_indices[1]].mean() if triu_indices.numel() > 0 else torch.tensor(0.0, device=logits.device)
                
            loss_total = loss_sft + self.beta * loss_div

        return {"loss": loss_total, "logits": logits} if labels is not None else {"logits": logits}

class CustomTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        outputs = model(**inputs)
        return (outputs.get("loss"), outputs) if return_outputs else outputs.get("loss")

if __name__ == "__main__":
    MODEL_PATH = "Qwen/Qwen2.5-7B-Instruct" 
    NUM_USERS = 3445
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    
    train_dataset = ReflectiveRecDataset("sft_data_with_uid.jsonl", tokenizer)
    model = ParameterizedReflectiveModel(MODEL_PATH, num_users=NUM_USERS, user_embed_dim=3584, beta=0.0) # 🚨 Beta = 0.0
    
    training_args = TrainingArguments(
        output_dir="./output_ablation_wo_div", # 输出到消融实验目录
        num_train_epochs=3,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=4,
        learning_rate=2e-5,
        save_strategy="epoch",
        logging_steps=5,
        remove_unused_columns=False,
        bf16=True,
    )
    
    trainer = CustomTrainer(model=model, args=training_args, train_dataset=train_dataset)
    print("开始消融实验 (w/o Diversity) 微调...")
    trainer.train()
