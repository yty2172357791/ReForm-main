import torch
import json
import os
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from sentence_transformers import SentenceTransformer, util

# --- 1. 基础配置 ---
MODEL_PATH = "Qwen/Qwen2.5-7B-Instruct"
OUTPUT_DIR = "./output_baseline_sft"
TEST_FILE = "sft_data_with_uid.jsonl" 
ITEM_CATALOG_FILE = "item_catalog.txt" 

def calculate_ndcg_at_k(retrieved_items, target_item, k=10):
    if target_item in retrieved_items[:k]:
        rank = retrieved_items[:k].index(target_item)
        return 1.0 / np.log2(rank + 2)
    return 0.0

def calculate_hr_at_k(retrieved_items, target_item, k=10):
    return 1.0 if target_item in retrieved_items[:k] else 0.0

def calculate_ild(retrieved_embeddings):
    if len(retrieved_embeddings) < 2: return 0.0
    sim_matrix = util.cos_sim(retrieved_embeddings, retrieved_embeddings)
    triu_indices = torch.triu_indices(sim_matrix.size(0), sim_matrix.size(1), offset=1)
    avg_sim = sim_matrix[triu_indices[0], triu_indices[1]].mean().item()
    return 1.0 - avg_sim 

# --- 2. 加载检索层与候选物品库 (与 Ours 保持绝对一致) ---
print("正在加载检索层 Embedding 模型...")
retriever = SentenceTransformer('all-MiniLM-L6-v2').cuda()

items = []
if os.path.exists(ITEM_CATALOG_FILE):
    with open(ITEM_CATALOG_FILE, 'r') as f: items = [line.strip() for line in f if line.strip()]
else:
    with open(TEST_FILE, 'r') as f:
        for line in f: items.append(json.loads(line).get('target_item', json.loads(line).get('intent', '')))
    items = list(set(items))

print("正在编码商品库...")
item_embeddings = retriever.encode(items, convert_to_tensor=True, show_progress_bar=False)

# --- 3. 加载 Vanilla SFT 基线模型 ---
checkpoints = [d for d in os.listdir(OUTPUT_DIR) if d.startswith("checkpoint")]
latest_ckpt = sorted(checkpoints, key=lambda x: int(x.split("-")[-1]))[-1]
ckpt_path = os.path.join(OUTPUT_DIR, latest_ckpt)

print(f"正在加载基线模型权重 (Baseline): {ckpt_path}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token

# 加载底座并挂载 LoRA
base_model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, torch_dtype=torch.bfloat16, device_map="cuda")
model = PeftModel.from_pretrained(base_model, ckpt_path)
model.eval()

# --- 4. 开始端到端 RAG 评测 ---
hr_list, ndcg_list, ild_list = [], [], []

with open(TEST_FILE, 'r', encoding='utf-8') as f:
    test_data = [json.loads(line) for line in f]

for item in tqdm(test_data, desc="Evaluating Baseline (Full)"):
    history = item['history']
    target = item.get('target_item', item.get('intent', ''))
    
    prompt = f"User's recent click history: {history}. Guess the exact specific item category they will buy next:"
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    
    with torch.no_grad():
        # 标准文本生成，不包含任何外挂向量
        outputs = model.generate(
            **inputs, 
            max_new_tokens=15, 
            temperature=0.3, 
            do_sample=True, 
            pad_token_id=tokenizer.eos_token_id
        )
        
        # 仅截取新生成的部分作为意图
        generated_tokens = outputs[0][inputs.input_ids.shape[1]:]
        generated_intent = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
        
        # RAG 检索层
        intent_emb = retriever.encode(generated_intent, convert_to_tensor=True)
        cos_scores = util.cos_sim(intent_emb, item_embeddings)[0]
        top_results = torch.topk(cos_scores, k=10)
        
        retrieved_indices = top_results[1].tolist()
        retrieved_items = [items[idx] for idx in retrieved_indices]
        retrieved_embs = item_embeddings[retrieved_indices]
        
        hr_list.append(calculate_hr_at_k(retrieved_items, target, k=10))
        ndcg_list.append(calculate_ndcg_at_k(retrieved_items, target, k=10))
        ild_list.append(calculate_ild(retrieved_embs))

print("\n" + "="*40)
print("Baseline (Vanilla SFT) - 全量测试集最终评测指标")
print("="*40)
print(f"HR@10:   {np.mean(hr_list):.4f}")
print(f"NDCG@10: {np.mean(ndcg_list):.4f}")
print(f"ILD@10:  {np.mean(ild_list):.4f}")
print("="*40)
