import json
import os
import pandas as pd
from datasets import load_dataset
from tqdm import tqdm

# 强行设置国内 HuggingFace 镜像加速下载
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

def build_real_dataset():
    print("⏳ 正在从 HuggingFace 国内镜像源下载 Amazon 2023 All_Beauty 数据集...")
    
    # 【关键修改】类别名称改为 'raw_review_All_Beauty'
    inter_dataset = load_dataset("McAuley-Lab/Amazon-Reviews-2023", "raw_review_All_Beauty", trust_remote_code=True)
    df_inter = inter_dataset["full"].to_pandas()
    
    # 【关键修改】类别名称改为 'raw_meta_All_Beauty'
    meta_dataset = load_dataset("McAuley-Lab/Amazon-Reviews-2023", "raw_meta_All_Beauty", split="full", trust_remote_code=True)
    df_meta = meta_dataset.to_pandas()
    
    print("🔄 正在清洗与合并数据...")
    df_inter = df_inter[['user_id', 'parent_asin', 'timestamp']]
    df_meta = df_meta[['parent_asin', 'title']].drop_duplicates(subset=['parent_asin'])
    
    # 截断长标题
    df_meta['title'] = df_meta['title'].apply(lambda x: ' '.join(str(x).split()[:15]) if pd.notnull(x) else "")
    
    df_merged = pd.merge(df_inter, df_meta, on='parent_asin', how='inner')
    df_merged = df_merged.sort_values(by=['user_id', 'timestamp'])
    
    print("📦 正在提取用户的历史交互序列...")
    user_groups = df_merged.groupby('user_id')['title'].apply(list)
    
    output_file = "real_amazon_beauty.jsonl"
    valid_count = 0
    
    with open(output_file, 'w', encoding='utf-8') as f:
        for user_id, seq in tqdm(user_groups.items(), total=len(user_groups)):
            if len(seq) >= 4:
                recent_seq = seq[-4:]
                history = recent_seq[:3]
                target = recent_seq[-1]
                
                if target.strip() == "" or any(h.strip() == "" for h in history):
                    continue
                    
                record = {
                    "history": str(history),
                    "target": target
                }
                f.write(json.dumps(record, ensure_ascii=False) + '\n')
                valid_count += 1
                
                # 提取 10000 条供后续实验
                if valid_count >= 10000:
                    break
                    
    print(f"\n✅ 数据集构建完成！")
    print(f"📁 成功生成 {valid_count} 条真实序列，保存在: {output_file}")

if __name__ == "__main__":
    build_real_dataset()