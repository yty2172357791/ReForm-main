import asyncio
import json
import itertools
import random
from openai import AsyncOpenAI
from tqdm.asyncio import tqdm
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import warnings

warnings.filterwarnings("ignore")

# ==========================================
# 核心配置
# ==========================================
API_KEY = "sk-77bc5c5e8000408d8c298cbae00e8ff8"  #  Key
BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

MAX_CONCURRENT_REQUESTS = 6  # 踢掉了慢模型，并发可以稍微再提一点点

# 剔除 110B，只用 plus 和 coder
GENERATE_MODELS = [
    "qwen-plus",
    "qwen-coder-turbo"
]
gen_pool = itertools.cycle(GENERATE_MODELS)

REFINE_MODELS = [
    "qwen-plus"
]
ref_pool = itertools.cycle(REFINE_MODELS)

print("⏳ 加载双语 Embedding 验证器...")
embedder = SentenceTransformer('BAAI/bge-small-zh-v1.5', device='cpu')
print("加载完成！")

client = AsyncOpenAI(api_key=API_KEY, base_url=BASE_URL)
semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)

async def llm_call(prompt, model_name, temp=0.3, max_retries=3):
    for attempt in range(max_retries):
        async with semaphore:
            await asyncio.sleep(random.uniform(0.5, 1.0))
            try:
                response = await client.chat.completions.create(
                    model=model_name,
                    messages=[
                        # 【重大修复 1】System Prompt 换成纯英文，强制输出英文品类词
                        {"role": "system", "content": "You are an e-commerce intent extraction expert. Output ONLY the core product category in less than 5 English words. Do NOT output any explanations or punctuation."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=temp,
                    max_tokens=64,
                    timeout=15 # 设置 15 秒强制超时，防止假死
                )
                return response.choices[0].message.content.strip()
            except Exception as e:
                err_str = str(e)
                if "429" in err_str or "rate limit" in err_str.lower():
                    await asyncio.sleep(3)
                else:
                    # 简化错误日志输出
                    pass
    return None

def local_validator(intent_str, target_item):
    if not intent_str: return False, ""
    vecs = embedder.encode([intent_str, target_item])
    score = cosine_similarity(vecs[0].reshape(1, -1), vecs[1].reshape(1, -1))[0][0]
    
    if score > 0.65:
        return True, ""
    else:
        return False, f"Semantic mismatch (Score: {score:.2f}). Your generated intent '{intent_str}' does not cover the target item '{target_item}'."

async def process_item(history, target):
    gen_model = next(gen_pool)
    # 【重大修复 2】User Prompt 换成纯英文
    prompt_0 = f"User's recent click history: {history}. Guess the exact specific item category they will buy next:"
    intent_0 = await llm_call(prompt_0, gen_model, temp=0.1)
    if not intent_0: return None
    
    is_valid, err_msg = local_validator(intent_0, target)
    if is_valid:
        return {"history": history, "target": target, "intent": intent_0, "is_refined": False, "model": gen_model}
        
    ref_model = next(ref_pool)
    prompt_1 = f"History: {history}. Your previous guess '{intent_0}' was rejected because: {err_msg}. Please rethink and output a more accurate single item category in English:"
    intent_1 = await llm_call(prompt_1, ref_model, temp=0.6)
    if not intent_1: return None
    
    return {"history": history, "target": target, "intent": intent_1, "is_refined": True, "model": ref_model}

async def main():
    print("🚀 初始化完全体论文数据管线...")
    
    print("📂 正在加载真实 Amazon 数据集...")
    raw_data = []
    with open("real_amazon_beauty.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            raw_data.append(json.loads(line))
            
    print(f"✅ 成功加载 {len(raw_data)} 条真实序列！")
    
    # -----------------------------------------------------
    # 跑满 3445 条全部数据！
    # -----------------------------------------------------
    # raw_data = raw_data[:500] 
    
    print(f"⚡ 开始向阿里云发送请求 (本次处理全部 {len(raw_data)} 条，去喝杯咖啡吧)...")
    tasks = [process_item(item["history"], item["target"]) for item in raw_data]
    results = await tqdm.gather(*tasks)
    
    valid_results = [r for r in results if r is not None]
    refined_count = sum(1 for r in valid_results if r["is_refined"])
    
    out_file = "paper_ready_amazon_beauty.jsonl" 
    with open(out_file, "w", encoding="utf-8") as f:
        for res in valid_results:
            f.write(json.dumps(res, ensure_ascii=False) + "\n")
            
    print(f"\n🎉 论文真实基准数据印制完成！")
    print(f"📊 有效存活数据: {len(valid_results)} 条")
    if len(valid_results) > 0:
        print(f"🔄 学术级真实反思率: {refined_count / len(valid_results) * 100:.2f}%")
        print(f"💾 数据已妥善保存至: {out_file}")

if __name__ == "__main__":
    asyncio.run(main())