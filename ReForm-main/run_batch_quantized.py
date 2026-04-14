import sys
import types
import json
import torch
import os
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

# =========================================================================
# 【拦截补丁：必须在最顶端第一行执行】
# =========================================================================
sys.modules['triton.ops'] = types.ModuleType('triton.ops')
mock_perf_model = types.ModuleType('triton.ops.matmul_perf_model')
mock_perf_model.early_config_prune = lambda *args, **kwargs: (lambda x: x)
mock_perf_model.estimate_matmul_time = lambda *args, **kwargs: 0
sys.modules['triton.ops.matmul_perf_model'] = mock_perf_model

# =========================================================================
# 资源隔离与环境配置
# =========================================================================
os.environ["BNB_CUDA_VERSION"] = "121"
os.environ["CUDA_VISIBLE_DEVICES"] = "4"

def run_batch_inference():
    torch.manual_seed(42)
    model_name = "GuoxinChen/ReForm-8B"
    
    print(f"Loading tokenizer from {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16, 
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4"
    )
    
    print("Loading model in 4-bit... This may take a moment.")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quantization_config,
        device_map="cuda:0" 
    )

    # 读取官方的 AIME 2025 测试集
    data_path = "./data/test/aime2025.jsonl"
    output_path = "./aime2025_results.jsonl"
    
    print(f"Reading dataset from {data_path}...")
    with open(data_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        
    print(f"Total problems found: {len(lines)}")
    
    # 打开输出文件准备写入
    with open(output_path, 'w', encoding='utf-8') as out_f:
        # 为了演示，我们先只跑前 3 题测试一下管道。如果没问题，你可以把 [:3] 去掉跑全量。
        for i, line in enumerate(lines):
            data = json.loads(line)
            
            # 注意：不同的 jsonl 键名可能不同，一般是 'problem', 'question' 或 'prompt'
            # 这是一个防御性读取，确保能抓到题目文本
            problem_text = data.get('problem', data.get('question', data.get('text', str(data))))
            
            # 组装 Prompt (如果你知道官方有特定的 prompt template，可以在这里修改)
            prompt = f"Think step by step to translate the mathematical problem in natural language to Lean 4, and verify the consistency.\n{problem_text}"
            
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            
            print(f"\n--- Generating for Problem {i+1} ---")
            outputs = model.generate(
                **inputs, 
                max_new_tokens=1024, # 依然控制长度防爆显存
                do_sample=False
            )
            
            input_length = inputs["input_ids"].shape[1]
            response = tokenizer.decode(outputs[0][input_length:], skip_special_tokens=True)
            
            # 将结果写回 JSONL
            data['model_output'] = response
            out_f.write(json.dumps(data, ensure_ascii=False) + '\n')
            print(f"Problem {i+1} done. Output saved.")

    print(f"\nBatch processing complete. Check {output_path}")

if __name__ == "__main__":
    run_batch_inference()