import json
import re
import os

def extract_lean_code(input_jsonl, output_dir):
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Reading {input_jsonl} and extracting Lean 4 code...")
    
    success_count = 0
    total_count = 0
    
    with open(input_jsonl, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            total_count += 1
            data = json.loads(line)
            output_text = data.get('model_output', '')
            
            # 正则匹配 ```lean4 ... ``` 或 ```lean ... ``` 代码块
            match = re.search(r'```lean4?\n(.*?)```', output_text, re.DOTALL)
            
            if match:
                lean_code = match.group(1).strip()
                # 写入独立的 .lean 文件
                out_path = os.path.join(output_dir, f"aime2025_prob_{i+1}.lean")
                with open(out_path, 'w', encoding='utf-8') as out_f:
                    out_f.write(lean_code)
                print(f"[成功] 提取 Problem {i+1} -> {out_path}")
                success_count += 1
            else:
                print(f"[警告] Problem {i+1} 未找到标准的 Lean 代码块，可能被截断。")
                
    print(f"\n--- 统计结果 ---")
    print(f"提取成功: {success_count} / {total_count} 题")
    if success_count < total_count:
        print("审稿人提示：存在提取失败的题目，建议调大 max_new_tokens 后重新推理。")

if __name__ == "__main__":
    # 读取我们刚刚跑出来的全量 JSONL 文件
    extract_lean_code("aime2025_results.jsonl", "lean_outputs")