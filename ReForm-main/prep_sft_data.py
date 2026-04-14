import json
input_file = "paper_ready_amazon_beauty.jsonl"
output_file = "sft_data_with_uid.jsonl"
history_to_uid = {}
current_uid = 0
processed_data = []

with open(input_file, 'r', encoding='utf-8') as f:
    for line in f:
        item = json.loads(line)
        history_str = item['history']
        if history_str not in history_to_uid:
            history_to_uid[history_str] = current_uid
            current_uid += 1
        item['user_id'] = history_to_uid[history_str]
        processed_data.append(item)

with open(output_file, 'w', encoding='utf-8') as f:
    for item in processed_data:
        f.write(json.dumps(item, ensure_ascii=False) + '\n')
print(f"✅ current_uid: {current_uid}")
