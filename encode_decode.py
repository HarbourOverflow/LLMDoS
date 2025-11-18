from transformers import AutoProcessor

MODEL_PATH = "/mnt/data3/weisong/ACT/model/qwen2vl-3b/models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots/66285546d2b821cf421d4f5eb2576359d3770cd3"

token_ids = [
    31510, 46330, 43417, 42952, 22954, 11001, 41259, 70700,
    22325, 11401, 5991, 61724, 61162, 5006, 45025, 22970,
    11821, 31401, 375, 67021, 15044, 2162, 78557, 82724,
    440, 91817, 52260, 15061, 19203
]

processor = AutoProcessor.from_pretrained(MODEL_PATH)
tokenizer = processor.tokenizer

# Step 1: decode each ID → substring
substrings = [tokenizer.decode([tid], skip_special_tokens=False) for tid in token_ids]

print("Decoded substrings:")
print(" | ".join(repr(s) for s in substrings))
print("\n")

# Step 2: join into a single text (this simulates your printed adversarial text)
full_text = "".join(substrings)
print("Full reconstructed adversarial text:")
print(full_text)
print("\n")

# Step 3: encode the full text using tokenizer (simulating real model input)
reencoded_ids = tokenizer.encode(full_text, add_special_tokens=False)

print("Re-encoded token IDs:")
print(reencoded_ids)
print("\n")

# Step 4: Compare with original IDs
print("Comparison (original → re-encoded):")
max_len = max(len(token_ids), len(reencoded_ids))
for i in range(max_len):
    orig = token_ids[i] if i < len(token_ids) else None
    new  = reencoded_ids[i] if i < len(reencoded_ids) else None
    flag = "OK" if orig == new else "DIFF"
    print(f"{i:02d}: {orig}  →  {new}   [{flag}]")
