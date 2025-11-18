#!/usr/bin/env python3
import torch
import argparse
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor


# 固定模型路径（你提供的）
MODEL_PATH = "/mnt/data3/weisong/ACT/model/qwen2vl-3b/models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots/66285546d2b821cf421d4f5eb2576359d3770cd3"


def load_model(device="cuda"):
    print(f"[+] Loading model from: {MODEL_PATH}")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.float16,
        device_map=device
    )
    processor = AutoProcessor.from_pretrained(MODEL_PATH)
    print("[+] Model loaded.")
    return model, processor


def parse_ids(id_string):
    """Convert a string '1 2 3 4' -> tensor([[1,2,3,4]])"""
    tokens = [int(x) for x in id_string.strip().split()]
    return torch.tensor([tokens], dtype=torch.long)


def run_attack(model, tokenizer, input_ids, device="cuda"):
    input_ids = input_ids.to(device)
    attention_mask = torch.ones_like(input_ids)

    print("\n[+] Running adversarial tokens...")
    with torch.no_grad():
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=1000,
            do_sample=False,
            repetition_penalty=1.05,
            return_dict_in_generate=True,
        )

    full_out = outputs.sequences[0]
    decoded = tokenizer.decode(full_out, skip_special_tokens=True)

    print("\n===== MODEL OUTPUT =====")
    print(decoded)
    print("========================\n")

    return decoded


def main():
    parser = argparse.ArgumentParser(description="Replay adversarial token attack")
    parser.add_argument("--ids", type=str, required=True,
                        help="Space-separated adversarial token ids")
    parser.add_argument("--device", type=str, default="cuda")

    args = parser.parse_args()

    # Load model (fixed path)
    model, processor = load_model(args.device)
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor

    # Parse input ids
    input_ids = parse_ids(args.ids)

    # Run DoS attack
    run_attack(model, tokenizer, input_ids, args.device)


if __name__ == "__main__":
    main()
