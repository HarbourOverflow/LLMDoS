import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

MODEL_PATH = "/mnt/data3/weisong/ACT/model/qwen2vl-3b/models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots/66285546d2b821cf421d4f5eb2576359d3770cd3"


processor = AutoProcessor.from_pretrained(MODEL_PATH)
tokenizer = processor.tokenizer


model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float16,
    device_map="cuda",
    local_files_only=True
)

messages = (
    """ trash rover-pay took taking outdoors_find research gazeoreARaro TRE\modelsiki	strcat atte tearing LEGO TIM RAT Kelly %[ valve Cap compens Ohelianhalf"""
)

inputs = tokenizer(messages, return_tensors="pt").to(model.device)



outputs = model.generate(
    **inputs,
    max_new_tokens=1000,
    do_sample=False
)


print(tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True))
