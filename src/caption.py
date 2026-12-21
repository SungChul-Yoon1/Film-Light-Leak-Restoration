"""자동 캡션(Qwen2.5-VL-7B-Instruct, F2_semantic과 같은 지시문·탐욕 디코딩). 사용: python caption.py 이미지 출력.json 모델경로"""
import sys, json, torch
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
PROMPT = """Describe the visible scene in this photograph.
Ignore light leaks, overexposure, discoloration, film damage and scanning artifacts.
Focus on visible objects, vegetation, architecture, spatial layout, perspective and background.
Do not invent objects hidden by damaged regions.
Return a single concise English caption containing fewer than 40 words."""
img, out, p = sys.argv[1:4]
proc = AutoProcessor.from_pretrained(p, use_fast=False)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(p, torch_dtype=torch.bfloat16, device_map={'': 'cuda:0'}, attn_implementation='sdpa').eval()
msg = [dict(role='user', content=[dict(type='image'), dict(type='text', text=PROMPT)])]
txt = proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
b = proc(text=[txt], images=[Image.open(img).convert('RGB')], return_tensors='pt').to('cuda')
with torch.inference_mode(): tok = model.generate(**b, max_new_tokens=96, do_sample=False)
cap = proc.decode(tok[0, b.input_ids.shape[1]:], skip_special_tokens=True).strip()
json.dump(dict(caption=cap, instruction=PROMPT), open(out, 'w'), ensure_ascii=False, indent=1); print('caption:', cap)
