"""
City Simulator VLM Pipeline

1) Perception layer: object detection (YOLOv8/DETR), SAM segmentation, spatial relation extraction,
   enhanced caption generation (a compact scene-graph -> textual description).
2) Inference layer: assemble chain-of-thought style prompt, send to a VLM (example hooks for
   Qwen-VL / BLIP / HuggingFace pipelines). The code shows both a local/huggingface approach and a
   generic HTTP API call example for proprietary endpoints.
3) Decision layer: parse VLM text to extract final answer, ensemble multiple VLMs and vote.


"""

import os
import json
import math
from openai import OpenAI
from typing import List, Dict, Tuple, Any
from collections import Counter
# 调用 Qwen 大模型
client = OpenAI(
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

# ---------------------------- Perception Layer ---------------------------- #

def detect_objects_yolo(image_path: str) -> List[Dict[str, Any]]:
    """Detect objects using YOLOv8/Ultralytics API.
    Returns a list of detections: [{"label": str, "conf": float, "bbox": [x1,y1,x2,y2]}]
    Replace with DETR or another detector if you prefer.
    """
    from ultralytics import YOLO
    model = YOLO("yolov8n.pt")  # change to a heavier model or a custom checkpoint
    results = model(image_path)[0]

    detections = []
    for box, conf, cls in zip(results.boxes.xyxy.cpu().numpy(), results.boxes.conf.cpu().numpy(), results.boxes.cls.cpu().numpy()):
        detections.append({
            "label": results.names[int(cls)],
            "conf": float(conf),
            "bbox": [float(box[0]), float(box[1]), float(box[2]), float(box[3])]
        })
    return detections

def segment_with_sam(image_path: str) -> List[Dict[str, Any]]:
    """
    Segment regions using SAM, then assign semantic labels from YOLO detections.
    This combines SAM's fine segmentation with YOLO's object categories.
    Returns list of dicts: {"type": <label>, "area": int, "bbox": [x,y,w,h]}.
    """
    from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
    from PIL import Image
    import numpy as np

    # Step 1: run YOLO detection
    detections = detect_objects_yolo(image_path)  # [{"label": str, "conf": float, "bbox": [x1,y1,x2,y2]}]

    # Step 2: run SAM segmentation
    sam_checkpoint = os.environ.get("SAM_CHECKPOINT", "sam_vit_h_4b8939.pth")
    model_type = "vit_h"
    sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
    mask_generator = SamAutomaticMaskGenerator(sam)

    image = np.array(Image.open(image_path).convert("RGB"))
    masks = mask_generator.generate(image)

    h, w, _ = image.shape
    processed = []

    # Helper: compute IoU
    def iou(boxA, boxB):
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])
        interArea = max(0, xB - xA) * max(0, yB - yA)
        boxAArea = max(0, (boxA[2]-boxA[0])) * max(0, (boxA[3]-boxA[1]))
        boxBArea = max(0, (boxB[2]-boxB[0])) * max(0, (boxB[3]-boxB[1]))
        return interArea / float(boxAArea + boxBArea - interArea + 1e-6)

    # Step 3: assign YOLO label to each SAM mask
    for m in masks:
        mask = m['segmentation']
        area = mask.sum()
        x, y, w_box, h_box = m['bbox']
        bbox_sam = [x, y, x+w_box, y+h_box]

        best_label = "other"
        best_iou = 0.0
        for det in detections:
            bbox_det = det["bbox"]
            current_iou = iou(bbox_sam, bbox_det)
            if current_iou > best_iou and current_iou > 0.2:  # threshold
                best_iou = current_iou
                best_label = det["label"]

        processed.append({
            "type": best_label,
            "area": int(area),
            "bbox": [float(x), float(y), float(w_box), float(h_box)]
        })

    return processed

def compute_spatial_relations(detections: List[Dict[str, Any]]) -> List[Dict[str,str]]:
    """Compute simple spatial relations (left_of, right_of, above, below, inside) between detected objects.
    Returns list of relations like {"subject": label, "relation": "left_of", "object": label}
    """
    relations = []

    def center(b):
        x1,y1,x2,y2 = b
        return ((x1+x2)/2, (y1+y2)/2)

    for i, a in enumerate(detections):
        for j, b in enumerate(detections):
            if i == j: continue
            ca = center(a['bbox'])
            cb = center(b['bbox'])
            dx = cb[0] - ca[0]
            dy = cb[1] - ca[1]
            rel = None
            if abs(dx) > abs(dy):
                rel = 'right_of' if dx > 0 else 'left_of'
            else:
                rel = 'below' if dy > 0 else 'above'
            relations.append({"subject": a['label'], "relation": rel, "object": b['label']})
    return relations


def generate_enhanced_caption(detections: List[Dict[str, Any]], segments: List[Dict[str, Any]], relations: List[Dict[str,str]]) -> str:
    """Produce a richer textual description from detections, segments and relations.
    This is intentionally rule-based and compact; you can plug a learned captioning model here too.
    """
    parts = []
    # top objects: choose by confidence and area
    top_objs = sorted(detections, key=lambda x: -x.get('conf', 0))[:6]
    if top_objs:
        parts.append("Detected objects: " + ", ".join([f"{o['label']}({o['conf']:.2f})" for o in top_objs]))

    # segments summary
    seg_counts = Counter([s['type'] for s in segments])
    seg_desc = ", ".join([f"{k}:{v}" for k,v in seg_counts.items() if v>0])
    if seg_desc:
        parts.append("Segments: " + seg_desc)

    # spatial relation highlights (unique)
    if relations:
        sample_rels = relations[:8]
        parts.append("Relations: " + "; ".join([f"{r['subject']} {r['relation']} {r['object']}" for r in sample_rels]))

    # optional heuristics
    if any(s['type']=='road' for s in segments):
        parts.append("Large road area present in lower half of image")

    return " | ".join(parts)

# ------------------------------ Inference Layer -------------------------------- #

PROMPT_TEMPLATE = """
You are a vision-language reasoning assistant. You are given an enhanced image description and four text options (A/B/C/D).
Task: choose which option best describes the image. Show short chain-of-thought (1-3 concise steps) and then give final selection in format: "Answer: <LETTER>".

Enhanced description:
{enhanced}

Options:
A. {A}
B. {B}
C. {C}
D. {D}

Begin.
"""


def assemble_prompt(enhanced_description: str, options: List[str]) -> str:
    return PROMPT_TEMPLATE.format(enhanced=enhanced_description, A=options[0], B=options[1], C=options[2], D=options[3])


def call_vlm_hf(model_id: str, image_path: str, prompt: str, device: str = 'cpu') -> str:
    """Example wrapper to call a vision-language model using HuggingFace's transformers pipeline, if available.
    Replace this with the exact model invocation for Qwen-VL-Max or your chosen VLM.
    Returns the model's raw text output.
    """
    # This is intentionally generic; many VLMs expose a `generate` or `chat` interface that accepts image+text.
    from PIL import Image
    from transformers import AutoProcessor, AutoModelForCausalLM
    import torch

    # The exact code here depends on the model. Some VLMs need a VisionEncoder + LLM and a special chat wrapper.
    # Below is a *placeholder* example showing the intent: encode image and prompt, then generate.
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id)
    image = Image.open(image_path).convert('RGB')

    inputs = processor(images=image, text=prompt, return_tensors='pt').to(device)
    # Many models will use model.generate(**inputs) but details vary
    gen_kwargs = {"max_length": 512}
    outputs = model.generate(**inputs, **gen_kwargs)
    text = processor.decode(outputs[0], skip_special_tokens=True)
    return text


def call_vlm_api(api_url: str, api_key: str, image_path: str, prompt: str) -> str:
    """Generic HTTP API example. You must adapt to your chosen provider's API.
    Sends multipart/form-data with image + prompt, expects JSON with text field 'output'.
    """
    import requests
    files = {"image": open(image_path, 'rb')}
    data = {"prompt": prompt}
    headers = {"Authorization": f"Bearer {api_key}"}
    resp = requests.post(api_url, headers=headers, files=files, data=data, timeout=60)
    resp.raise_for_status()
    j = resp.json()
    return j.get('output', j.get('text', ""))

# ------------------------------- Decision Layer -------------------------------- #

import re

def parse_answer(text: str) -> str:
    """从模型输出中解析最终答案（A-D）"""
    if not text:
        return ""
    match = re.search(r"Answer\s*[:：]\s*([A-D])", text, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    return ""


def ensemble_vote(answers: List[str]) -> Tuple[str, Dict[str,int]]:
    """Given a list of letters (may contain empty strings), return majority vote and counts.
    If tie, pick highest-confidence by heuristic (first non-empty) — you can refine this.
    """
    counts = Counter([a for a in answers if a])
    if not counts:
        return ('', {})
    most_common = counts.most_common()
    top_count = most_common[0][1]
    top_candidates = [p for p,c in most_common if c==top_count]
    if len(top_candidates)==1:
        return (top_candidates[0], dict(counts))
    # tie-breaker: choose the one appearing earliest in answers list
    for a in answers:
        if a in top_candidates:
            return (a, dict(counts))
    return (top_candidates[0], dict(counts))

# ------------------------------- Orchestration -------------------------------- #

def run_pipeline(image_path: str, options: List[str], vlm_models: List[Dict[str,str]] = None) -> Dict[str,Any]:
    """High-level pipeline: perception -> inference (multiple VLMs) -> decision.
    vlm_models is a list like: [{"type":"hf","id":"model-id","device":"cuda"},
                                 {"type":"api","url":"https://...","key":...}]
    Returns a dict with intermediate outputs and final decision.
    """
    detections = detect_objects_yolo(image_path)
    segments = segment_with_sam(image_path)
    relations = compute_spatial_relations(detections)
    enhanced = generate_enhanced_caption(detections, segments, relations)
    prompt = assemble_prompt(enhanced, options)

    vlm_models = vlm_models or []
    raw_outputs = []
    parsed_answers = []

    for m in vlm_models:
        try:
            if m['type']=='hf':
                txt = call_vlm_hf(m['id'], image_path, prompt, device=m.get('device','cpu'))
            elif m['type']=='api':
                txt = call_vlm_api(m['url'], m['key'], image_path, prompt)
            elif m['type'] == 'qwen':  # ✅ DashScope Qwen
                model_name = m.get('model', 'qwen-plus')
                txt = query_vlm_qwen(prompt, model_name=model_name)
            else:
                raise ValueError(f"Unknown model type {m['type']}")
        except Exception as e:
            txt = f"<error calling model: {e}>"
        raw_outputs.append({'model': m, 'output': txt})
        parsed = parse_answer(txt)
        parsed_answers.append(parsed)

    final, counts = ensemble_vote(parsed_answers)

    return {
        'detections': detections,
        'segments': segments,
        'relations': relations,
        'enhanced_description': enhanced,
        'prompt': prompt,
        'raw_outputs': raw_outputs,
        'parsed_answers': parsed_answers,
        'final_answer': final,
        'vote_counts': counts
    }
def query_vlm_qwen(prompt: str, model_name: str = "qwen-plus") -> str:
    """
    调用阿里 DashScope 的 Qwen 模型
    输入: prompt (string)
    输出: 模型回复 (string)
    """

    completion = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": "You are a vision-language reasoning assistant."},
            {"role": "user", "content": prompt},
        ],
            # ⚠️ 如果换成 Qwen3 开源模型，要加上下面这一行：
            # extra_body={"enable_thinking": False},
    )
    # 提取模型输出
    return completion.choices[0].message.content.strip()

# ------------------------------- CLI / Example -------------------------------- #

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', required=True)
    parser.add_argument('--options', required=True, help='Path to JSON file with 4 strings: [A,B,C,D]')
    args = parser.parse_args()

    with open(args.options,'r',encoding='utf-8') as f:
        options = json.load(f)
    # example model list; replace with your deployed endpoints/models
  
    vlm_models = [
        {"type":"qwen","model":"qwen-plus"},  # ✅ DashScope Qwen
        # {"type":"hf","id":"your/qwen-vl-id","device":"cpu"}
    ]

    out = run_pipeline(args.image, options, vlm_models)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    

# python WeYoungCity_1.py --image Sample.png --options Options.json