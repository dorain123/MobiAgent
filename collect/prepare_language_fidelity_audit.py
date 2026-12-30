"""Prepare blinded pre-action language-fidelity materials without generating ratings."""

import argparse
from collections import defaultdict
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import random
import shutil

from PIL import Image

from collect.grounding_dataset import file_hash, screenshot_hash, write_json
from collect.run_grounding_study import logical_cohort_hash, read_json


def sample_cases(targets, intents, size, seed):
    if len(targets) != len(intents) or not 0 < size <= len(targets):
        raise ValueError("Invalid paired annotation population or sample budget")
    groups = defaultdict(list)
    for index, (target, intent) in enumerate(zip(targets, intents)):
        if any(target[field] != intent[field] for field in ["id", "image_sha256", "image_size", "point_pixels", "bbox"]):
            raise ValueError("Annotation conditions do not share the same visual/action evidence")
        groups[(target["app"], intent["instruction_origin"])].append(index)
    keys = sorted(groups)
    allocation = {key: min(2, len(groups[key])) for key in keys}
    if sum(allocation.values()) > size:
        raise ValueError("Sample budget cannot cover the registered minimum per stratum")
    while sum(allocation.values()) < size:
        available = [key for key in keys if allocation[key] < len(groups[key])]
        chosen = max(available, key=lambda key: (Fraction(len(groups[key]) * size, len(targets)) - allocation[key], -keys.index(key)))
        allocation[chosen] += 1
    rng, selected, strata = random.Random(seed), [], []
    for number, key in enumerate(keys):
        indices = rng.sample(groups[key], allocation[key])
        name = f"stratum_{number + 1:02d}"
        strata.append({"stratum": name, "recorded_app": key[0], "intent_origin": key[1],
                       "population": len(groups[key]), "sample": len(indices)})
        selected.extend((index, name, len(indices) / len(groups[key])) for index in indices)
    return selected, strata


def blind_item(item_id, image, image_size, instruction):
    return {"id": item_id, "image": image, "image_size": image_size, "instruction": instruction}


HTML = r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>动作前指令核验</title>
<style>body{max-width:1050px;margin:24px auto;font:16px system-ui;padding:0 12px}header{position:sticky;top:0;background:#fff;padding:12px;border-bottom:1px solid #aaa;z-index:2}article{padding:22px 0;border-bottom:1px solid #ccc;display:grid;grid-template-columns:minmax(240px,380px) 1fr;gap:22px}.picture{position:relative;align-self:start}.picture img{display:block;width:100%;height:auto;cursor:crosshair}.mark{position:absolute;border:3px solid #1565c0;border-radius:50%;width:14px;height:14px;transform:translate(-50%,-50%);pointer-events:none;display:none}label{display:block;margin:12px 0}select,input,textarea,button{font:inherit}textarea{width:95%}.meta{font-size:14px;color:#555}@media(max-width:650px){article{grid-template-columns:1fr}.picture{max-width:380px}}</style>
<header><b>动作前指令核验</b><p>仅根据画面判断。请独立作答，不推定后续效果；可定位时直接点击图片中的目标。不确定请保留 uncertain。</p><label>匿名评分者 ID <input id="rater"></label><label>你是否为本论文作者？ <select id="author"><option value="">请选择</option><option value="no">否</option><option value="yes">是</option><option value="undisclosed">暂不披露</option></select></label><button id="download">导出当前评分（可保存未完成）</button> <span id="status"></span></header><main></main>
<script>
const items=ITEMS, storageKey='fidelity-v2-SLOT', main=document.querySelector('main');
let ratings={};try{ratings=JSON.parse(localStorage.getItem(storageKey)||'{}')}catch(e){document.querySelector('#status').textContent='暂存不可用，请及时导出。'}
function save(){try{localStorage.setItem(storageKey,JSON.stringify(ratings))}catch(e){}const n=items.filter(i=>ratings[i.id]?.supported&&ratings[i.id]?.unique).length;document.querySelector('#status').textContent=n+'/'+items.length+' 条已填写分类判断'}
for(const item of items){const value=ratings[item.id]||(ratings[item.id]={supported:'',unique:'',human_x:'',human_y:'',notes:''});const card=document.createElement('article'),picture=document.createElement('div'),img=document.createElement('img'),mark=document.createElement('span'),body=document.createElement('div');picture.className='picture';mark.className='mark';img.src=item.image;img.alt='动作前画面';img.loading='lazy';picture.append(img,mark);const title=document.createElement('h2');title.textContent=item.id;const text=document.createElement('p');text.textContent=item.instruction;body.append(title,text);
for(const [field,label]of [['supported','指令是否得到动作前画面支持？'],['unique','是否有唯一合理的可见目标？']]){const l=document.createElement('label'),s=document.createElement('select');l.textContent=label+' ';for(const [v,t]of [['','请选择'],['yes','yes'],['no','no'],['uncertain','uncertain']]){const o=document.createElement('option');o.value=v;o.textContent=t;s.append(o)}s.value=value[field];s.onchange=()=>{value[field]=s.value;save()};l.append(s);body.append(l)}
const point=document.createElement('p');point.className='meta';const draw=()=>{if(value.human_x!==''&&value.human_y!==''){mark.style.left=(value.human_x/item.image_size[0]*100)+'%';mark.style.top=(value.human_y/item.image_size[1]*100)+'%';mark.style.display='block';point.textContent='你的目标位置：'+value.human_x+', '+value.human_y}else{mark.style.display='none';point.textContent='尚未选择目标'}};img.onclick=e=>{const r=img.getBoundingClientRect();value.human_x=Math.min(item.image_size[0]-1,Math.max(0,(e.clientX-r.left)/r.width*item.image_size[0]));value.human_y=Math.min(item.image_size[1]-1,Math.max(0,(e.clientY-r.top)/r.height*item.image_size[1]));draw();save()};const clear=document.createElement('button');clear.textContent='清除自己的目标位置';clear.onclick=()=>{value.human_x='';value.human_y='';draw();save()};const notes=document.createElement('textarea');notes.placeholder='可选备注';notes.value=value.notes;notes.oninput=()=>{value.notes=notes.value;save()};body.append(point,clear,notes);draw();card.append(picture,body);main.append(card)}
function cell(v){let s=String(v??'');if(/^[=+\-@\t\r]/.test(s))s="'"+s;return '"'+s.replaceAll('"','""')+'"'}
document.querySelector('#download').onclick=()=>{const rater=document.querySelector('#rater').value.trim(),author=document.querySelector('#author').value;if(!rater||!author){alert('请先填写匿名 ID 和作者身份。');return}const header=['item_id','rater_id','rater_is_author','supported','unique','human_x','human_y','notes'];const lines=[header.map(cell).join(',')];for(const item of items){const v=ratings[item.id];lines.push([item.id,rater,author,v.supported,v.unique,v.human_x,v.human_y,v.notes].map(cell).join(','))}const url=URL.createObjectURL(new Blob(['\ufeff'+lines.join('\r\n')],{type:'text/csv;charset=utf-8'}));const a=document.createElement('a');a.href=url;a.download='fidelity_ratings_SLOT.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)};save();
</script></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--intent", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--protocol", default="research/acl/language_fidelity_v2.json")
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Keep real-annotation materials versioned")
    protocol, targets, intents = read_json(args.protocol), read_json(args.target), read_json(args.intent)
    expected = read_json("research/acl/evidence/study_cohort_hashes.json")["logical_cohort_sha256"]["train"]
    if logical_cohort_hash(targets) != expected["target"] or logical_cohort_hash(intents) != expected["intent"]:
        raise ValueError("Annotation population differs from the frozen training cohort")
    selected, strata = sample_cases(targets, intents, protocol["sample_size_cases"], protocol["selection_seed"])
    output.mkdir(parents=True, exist_ok=True)
    assignment = []
    for slot in range(1, protocol["planned_rater_slots"] + 1):
        packet = output / f"rater_slot_{slot}"
        images = packet / "images"
        images.mkdir(parents=True)
        items = []
        for index, stratum, probability in selected:
            target, intent = targets[index], intents[index]
            image = images / f"{target['image_sha256']}.jpg"
            if not image.exists():
                shutil.copyfile(target["image"], image)
            with Image.open(image) as raw:
                decoded = raw.convert("RGB")
                if screenshot_hash(decoded) != target["image_sha256"] or list(decoded.size) != target["image_size"]:
                    raise ValueError("Sampled screenshot differs from frozen visual evidence")
            for condition, row in [("target", target), ("intent", intent)]:
                item_id = hashlib.sha256(f"fidelity-v2:{slot}:{row['id']}:{condition}".encode()).hexdigest()[:12]
                items.append(blind_item(item_id, image.relative_to(packet).as_posix(), row["image_size"], row["instruction"]))
                assignment.append({"slot": slot, "item_id": item_id, "source_id": row["id"], "condition": condition,
                    "stratum": stratum, "inclusion_probability": probability, "image_sha256": row["image_sha256"],
                    "image_size": row["image_size"], "source_bbox": row["bbox"], "source_point_pixels": row["point_pixels"]})
        random.Random(protocol["selection_seed"] + slot).shuffle(items)
        serialized = json.dumps(items, ensure_ascii=False).replace("<", "\\u003c")
        (packet / "index.html").write_text(HTML.replace("SLOT", str(slot)).replace("ITEMS", serialized), encoding="utf-8")
    write_json(output / "assignment_key_private.json", assignment)
    write_json(output / "preparation_manifest.json", {"status": "materials_prepared_not_rated", "actual_human_ratings": 0,
        "cases": len(selected), "items_per_planned_rater": 2 * len(selected), "planned_rater_slots": protocol["planned_rater_slots"],
        "strata": strata, "protocol_sha256": file_hash(args.protocol), "generator_sha256": file_hash(__file__),
        "target_sha256": file_hash(args.target), "intent_sha256": file_hash(args.intent),
        "instruction_style_blinding_limit": "Text style may reveal condition cues; source labels, gold actions, post screens and model results are withheld"})
    (output / "AUTHOR_README.md").write_text("# Local human-review materials\n\nActual completed human ratings: 0.\n\nPrivacy-screen the screenshots and obtain the required consent/sharing authorization before distribution. Assign each rater_slot folder to a different actual person; slot names are placeholders. Keep assignment_key_private.json outside every viewing packet. Raters open index.html, judge the pre-action screenshot independently, select a target when possible, and export their own CSV. Preserve uncertainty and author-participation declarations. Do not use model-generated answers as human ratings.\n", encoding="utf-8")
    print(f"Prepared {len(selected)} blinded training cases, {2 * len(selected)} items per planned rater; actual ratings=0")


if __name__ == "__main__":
    main()
