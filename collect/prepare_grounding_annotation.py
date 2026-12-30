"""Prepare an unrated, counterbalanced local packet for actual human review."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import shutil

from PIL import Image

from collect.grounding_dataset import file_hash, screenshot_hash, write_json
from collect.grounding_variants import create_variant


def prepare(args):
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Keep annotation versions separate")
    original = json.loads(Path(args.data).read_text(encoding="utf-8"))
    intents, origins = create_variant(original, "legacy_intent")
    order = list(range(len(original)))
    rng = random.Random(20261230)
    rng.shuffle(order)
    first = ["target"] * (len(order) // 2) + ["intent"] * (len(order) - len(order) // 2)
    rng.shuffle(first)
    packet = output / "packet"
    images = packet / "images"
    images.mkdir(parents=True)
    cases, key, blank = [], [], []
    for offset, index in enumerate(order):
        row, intent = original[index], intents[index]
        case_id = hashlib.sha256(f"annotation-v1:{row['id']}".encode()).hexdigest()[:12]
        before = images / f"{case_id}_before.jpg"
        shutil.copyfile(row["image"], before)
        with Image.open(before) as source_image:
            decoded = source_image.convert("RGB")
            if screenshot_hash(decoded) != row["image_sha256"] or list(decoded.size) != row["image_size"]:
                raise ValueError("Annotation screenshot changed since cohort freezing")
        after_source = Path(row["source"]) / f"{row['step'] + 1}.jpg"
        after = images / f"{case_id}_after.jpg"
        if after_source.is_file():
            shutil.copyfile(after_source, after)
        choices = {"target": row["instruction"], "intent": intent["instruction"]}
        a = first[offset]
        b = "intent" if a == "target" else "target"
        cases.append({"id": case_id, "before": before.relative_to(packet).as_posix(),
            "after": after.relative_to(packet).as_posix() if after_source.is_file() else None,
            "image_size": row["image_size"], "point": row["point_pixels"], "A": choices[a], "B": choices[b]})
        key.append({"case_id": case_id, "source_id": row["id"], "source_sha256": row["image_sha256"],
                    "A": a, "B": b, "intent_origin": intent["instruction_origin"]})
        blank.append({"case_id": case_id, "rater_id": "", "rater_is_author": "", "A_supported": "",
                      "B_supported": "", "A_ambiguous": "", "B_ambiguous": "", "transition_visible": "", "notes": ""})
    with (packet / "ratings_blank.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(blank[0]))
        writer.writeheader()
        writer.writerows(blank)
    write_json(output / "assignment_key.json", key)
    write_json(output / "preparation_manifest.json", {"status": "materials_prepared_not_rated", "cases": len(cases),
        "generator_sha256": file_hash(Path(__file__)),
        "source_sha256": file_hash(args.data), "intent_sources": origins, "actual_human_ratings": 0,
        "note": "A/B sources and model scores are hidden from the viewing packet; this is not completed human evaluation."})
    serialized = json.dumps(cases, ensure_ascii=False).replace("<", "\\u003c")
    html = '''<!doctype html><meta charset="utf-8"><title>局部语言与点击核验</title>
<style>body{max-width:1050px;margin:30px auto;font:16px system-ui}article{border-top:1px solid #aaa;padding:20px 0}figure{display:inline-block;vertical-align:top;margin:8px;position:relative}img{width:280px}svg{position:absolute;left:0;top:0;width:280px;height:100%;pointer-events:none}p{max-width:850px}</style>
<h1>局部语言与点击核验：空白材料</h1><p>请独立填写 ratings_blank.csv。分别判断 A/B 指令与标记点击和可见界面是否对应：yes / no / uncertain。无法从证据确认的后续效果，不要推定成功。不得把这些判断解释为完整任务完成。请保留所有不确定和分歧。</p><main></main>
<script>const cases=CASES;const main=document.querySelector('main');for(const c of cases){const card=document.createElement('article');const title=document.createElement('h2');title.textContent=c.id;card.append(title);for(const label of ['A','B']){const p=document.createElement('p');p.textContent=label+': '+c[label];card.append(p)}const f=document.createElement('figure');const img=document.createElement('img');img.src=c.before;img.alt='动作前画面';f.append(img);const ns='http://www.w3.org/2000/svg';const svg=document.createElementNS(ns,'svg');svg.setAttribute('viewBox','0 0 '+c.image_size.join(' '));const point=document.createElementNS(ns,'circle');point.setAttribute('cx',c.point[0]);point.setAttribute('cy',c.point[1]);point.setAttribute('r',Math.max(c.image_size[0]/35,8));point.setAttribute('fill','none');point.setAttribute('stroke','red');point.setAttribute('stroke-width','5');svg.append(point);f.append(svg);card.append(f);if(c.after){const after=document.createElement('img');after.src=c.after;after.alt='记录的后继画面';card.append(after)}else{const p=document.createElement('p');p.textContent='后继画面缺失；不得推定动作或任务成功。';card.append(p)}main.append(card)}</script>'''.replace("CASES", serialized)
    (packet / "index.html").write_text(html, encoding="utf-8")
    print(f"Prepared {len(cases)} unrated cases; actual human ratings remain zero")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
