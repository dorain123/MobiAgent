"""Prepare separate offline grounding packets and score two returned files privately."""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import secrets
import shutil

from PIL import Image

from collect.grounding_dataset import file_hash, screenshot_hash, write_json


FIELDS = ["case_id", "judgment", "left", "top", "right", "bottom"]
NAVIGATION = {"contacts", "highlights", "fix & manage", "files", "to-do", "quicknote", "more",
              "alarm", "clock", "timer", "stopwatch", "bedtime"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def collect_cases(groups):
    cases, batches = {}, []
    for group, folder in groups:
        folder = Path(folder)
        source = folder / "grounding_candidates.json"
        report = read_json(folder / "quality_report.json")
        rows = read_json(source)
        ids = [row["id"] for row in rows]
        if (not group.strip() or report["grounding_candidates_sha256"] != file_hash(source)
                or len(set(ids)) != len(rows) or len(rows) != report["unique_grounding_candidates"]
                or any(b["input"] == report["input_binding_sha256"] for b in batches)):
            raise ValueError("Invalid candidate export or repeated input batch")
        episode_ids = [r["episode_id"] for r in report["episodes"]]
        if (len(set(episode_ids)) != len(episode_ids) or len(episode_ids) != report["recorded_episodes"]
                or len(episode_ids) > report["planned_episodes"]):
            raise ValueError("Episode counts inconsistent")
        batches.append(dict(group=group, input=report["input_binding_sha256"], report=file_hash(folder / "quality_report.json"),
                            candidates=file_hash(source), planned=report["planned_episodes"], episodes=episode_ids))
        for row in rows:
            x, y = row["point_pixels"]
            with Image.open(row["image"]) as image:
                rgb = image.convert("RGB")
                if (screenshot_hash(rgb) != row["image_sha256"] or list(rgb.size) != row["image_size"]
                        or not all(type(v) in (int, float) and math.isfinite(v) for v in (x, y))
                        or not (0 <= x < rgb.width and 0 <= y < rgb.height)
                        or not row["instruction"].strip() or not row["source_episode_ids"]
                        or not set(row["source_episode_ids"]).issubset(episode_ids)):
                    raise ValueError("Invalid candidate evidence")
            data = {k: row[k] for k in ("image_sha256", "image_size", "instruction", "point_pixels")}
            if row["id"] not in cases:
                cases[row["id"]] = dict(**data, image=row["image"], origins=[])
            case = cases[row["id"]]
            if any(case[k] != value for k, value in data.items()):
                raise ValueError("Conflicting evidence for shared candidate ID")
            case["origins"].append(dict(batch=len(batches) - 1, group=group, app=row["app"],
                                        episodes=row["source_episode_ids"], description_source=row["description_source"],
                                        evidence=row["source_evidence_kinds"]))
    return cases, batches


def prepare(groups, output):
    cases, batches = collect_cases(groups)
    output.mkdir(parents=True)
    assignments = {}
    for label in ("A", "B"):
        packet = output / label
        packet.mkdir()
        order = list(cases)
        secrets.SystemRandom().shuffle(order)
        assignments[label] = {}
        public = []
        for candidate in order:
            case = cases[candidate]
            alias = secrets.token_hex(12)
            assignments[label][alias] = candidate
            dest = packet / f"{alias}.png"
            if label == "A":
                with Image.open(case["image"]) as image:
                    rgb = image.convert("RGB")
                    rgb.info.clear()
                    rgb.save(dest)
                case["clean_png"] = dest
            else:
                shutil.copyfile(case.pop("clean_png"), dest)
            public.append([alias, case["instruction"]])
        serialized = json.dumps(public, ensure_ascii=False).replace("<", "\\u003c")
        page = HTML.replace("CSV_HEADER", ",".join(FIELDS)).replace("REVIEW_ITEMS", serialized)
        (packet / "index.html").write_text(page, encoding="utf-8")
        with (packet / "blank.csv").open("x", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(FIELDS)
            writer.writerows([alias, "", "", "", "", ""] for alias in assignments[label])
    private = output / "private"
    write_json(private / "key.json", dict(batches=batches, cases=cases, assignments=assignments))
    write_json(private / "freeze.json", dict(generator=file_hash(__file__), unique_cases=len(cases),
               submitted_ratings=0, files={p.relative_to(output).as_posix(): file_hash(p)
                                           for p in output.rglob("*") if p.is_file()}))
    return len(cases)


def read_ratings(path, aliases, cases):
    ratings = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != FIELDS:
            raise ValueError("Invalid rating header")
        for row in reader:
            if len(row) != len(FIELDS) or row[0] not in aliases or aliases[row[0]] in ratings:
                raise ValueError("Unknown, duplicate or malformed case")
            alias, decision, *coords = row
            candidate = aliases[alias]
            box = None
            if decision == "yes":
                box = list(map(int, coords))
                left, top, right, bottom = box
                width, height = cases[candidate]["image_size"]
                if not (0 <= left < right <= width and 0 <= top < bottom <= height):
                    raise ValueError("Invalid or out-of-image box")
            elif decision not in ("", "no", "uncertain") or any(coords):
                raise ValueError("Only yes requires an acceptable box")
            ratings[candidate] = (decision or "missing", box)
    return ratings


def summarize(items, planned=None):
    counts = Counter(item["result"] for item in items)
    paired = [item for item in items if "missing" not in item["judgments"]]
    agreements = sum(item["judgments"][0] == item["judgments"][1] for item in paired)
    passed = [item for item in items if item["result"] == "pass"]
    v = None if counts["unknown"] else len(passed)
    return dict(U=len(items), N=planned, V=v, confirmed_pass=len(passed), confirmed_fail=counts["fail"],
                unknown=counts["unknown"], missing=len(items) - len(paired),
                uncertain=sum("uncertain" in item["judgments"] for item in items),
                paired=len(paired), disagreements=len(paired) - agreements,
                agreement=agreements / len(paired) if paired else None,
                V_per_N=v / planned if planned and v is not None else None,
                V_per_U=v / len(items) if items and v is not None else None,
                confirmed_non_navigation=sum(not i["navigation"] for i in passed),
                confirmed_unique_box_pairs=len({(i["pixels"], *map(tuple, i["boxes"])) for i in passed}))


def score(root, first, second):
    frozen = read_json(root / "private/freeze.json")
    if any(file_hash(root / path) != sha for path, sha in frozen["files"].items()):
        raise ValueError("Frozen review material changed")
    key = read_json(root / "private/key.json")
    cases = key["cases"]
    if first.samefile(second):
        raise ValueError("Two separately returned rating files required")
    ratings = [read_ratings(path, key["assignments"][label], cases)
               for path, label in zip((first, second), ("A", "B"))]
    details = {}
    for candidate, case in cases.items():
        judgments, boxes = zip(*(r.get(candidate, ("missing", None)) for r in ratings))
        x, y = case["point_pixels"]
        hits = [None if box is None else box[0] <= x < box[2] and box[1] <= y < box[3] for box in boxes]
        if "missing" in judgments or "uncertain" in judgments:
            result = "unknown"
        else:
            result = "pass" if all(hits) else "fail"
        details[candidate] = dict(judgments=judgments, boxes=boxes, hits=hits, result=result,
                                  pixels=case["image_sha256"],
                                  navigation=" ".join(case["instruction"].lower().split()) in NAVIGATION)
    groups = {}
    for group in dict.fromkeys(b["group"] for b in key["batches"]):
        members = [details[k] for k, c in cases.items() if any(o["group"] == group for o in c["origins"])]
        batches = [b for b in key["batches"] if b["group"] == group]
        groups[group] = summarize(members, sum(b["planned"] for b in batches))
        groups[group]["recorded"] = sum(len(b["episodes"]) for b in batches)
    return dict(freeze_sha256=file_hash(root / "private/freeze.json"),
                ratings_sha256=[file_hash(first), file_hash(second)], groups=groups,
                pooled=summarize(list(details.values())), details=details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("prepare")
    build.add_argument("--group", nargs=2, action="append", required=True, metavar=("LABEL", "QUALITY_DIR"))
    build.add_argument("--output", type=Path, required=True)
    analyze = commands.add_parser("score")
    analyze.add_argument("--root", type=Path, required=True)
    analyze.add_argument("--ratings", type=Path, nargs=2, required=True)
    analyze.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        print(json.dumps({"unique_cases": prepare(args.group, args.output), "submitted_ratings": 0}))
    else:
        result = score(args.root, *args.ratings)
        with args.output.open("x", encoding="utf-8") as output:
            json.dump(result, output, ensure_ascii=False, indent=2)
        print(json.dumps(result["pooled"]))


HTML = r'''<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>界面目标独立标注</title>
<style>
body{margin:2vh auto;width:min(94%,960px);font:16px/1.6 system-ui;color:#152c43;background:#f4f7fa}
main{display:flex;gap:3vw;align-items:start;justify-content:center;flex-wrap:wrap}
canvas{max-height:92vh;max-width:94vw;cursor:crosshair;touch-action:none;box-shadow:0 3px 14px #1233}
section{max-width:375px}button{margin:4px;padding:8px 12px;font:inherit;border:1px solid #abc;
border-radius:6px;cursor:pointer;background:white}button:disabled{opacity:.45}strong{color:#00624d}
#label{background:white;padding:16px;overflow-wrap:anywhere}#save{background:#164968;color:white}
</style><main><section><h2>界面目标独立标注</h2><div id="counter"></div><h3 id="label"></h3>
<p>只看本图和上述描述。目标是否可见、明确且唯一？若是，请在图上拖出紧贴目标的可接受点击区域，再点“是”。可重新拖框。没有对应目标或有多个合理目标选“否”，证据不足选“不确定”。</p>
<button id="yes" disabled>是</button><button id="no">否</button><button id="uncertain">不确定</button>
<button id="clear">清空</button><p>当前判断　<strong id="answer"></strong></p>
<button id="prev">上一条</button><button id="next">下一条</button><button id="save">导出 CSV</button>
<p>请独立作答。关闭或刷新网页会丢失未导出的结果。完成后导出并交回 CSV，勿修改文件中的编号。</p>
</section><canvas></canvas></main><script>
const rows=REVIEW_ITEMS.map(([id,text])=>({id,text,value:"",box:null}));
const el=id=>document.getElementById(id), c=document.querySelector("canvas"), ctx=c.getContext("2d");
let i=0, start=null, image, ready=false;
function update(){
 const row=rows[i]; el("counter").textContent=(i+1)+" / "+rows.length+"　已判 "+rows.filter(r=>r.value).length;
 el("answer").textContent=({yes:"是",no:"否",uncertain:"不确定"})[row.value]||"未判";
 el("prev").disabled=!i;el("next").disabled=i===rows.length-1;
 el("yes").disabled=!row.box;el("no").disabled=el("uncertain").disabled=!ready;
 if(!ready)return;
 ctx.drawImage(image,0,0);
 if(row.box){const [l,t,r,b]=row.box;ctx.strokeStyle="#ef3340";ctx.lineWidth=4;ctx.strokeRect(l,t,r-l,b-t)}
}
function show(){
 ready=false;start=null;c.width=1;el("label").textContent=rows[i].text;update();
 const img=new Image();image=img;
 img.onload=()=>{if(img!==image)return;c.width=img.width;c.height=img.height;ready=true;update()};
 img.src=rows[i].id+".png";
}
function xy(e){
 const r=c.getBoundingClientRect();
 return [[e.clientX-r.left,r.width,c.width],[e.clientY-r.top,r.height,c.height]]
 .map(([a,d,n])=>Math.max(0,Math.min(n,Math.round(a*n/d))));
}
c.onpointerdown=e=>{if(ready){c.setPointerCapture(e.pointerId);start=xy(e)}};
c.onpointermove=e=>{if(!start)return;
 const [x,y]=xy(e),[a,b]=start;rows[i].value="";
 rows[i].box=x===a||y===b?null:[Math.min(x,a),Math.min(y,b),Math.max(x,a),Math.max(y,b)];update()};
c.onpointerup=e=>{if(start)c.onpointermove(e);start=null};c.onpointercancel=()=>{start=null};
for(const v of ["yes","no","uncertain","clear"])el(v).onclick=()=>{
 rows[i].value=v==="clear"?"":v;if(v!=="yes")rows[i].box=null;update()};
el("prev").onclick=()=>{i--;show()};el("next").onclick=()=>{i++;show()};
el("save").onclick=()=>{
 const csv=["CSV_HEADER",...rows.map(r=>[r.id,r.value,...(r.value==="yes"?r.box:["","","",""])].join(","))].join("\r\n");
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([csv],{type:"text/csv"}));
 a.download="ratings-"+rows[0].id+".csv";a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)};
if(rows.length)show();else document.querySelector("main").textContent="没有待审样本";
</script></html>'''


if __name__ == "__main__":
    main()
