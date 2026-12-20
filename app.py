"""交通标志批量识别与人工复核工具。"""
import argparse, csv, json, time
from pathlib import Path
import cv2
import torch
import main as engine

def recognize(path, threshold):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError("无法读取图片")
    engine._init()
    tensor = engine._BASE(engine._bgr_to_pil(image)).unsqueeze(0).to(engine._DEVICE)
    start = time.perf_counter()
    with torch.inference_mode():
        logits = torch.stack([m(tensor) for m in engine._models]).mean(0)[0]
        probs = logits.softmax(0)
        values, indices = probs.topk(3)
    top = [{"label": engine._classes[int(i)], "confidence": round(float(v),6)} for v,i in zip(values,indices)]
    return {"file":str(path), "label":top[0]["label"], "confidence":top[0]["confidence"], "needs_review":top[0]["confidence"]<threshold, "seconds":round(time.perf_counter()-start,4), "top3":top}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path)
    parser.add_argument("--output",type=Path,default=Path("results"))
    parser.add_argument("--threshold",type=float,default=.8)
    args=parser.parse_args()
    if not 0<=args.threshold<=1: parser.error("threshold 必须在 0 和 1 之间")
    files=sorted(p for p in args.input.rglob("*") if p.suffix.lower() in {".png",".jpg",".jpeg",".bmp"}) if args.input.is_dir() else [args.input]
    if not files: parser.error("没有找到图片")
    torch.set_num_threads(4)
    rows=[]
    for path in files:
        try: rows.append(recognize(path,args.threshold))
        except (ValueError,OSError) as exc: rows.append({"file":str(path),"error":str(exc)})
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"predictions.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding="utf-8")
    with (args.output/"predictions.csv").open("w",encoding="utf-8-sig",newline="") as f:
        fields=["file","label","confidence","needs_review","seconds","error"]
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore"); writer.writeheader(); writer.writerows(rows)
    print(json.dumps({"total":len(rows),"review":sum(r.get("needs_review",False) for r in rows),"errors":sum("error" in r for r in rows),"output":str(args.output)},ensure_ascii=False))

if __name__=="__main__": main()
