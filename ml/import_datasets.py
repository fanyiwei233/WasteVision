"""Create an annotation starter CSV; review every row before training.
TrashNet cardboard -> paper; TACO maps only unambiguous material labels.
TACO crops are generated from instance boxes, skipping ambiguous materials.
Food and other require human-reviewed supplementary samples.
"""
import argparse,csv,json
from pathlib import Path
from PIL import Image,ImageOps
from ml.labels import CLASSES

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--trashnet",type=Path);p.add_argument("--taco",type=Path,help="Directory with annotations.json and batch folders")
    p.add_argument("--custom",type=Path,help="Directories named plastic,paper,metal,glass,food,other")
    p.add_argument("--output",type=Path,required=True);a=p.parse_args();rows=[]
    def add(path,label,group):rows.append([str(path.resolve()),label,group])
    ext={".jpg",".jpeg",".png",".webp",".bmp"}
    if a.trashnet:
        for folder,label in {"plastic":"plastic","paper":"paper","cardboard":"paper","metal":"metal","glass":"glass","trash":"other"}.items():
            for path in sorted((a.trashnet/folder).rglob("*")):
                if path.suffix.lower() in ext:add(path,label,"trashnet:"+str(path.relative_to(a.trashnet)))
    if a.custom:
        for label in CLASSES:
            for path in sorted((a.custom/label).rglob("*")):
                if path.suffix.lower() in ext:add(path,label,"custom:"+str(path.relative_to(a.custom)))
    if a.taco:
        # Group by original scene; for multiple classes in the scene group consistency
        # would require a scene-level multi-label split. Conservative default: keep
        # only scenes having one mapped material class.
        mapping={"Clear plastic bottle":"plastic","Other plastic bottle":"plastic","Plastic bottle cap":"plastic","Plastic cup":"plastic","Plastic lid":"plastic","Plastic film":"plastic","Glass bottle":"glass","Glass cup":"glass","Glass jar":"glass","Drink can":"metal","Food Can":"metal","Metal bottle cap":"metal","Aluminium foil":"metal","Normal paper":"paper","Paper bag":"paper","Magazine paper":"paper","Corrugated carton":"paper","Other carton":"paper","Food waste":"food"}
        doc=json.loads((a.taco/"annotations.json").read_text())
        cats={c["id"]:mapping.get(c["name"]) for c in doc["categories"]}
        imgs={i["id"]:i for i in doc["images"]}; grouped={}
        for item in doc["annotations"]:
            label=cats.get(item["category_id"])
            if label:grouped.setdefault(item["image_id"],[]).append((item,label))
        crop_dir=a.output.parent/"taco_crops";crop_dir.mkdir(parents=True,exist_ok=True)
        for image_id,items in grouped.items():
            if len({label for _,label in items})!=1:continue
            path=a.taco/imgs[image_id]["file_name"]
            try:
                with Image.open(path) as im:
                    im=ImageOps.exif_transpose(im).convert("RGB")
                    for item,label in items:
                        x,y,w,h=item["bbox"]
                        box=(max(0,int(x)),max(0,int(y)),min(im.width,int(x+w)),min(im.height,int(y+h)))
                        if box[2]-box[0]<64 or box[3]-box[1]<64:continue
                        out=crop_dir/f"{item['id']}.jpg";im.crop(box).save(out,quality=95);add(out,label,f"taco:{image_id}")
            except OSError:continue
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f);w.writerow(["path","label","group"]);w.writerows(rows)
    print(f"{len(rows)} candidate images; manually inspect labels, remove duplicates and group related shots before prepare.")
if __name__=="__main__":main()
