"""List and download the datasets in datasets.yaml into data/raw/<id>/.

Run from the model/ folder:
    python datasets/fetch.py list [malaria|breast_cancer|tuberculosis]
    python datasets/fetch.py get malaria_cells_kaggle busi
    python datasets/fetch.py get --all-scripted malaria      # every kaggle/url dataset of one disease

Only `kaggle` and `url` datasets download automatically. `manual` ones print the page to open.
Needs PyYAML (already a dsip dependency) and, for Kaggle, `pip install kaggle` plus ~/.kaggle/kaggle.json.
"""
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
RAW = HERE.parent / "data" / "raw"
CATALOGUE = yaml.safe_load((HERE / "datasets.yaml").read_text(encoding="utf-8"))
DISEASES = list(CATALOGUE)


def entries(disease=None):
    for d in DISEASES:
        if disease in (None, d):
            for e in CATALOGUE[d]:
                yield d, e


def cmd_list(disease=None):
    for d, e in entries(disease):
        print(f"{d:13} {e['id']:36} {e['method']:7} {e['access']:12} {e['page']}")


def download_url(e, dest):
    zpath = dest / (e["id"] + ".zip")
    print(f"downloading {e['url']}")
    with urllib.request.urlopen(urllib.request.Request(e["url"], headers={"User-Agent": "Mozilla/5.0"})) as r, open(zpath, "wb") as f:
        shutil.copyfileobj(r, f)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(dest)
    zpath.unlink()


def cmd_get(ids, all_scripted=None):
    todo = [(d, e) for d, e in entries() if e["id"] in ids or (all_scripted in (d, "all") and e["method"] in ("kaggle", "url"))]
    missing = set(ids) - {e["id"] for _, e in todo}
    if missing:
        sys.exit(f"unknown dataset id(s): {', '.join(sorted(missing))}  (try: python datasets/fetch.py list)")
    for d, e in todo:
        dest = RAW / e["id"]
        if e["method"] == "manual":
            print(f"[{e['id']}] manual download ({e['access']}): open {e['page']} and unzip into {dest}")
            continue
        dest.mkdir(parents=True, exist_ok=True)
        if e["method"] == "kaggle":
            subprocess.run(["kaggle", "datasets", "download", "-d", e["kaggle"], "-p", str(dest), "--unzip"], check=True)
        else:
            download_url(e, dest)
        print(f"[{e['id']}] done -> {dest}")
        if e.get("config"):
            print(f"    use with: dsip prepare -c {e['config']} --source {dest}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a or a[0] not in ("list", "get"):
        sys.exit(__doc__)
    if a[0] == "list":
        cmd_list(a[1] if len(a) > 1 else None)
    elif len(a) > 2 and a[1] == "--all-scripted":
        cmd_get([], a[2])
    else:
        cmd_get(a[1:])
