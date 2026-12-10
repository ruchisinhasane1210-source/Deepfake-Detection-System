"""One-off helper: replaces the hard-coded D:\\... paths in the project scripts with config.py.
Run once from the EDI folder:  python apply_config.py
Safe to re-run. Each changed file is listed; backups are not needed because git tracks the changes
(use `git diff` to review, `git checkout -- <file>` to undo)."""
import glob, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT_LINE = re.compile(r'^ROOT\s*=\s*r"[^"]*for-rerecorded".*$', re.M)
PQ_LITERAL = re.compile(r'r"[^"]*ASVspoof2021_train_mfcc\.parquet"')
PQ_ASSIGN = re.compile(r'^PARQUET\s*=\s*r"[^"]*ASVspoof2021_train_mfcc\.parquet".*$', re.M)

for path in sorted(glob.glob(os.path.join(HERE, "*.py"))):
    name = os.path.basename(path)
    if name in ("config.py", "apply_config.py"):
        continue
    with open(path, encoding="utf-8") as f:
        src = f.read()
    new = ROOT_LINE.sub("from config import DATA_ROOT as ROOT", src)
    if PQ_ASSIGN.search(new):
        new = PQ_ASSIGN.sub("from config import ASV_PARQUET as PARQUET", new)
    elif PQ_LITERAL.search(new):
        new = PQ_LITERAL.sub("ASV_PARQUET", new)
        new = "from config import ASV_PARQUET\n" + new
    if new != src:
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(new)
        print("updated", name)
