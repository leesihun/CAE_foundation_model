"""Copy everything the B300 nodes need into one folder: python make_bundle.py [<out folder>] [--data <pack>] (default output/b300_ucae).
The data file (joint_store.py pack) is not copied: put it next to the scripts as data/ucae_data.h5. With --data its number of training
sets is written into common.txt (--require): a run with another file, or one with fewer sets, stops at once.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
CODE = ["model.py", "data.py", "preprocess.py", "h5data.py", "joint_data.py", "joint_store.py", "joint_model.py", "recipe.py", "joint_train.py", "joint_eval.py", "joint_table.py",
        "joint_registry.json", "joint_published.json"]
TOP = ["run_node.sh", "run_135.sh", "run_136.sh", "stop.sh", "brief.py", "combine.py", "arms.txt", "common.txt", "evals.txt", "README.md"]


def main(out, data=None):
    more = ""
    if data:
        sys.path.insert(0, SRC)
        import joint_store
        reg = json.load(open(os.path.join(SRC, "joint_registry.json"), encoding="utf-8"))["datasets"]
        n = sum(reg[k]["role"] == "train" for k in joint_store.names(data))
        more = f"--require {n}\n"
    os.makedirs(os.path.join(out, "code"), exist_ok=True)
    os.makedirs(os.path.join(out, "data"), exist_ok=True)
    md5 = {}
    for d, files, to in ((SRC, CODE, "code"), (HERE, TOP, "")):
        for f in files:
            b = open(os.path.join(d, f), "rb").read()
            if f.endswith((".sh", ".py", ".txt", ".md", ".json")):
                b = b.replace(b"\r\n", b"\n")                       # bash on Linux does not read CRLF
            if f == "common.txt":
                b += more.encode()
            p = os.path.join(out, to, f)
            open(p, "wb").write(b)
            md5[os.path.join(to, f).replace("\\", "/")] = hashlib.md5(b).hexdigest()
    json.dump(md5, open(os.path.join(out, "code", "files.json"), "w"), indent=1)
    # nothing may be missing: import the code from the bundle alone
    r = subprocess.run([sys.executable, "-c", "import sys; sys.path[:0] = [sys.argv[1]]; sys.path = [p for p in sys.path if 'ucae_v1' not in p]; "
                        "import joint_train, joint_eval; print('imports from', joint_train.__file__)", os.path.join(out, "code")],
                       capture_output=True, text=True, cwd=out)
    print(r.stdout.strip() or r.stderr[-800:])
    if r.returncode:
        raise SystemExit("the bundle is not complete")
    shutil.rmtree(os.path.join(out, "code", "__pycache__"), ignore_errors=True)
    print(f"{out}: {len(md5)} files")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default=os.path.join(SRC, "..", "..", "output", "b300_ucae"))
    ap.add_argument("--data")
    a = ap.parse_args()
    main(os.path.abspath(a.out), a.data)
