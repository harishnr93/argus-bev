#!/usr/bin/env python
"""Download the official KITTI object devkit, apply a minimal I/O-only patch and compile the evaluator.

    python scripts/build_kitti_devkit.py            # -> third_party/kitti_devkit/evaluate_object_offline

The KITTI source is not part of this repository (third_party/ is git-ignored). The patch changes ONLY how
files are found and what is written, never the evaluation algorithm:
  1. ground-truth dir, result dir and a frame-list file come from the command line
     (the server version hard-codes data/object/label_2, results/<sha>/data and frames 000000-007517);
  2. gnuplot / ps2pdf / pdfcrop calls are removed (the precision tables in stats_*.txt and plot/*.txt stay);
  3. the "rm -r results/<sha>" on failure and the e-mail notification are removed.
Every replacement is asserted to match exactly once, so a changed upstream file fails loudly.
Then AP is computed from the 41-point precision curves exactly as the benchmark does:
AP|R40 = mean(precision[1:41]) (recall 1/40 ... 1), AP|R11 = mean(precision[0:41:4]) (recall 0, 0.1, ... 1).
"""

from __future__ import annotations

import hashlib
import io
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEST = REPO_ROOT / "third_party" / "kitti_devkit"
URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/devkit_object.zip"

PATCHES = [
    # 1. command-line directories and frame list
    ("bool eval(string result_sha,Mail* mail){",
     "bool eval(string gt_dir_arg, string result_dir_arg, vector<string> frames, Mail* mail){"),
    ('  string gt_dir         = "data/object/label_2";\n  string result_dir     = "results/" + result_sha;',
     "  string gt_dir         = gt_dir_arg;\n  string result_dir     = result_dir_arg;"),
    ('  system(("mkdir " + plot_dir).c_str());', '  system(("mkdir -p " + plot_dir).c_str());'),
    ("  for (int32_t i=0; i<N_TESTIMAGES; i++) {\n\n    // file name\n    char file_name[256];\n    sprintf(file_name,\"%06d.txt\",i);",
     "  for (size_t i=0; i<frames.size(); i++) {\n\n    // file name\n    char file_name[256];\n    sprintf(file_name,\"%s.txt\",frames[i].c_str());"),
    # 2. no plotting tools: keep the .txt tables only
    ("    // run gnuplot => create png + eps\n    sprintf(command,\"cd %s; gnuplot %s\",dir_name.c_str(),(file_name + \".gp\").c_str());\n    system(command);",
     "    // (patched: gnuplot call removed)"),
    ("  sprintf(command,\"cd %s; ps2pdf %s.eps %s_large.pdf\",dir_name.c_str(),file_name.c_str(),file_name.c_str());\n  system(command);\n"
     "  sprintf(command,\"cd %s; pdfcrop %s_large.pdf %s.pdf\",dir_name.c_str(),file_name.c_str(),file_name.c_str());\n  system(command);\n"
     "  sprintf(command,\"cd %s; rm %s_large.pdf\",dir_name.c_str(),file_name.c_str());\n  system(command);",
     "  // (patched: ps2pdf / pdfcrop calls removed)"),
]
MAIN_OLD_START = "int32_t main (int32_t argc,char *argv[]) {"
MAIN_NEW = r'''int32_t main (int32_t argc,char *argv[]) {
  // (patched) usage: evaluate_object_offline gt_dir result_dir frame_list.txt
  if (argc!=4) {
    cout << "Usage: ./evaluate_object_offline gt_label_dir result_dir frame_list.txt" << endl;
    return 1;
  }
  vector<string> frames;
  FILE *fl = fopen(argv[3], "r");
  if (!fl) { cout << "cannot read frame list" << endl; return 1; }
  char buf[256];
  while (fscanf(fl, "%255s", buf) == 1) frames.push_back(string(buf));
  fclose(fl);
  Mail *mail = new Mail();
  bool ok = eval(argv[1], argv[2], frames, mail);
  delete mail;
  return ok ? 0 : 2;
}
'''


def main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    zpath = DEST / "devkit_object.zip"
    if not zpath.is_file():
        print(f"downloading {URL}")
        zpath.write_bytes(urllib.request.urlopen(URL, timeout=120).read())
    print("devkit_object.zip sha256", hashlib.sha256(zpath.read_bytes()).hexdigest())
    with zipfile.ZipFile(io.BytesIO(zpath.read_bytes())) as z:
        src = z.read("cpp/evaluate_object.cpp").decode()
        mail = z.read("cpp/mail.h").decode()
    for old, new in PATCHES:
        assert src.count(old) == 1, f"patch target not found exactly once: {old[:60]!r}"
        src = src.replace(old, new)
    i = src.index(MAIN_OLD_START)
    src = src[:i] + MAIN_NEW
    (DEST / "evaluate_object_offline.cpp").write_text(src)
    (DEST / "mail.h").write_text(mail)
    gxx = shutil.which("g++")
    if gxx is None:
        print("g++ not found", file=sys.stderr)
        return 1
    cmd = [gxx, "-O3", "-o", str(DEST / "evaluate_object_offline"), str(DEST / "evaluate_object_offline.cpp")]
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"built {DEST / 'evaluate_object_offline'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
