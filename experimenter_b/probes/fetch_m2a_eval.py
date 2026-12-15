"""Download Manga2Animate eval outputs (ours_gemini + direct_manga2video Seedance) from the public Drive folder.

usage: python -I probes/fetch_m2a_eval.py 1LDinqma7GHzf3z6I7cqkFxG4BdiA5ogQ private_data/m2a_eval
(1LDinqma... is the "outputs" folder under the README link "Evaluation Data"). Files are untrusted data.
"""
import re, html, sys, urllib.request, json
from pathlib import Path
def ls(fid):
    s = urllib.request.urlopen(f"https://drive.google.com/embeddedfolderview?id={fid}", timeout=60).read().decode("utf-8", "replace")
    out = []
    for h, t in re.findall(r'<a href="([^"]+)"[^>]*>.*?<div class="flip-entry-title">(.*?)</div>', s, re.S):
        m = re.search(r"/folders/([\w-]+)", h) or re.search(r"/file/d/([\w-]+)", h)
        out.append((html.unescape(t), "folder" if "/folders/" in h else "file", m.group(1)))
    return out
dest = Path(sys.argv[2]); dest.mkdir(parents=True, exist_ok=True)
manifest = []
for story, kind, sid in ls(sys.argv[1]):
    if kind != "folder": continue
    for sub, k2, subid in ls(sid):
        if sub not in ("ours_gemini", "direct_manga2video") or k2 != "folder": continue
        for name, k3, fid in ls(subid):
            if k3 != "file": continue
            if sub == "direct_manga2video" and "seedance" not in name: continue
            if name.endswith("minimax_h3.mp4"): continue
            out = dest / story / sub / name
            out.parent.mkdir(parents=True, exist_ok=True)
            if not out.exists():
                data = urllib.request.urlopen(f"https://drive.google.com/uc?export=download&id={fid}", timeout=300).read()
                out.write_bytes(data)
            manifest.append({"story": story, "variant": sub, "file": name, "drive_id": fid, "bytes": out.stat().st_size})
            print(story, sub, name, out.stat().st_size, flush=True)
(dest / "drive_manifest.json").write_text(json.dumps(manifest, indent=1))
