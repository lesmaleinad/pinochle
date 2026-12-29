"""Prepare an allowlisted Play build, with no local configuration or room data."""
from pathlib import Path
from hashlib import sha256
import argparse
import shutil
import numpy as np

root=Path(__file__).resolve().parents[1]
dest=root/"online/dist"
assets=dest/"assets"
parser=argparse.ArgumentParser()
parser.add_argument("--qr",type=Path,required=True,help="qrcode-generator 1.4.4 qrcode.js")
parser.add_argument("--wasm",type=Path,default=root/".cache/matvec.wasm")
args=parser.parse_args()
assets.mkdir(parents=True,exist_ok=True)
shutil.copyfile(args.wasm,dest/"matvec.wasm")
for name in ("cards.js","score.js","play.js","play.css","style.css"):
    shutil.copyfile(root/"web"/name,assets/name)
shutil.copyfile(root/"online/pace.js",assets/"pace.js")
(assets/"qr.js").write_text(args.qr.read_text(encoding="utf8")+"\nexport default qrcode;\n",encoding="utf8")
html=(root/"web/play.html").read_text(encoding="utf8")
html=html.replace('<html lang="en">','<html lang="en" data-online>').replace('<a href="/">Training</a>',"")
html=html.replace('maxlength="6" minlength="6"','maxlength="10" minlength="10"').replace('href="/play"','href="/"')
start=html.index("<script>")+8
end=html.index("</script>",start)
(assets/"theme.js").write_text(html[start:end],encoding="utf8")
html=html[:start-8]+'<script src="/theme.js">'+html[end:]
html=html.replace('onclick="this.parentElement.close()"','data-dismiss').replace('onclick="this.closest(\'dialog\').close()"','data-dismiss')
with (assets/"play.css").open("a",encoding="utf8") as css:
    css.write('\n.picker{grid-template-columns:1fr}.qr svg{display:block;width:100%}#code{letter-spacing:.04em}#defaultBot,.chair .picker{max-width:165px}\n')
# Prevent reloads from mixing cached modules from different releases.
def versioned(name):
    return name+"?v="+sha256((assets/name).read_bytes()).hexdigest()[:12]

client=(root/"online/online.js").read_text(encoding="utf8")
(assets/"online.js").write_text(client.replace("./pace.js","./"+versioned("pace.js")),encoding="utf8")
play=(assets/"play.js").read_text(encoding="utf8")
for name in ("cards.js","score.js","online.js"):
    play=play.replace("./"+name,"./"+versioned(name))
(assets/"play.js").write_text(play,encoding="utf8")
for name in ("play.js","play.css","style.css","theme.js"):
    html=html.replace("/"+name,"/"+versioned(name))
(assets/"index.html").write_text(html,encoding="utf8")
for file,name in [("Echo/model-0794.npz","echo-794"),("Population/model-0049.npz","pop-49")]:
    with np.load(root/"runs"/file,allow_pickle=False) as z:
        shapes=[(768,1024),(1024,),(1024,1024),(1024,),(1024,1024),(1024,),(1024,144),(144,),(16128,1024)]
        tensors=[z[f"arr_{i}"] for i in range(9)]
        if [t.shape for t in tensors]!=shapes or any(t.dtype!=np.float16 or not np.isfinite(t).all() for t in tensors):
            raise ValueError("Unexpected checkpoint")
        raw=b"".join(w.tobytes() for w in tensors)
        for i in (0,1):
            (assets/f"{name}-{i}.bin").write_bytes(raw[i*19549328:(i+1)*19549328])
print("Prepared Play and FP16 weights")
