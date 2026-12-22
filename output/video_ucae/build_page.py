"""site/index.html from page.src.html + src/timeline2.js (chapters, transcript) + site/ucae.mp4 (size)."""
import html, json, pathlib, re

H = pathlib.Path(__file__).parent
TL = json.loads((H / "src/timeline2.js").read_text(encoding="utf8")[10:-1])
mmss = lambda t: f"{int(t)//60}:{int(t)%60:02d}"
cap = lambda s: re.sub(r"([a-z])_([a-z]+)", r"<i>\1</i><sub>\2</sub>", html.escape(s))
chaps, text = [], []
for s in TL:
    if s["chap"]:
        chaps.append(f'<button data-t="{s["s"]}">{s["chap"]}<small>{mmss(s["s"])}</small></button>')
        text.append(f"<h2>{s['chap']}</h2>")
    for c in s["cues"]:
        text.append(f'<button data-t="{c["t"]}"><small>{mmss(c["t"])}</small><span>{cap(" ".join(x[0] for x in c["caps"]))}</span></button>')
end = round(TL[-1]["e"])
R = {"CHAPS": "".join(chaps), "TEXT": "\n".join(text), "LEN": f"{int(end)//60}분 {int(end)%60}초",
     "MB": f'{(H/"site/ucae.mp4").stat().st_size/1e6:.1f}'}
p = (H / "page.src.html").read_text(encoding="utf8")
for k, v in R.items():
    assert "{{" + k + "}}" in p
    p = p.replace("{{" + k + "}}", v)
(H / "site/index.html").write_text(p, encoding="utf8")
print(len(p), R["LEN"], R["MB"])
