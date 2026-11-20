"""Print the README's published-vs-generated table (HTML) from compare.csv."""
import csv
from pathlib import Path

rows = list(csv.DictReader(open(Path(__file__).resolve().parent / "compare.csv", encoding="utf-8")))
PANEL, METHODS = "(b) Precision", ["Bispectrum", "STFT", "CWT", "SDP", "Imposed Method"]
DOTS = [1, 10, 11, 40, 41, 50]
get = {(r["Method"], int(r["Dot"])): r for r in rows if r["Panel"] == PANEL}
print('<table>')
print('<tr><th rowspan="2">dot</th>' + "".join(f'<th colspan="2">{m}</th>' for m in METHODS) + '</tr>')
print('<tr>' + '<th>published</th><th>generated</th>' * len(METHODS) + '</tr>')
for k in DOTS:
    cells = "".join(f'<td>{float(get[(m, k)]["published"]):.5f}</td><td>{float(get[(m, k)]["generated"]):.5f}</td>' for m in METHODS)
    print(f'<tr><td>{k}</td>{cells}</tr>')
print('</table>')
