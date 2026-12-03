#!/usr/bin/env python3
"""합본의 참고 문헌을 한글 붙여넣기용 HTML로 뽑는다. 2026-12-03 신설.

**왜.** 원고(마크다운)의 기울임 `*…*`와 이스케이프 `\\<…\\>`를 그대로 복사하면 한글에 별표·역슬래시가
글자로 들어간다(2026-12-03 PDF 검토: 참고 문헌 26개 항목에 `*` 52개, [22]에 `\\<pad\\>`).
여기서는 `*…*`를 기울임꼴(<i>)로, `\\<`·`\\>`를 꺾쇠로 바꾼 HTML을 만든다.
브라우저에서 열어 「복사」를 누르거나 전체 선택해 복사한 뒤 한글에 붙이면 기울임이 유지된다.

실행:
    python scripts/build_references_html.py            # → thesis_references_paste.html
"""

import html
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "thesis_full_draft.md"
OUT = ROOT / "thesis_references_paste.html"


def entries():
    text = SRC.read_text()
    sec = text[text.index("\n# 참고 문헌"):]
    sec = sec[:sec.index("\n# ", 5)]
    out = re.findall(r"^\[(\d+)\] (.+)$", sec, flags=re.M)
    nums = [int(n) for n, _ in out]
    if nums != list(range(1, len(nums) + 1)):
        raise SystemExit(f"참고 문헌 번호가 1부터 이어지지 않는다: {nums}")
    return out


def to_html(s):
    s = s.replace("\\<", "<").replace("\\>", ">")
    s = html.escape(s, quote=False)
    s = re.sub(r"\*(.+?)\*", r"<i>\1</i>", s)          # 마크다운 기울임 → <i>
    if "*" in s or "\\" in s:
        raise SystemExit(f"별표·역슬래시가 남았다: {s[:80]}")
    return s


def main():
    items = entries()
    rows = "\n".join(f'<p class="ref">[{n}] {to_html(t)}</p>' for n, t in items)
    OUT.write_text(f"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>참고 문헌 붙여넣기</title>
<style>
body {{ margin: 24px; background: #fff; color: #111; }}
.bar {{ font: 14px sans-serif; margin-bottom: 16px; }}
#refs {{ font-family: "Times New Roman", "Batang", serif; font-size: 10pt; line-height: 1.6; max-width: 46em; }}
.ref {{ margin: 0 0 4pt 0; padding-left: 2.2em; text-indent: -2.2em; overflow-wrap: anywhere; }}   /* 단어는 그대로, 긴 URL만 필요할 때 끊음 */
</style></head><body>
<div class="bar"><button onclick="cp(this)">복사</button> 참고 문헌 {len(items)}개 — 복사한 뒤 한글에 붙여 넣으면 기울임꼴이 유지된다(별표·역슬래시 없음).</div>
<div id="refs">
{rows}
</div>
<script>
async function cp(b) {{
  const el = document.getElementById("refs");
  try {{
    await navigator.clipboard.write([new ClipboardItem({{
      "text/html": new Blob([el.innerHTML], {{type: "text/html"}}),
      "text/plain": new Blob([el.innerText], {{type: "text/plain"}})}})]);
    b.textContent = "복사됨";
  }} catch (e) {{
    const r = document.createRange(); r.selectNodeContents(el);
    const s = getSelection(); s.removeAllRanges(); s.addRange(r); document.execCommand("copy");
    b.textContent = "복사됨(선택 영역)";
  }}
}}
</script>
</body></html>
""")
    print(f"참고 문헌 {len(items)}개 → {OUT.name}")


if __name__ == "__main__":
    main()
