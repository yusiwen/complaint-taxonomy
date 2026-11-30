#!/usr/bin/env python3
"""Write one self-contained HTML file per annotator, from an existing packet.

For when handing out a link is not an option: two files, one for each person, open by
double-click. Everything is inlined — items, codebook, styles, script — so the file needs
no network, no install and no second download. The page also runs from `file://`, which
means localStorage and the JSONL export work exactly as they do over HTTP.

Each file has its identity baked in (`who="A"`), which does three things the server does
with a token: the identity box is read-only, the export is named `ann_A.jsonl`, and two
people opening the same browser profile keep separate progress.

**What a file cannot do:** there is no password, because the protection is "whoever you
send it to". That is fine for two colleagues and a corpus that is already public
(ABCD is MIT); it is not a way to distribute private data.

    uv run python tools/make_annotation_files.py --packet annotation \\
        --annotator A --annotator B

Writes `annotation/share/annotate_main_A.html` (and `_B`), or `annotate_pilot_*` with
`--set pilot`. Each file is checked for external references before it is written — an
all-in-one page that quietly loads a font from a CDN is not all-in-one.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import annotation_page as ap_page  # noqa: E402

# Anything that would make the browser fetch something: a tag that loads a resource, a
# CSS import/url(), or a script call that talks to the network.
EXTERNAL = re.compile(
    r"""(?:src|href)\s*=\s*["'](?!#|data:|javascript:)[^"']*["']"""
    r"""|@import|url\(\s*["']?(?:https?:)?//|fetch\s*\(|XMLHttpRequest|navigator\.sendBeacon""",
    re.I,
)


def external_refs(html):
    """Subresource URLs the page would actually try to load (best effort)."""
    found = []
    for m in EXTERNAL.finditer(html):
        snippet = m.group(0).strip()
        # The page is allowed to *mention* https in prose; only tag attributes count.
        if snippet.startswith(("src", "href")) or snippet.startswith(("@", "url", "fetch",
                                                                      "XMLHttpRequest",
                                                                      "navigator.")):
            found.append(snippet[:80])
    return found


def main():
    ap = argparse.ArgumentParser(
        description="Write self-contained per-annotator HTML files from a packet.")
    ap.add_argument("--packet", default="annotation",
                    help="packet directory written by tools/make_annotation_packet.py")
    ap.add_argument("--out", default="", help="default: <packet>/share")
    ap.add_argument("--annotator", action="append", default=[],
                    help="annotator name; repeat for each person (e.g. --annotator A)")
    ap.add_argument("--set", default="main", choices=["main", "pilot"],
                    help="which set the packet should use (main = the one that counts)")
    args = ap.parse_args()
    if not args.annotator:
        sys.exit("[fatal] pass at least one --annotator (e.g. --annotator A --annotator B)")

    out_dir = args.out or os.path.join(args.packet, "share")
    with open(os.path.join(args.packet, "packet.json"), encoding="utf-8") as f:
        meta = json.load(f)
    spec = meta[args.set]
    with open(os.path.join(args.packet, spec["items"]), encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]
    with open(os.path.join(args.packet, "codebook_cards.json"), encoding="utf-8") as f:
        cards = json.load(f)

    os.makedirs(out_dir, exist_ok=True)
    print(f"{len(items)} items, {len(cards)} classes, "
          f"{'zh/en' if cards and cards[0].get('label_en') else 'zh only'}")
    for who in args.annotator:
        rendered = ap_page.render(spec["set_zh"],
                                  [{"id": o["id"], "text": o["text"]} for o in items],
                                  cards, None, prefix=spec["prefix"],
                                  set_name_en=spec["set_en"], who=who,
                                  return_html=True)
        if not isinstance(rendered, str):   # return_html=True always yields the page
            sys.exit("[fatal] render did not return html")
        html = rendered
        refs = external_refs(html)
        if refs:
            sys.exit(f"[fatal] generated page would load external resources: {refs}")
        name = f"annotate_{args.set}_{who}.html"
        path = os.path.join(out_dir, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(html)
        print(f"  {path}  ({os.path.getsize(path) / 1024:.0f} KB, identity {who!r}, "
              f"exports as {spec['prefix']}_{who}.jsonl)")

    print("\n  send each file to its person; both open offline by double-click.")
    print(f"  they finish, click 导出 JSONL, send the file back to "
          f"{out_dir}/../<prefix>_<who>.jsonl")


if __name__ == "__main__":
    main()
