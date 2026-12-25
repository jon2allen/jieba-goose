#!/usr/bin/env python3
"""Fetch People's Daily RSS, convert it to sectioned text (`# People's Daily YYYY-MM-DD`
+ `## <title>`), and run `zhcorpus sections`.

Without any options, writes the sectioned text to a temporary directory
(removed on exit) and prints the `zhcorpus` output to the screen.
"""
# Usage:
#   # Write to a temp directory and print `zhcorpus sections` output to stdout:
#   python3 examples/people_rss_sections.py
#
#   # Adjust how many top concepts are shown per section (default: 5):
#   python3 examples/people_rss_sections.py --top 10
#
#   # Save people_daily_YYYY-MM-DD.txt and people_daily_sections_YYYY-MM-DD.txt to a folder:
#   python3 examples/people_rss_sections.py -o ./out --top 10
#
# Notes:
#   - Automatically runs `make -C <repo> zhcorpus` if `./zhcorpus/zhcorpus` is missing.
#   - With -o/--out-dir, output files are saved to that directory and only their
#     paths are printed (instead of dumping the full sections table to stdout).
import argparse
import html
import os
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZHCORPUS = os.path.join(ROOT, "zhcorpus", "zhcorpus")
RSS_URL = "https://feedx.net/rss/people.xml"


def clean_html(raw: str) -> str:
    txt = html.unescape(raw or "")
    txt = re.sub(r"<(script|style)\b[^>]*>.*?</\1>", "", txt, flags=re.S | re.I)
    txt = re.sub(r"<[^>]+>", "\n", txt)
    out = []
    for raw_line in txt.splitlines():
        l = re.sub(r"\s+", " ", raw_line).strip()
        if not l:
            continue
        if (
            l.startswith("http://paper.people.com.cn/")
            or l == "/enpproperty-->"
            or re.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}:0$", l)
            or l.startswith("人 民 网 版 权 所 有")
            or l.startswith("Copyright ©")
        ):
            break
        out.append(l)
    return "\n".join(out)


def fmt_date(pub: str) -> str:
    try:
        return parsedate_to_datetime(pub).strftime("%Y-%m-%d")
    except Exception:
        return pub.strip()[:10]


def run(out_dir: str | None, top: int):
    if not os.path.exists(ZHCORPUS):
        subprocess.run(["make", "-C", ROOT, "zhcorpus"], check=True)

    raw_xml = subprocess.check_output(
        ["curl", "-sLA", "hanzi-example/1.0", "--max-time", "15", RSS_URL]
    ).decode("utf-8", "ignore")
    items = ET.fromstring(raw_xml).findall(".//item")

    def write_and_analyze(target_dir: str, save_sections: bool):
        os.makedirs(target_dir, exist_ok=True)
        feed_date = fmt_date(items[0].findtext("pubDate") or "") if items else ""
        suffix = f"_{feed_date}" if feed_date else ""
        txt_path = os.path.join(target_dir, f"people_daily{suffix}.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            if feed_date:
                f.write(f"# People's Daily {feed_date}\n\n")
            for it in items:
                title = (it.findtext("title") or "").strip()
                body = clean_html(it.findtext("description") or "")
                f.write(f"## {title}\n\n{body}\n\n")

        cmd = [ZHCORPUS, "sections", txt_path, "--top", str(top)]
        if save_sections:
            sec_path = os.path.join(target_dir, f"people_daily_sections{suffix}.txt")
            res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            with open(sec_path, "w", encoding="utf-8") as f:
                f.write(res.stdout)
            print(f"Wrote {txt_path}")
            print(f"Wrote {sec_path}")
        else:
            subprocess.run(cmd, check=True)

    if out_dir:
        write_and_analyze(out_dir, save_sections=True)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            write_and_analyze(tmp, save_sections=False)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "-o",
        "--out-dir",
        help=(
            "directory to save people_daily_YYYY-MM-DD.txt and "
            "people_daily_sections_YYYY-MM-DD.txt (default: write to a temp "
            "directory and print zhcorpus output to stdout)"
        ),
    )
    ap.add_argument("--top", type=int, default=5, help="number of top concepts per section (default: 5)")
    args = ap.parse_args()
    run(args.out_dir, args.top)


if __name__ == "__main__":
    main()
