"""Print a notebook as code + markdown only (no outputs, no images).

  python tools/nb_code.py 05                 # by number prefix
  python tools/nb_code.py notebooks/05_eda.ipynb --cells 3-7
  python tools/nb_code.py 06 --outputs       # also show text outputs (truncated)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def resolve(arg):
    p = Path(arg)
    if p.exists():
        return p
    hits = sorted((ROOT / "notebooks").glob(f"{arg}_*.ipynb"))
    if not hits:
        sys.exit(f"no notebook found for '{arg}'")
    return hits[0]


def text_outputs(cell, limit=800):
    out = ""
    for o in cell.get("outputs", []):
        if o.get("output_type") == "stream":
            out += "".join(o.get("text", ""))
        elif o.get("output_type") in ("execute_result", "display_data"):
            out += "".join(o.get("data", {}).get("text/plain", ""))
        elif o.get("output_type") == "error":
            out += f"ERROR {o.get('ename')}: {o.get('evalue')}"
    return out[:limit] + (" ...[truncated]" if len(out) > limit else "")


def main():
    args = sys.argv[1:]
    if not args:
        sys.exit(__doc__)
    nb = json.load(open(resolve(args[0]), encoding="utf-8"))
    lo, hi = 1, 10 ** 6
    if "--cells" in args:
        a, b = args[args.index("--cells") + 1].split("-")
        lo, hi = int(a), int(b)
    show_out = "--outputs" in args
    n = 0
    for c in nb["cells"]:
        n += 1
        if not lo <= n <= hi:
            continue
        src = "".join(c["source"])
        if c["cell_type"] == "markdown":
            print(f"[{n}] MD: " + " / ".join(src.strip().splitlines()[:2]))
        elif c["cell_type"] == "code":
            print(f"[{n}] CODE:\n{src}")
            if show_out and (t := text_outputs(c)):
                print(f"--- output ---\n{t}")
        print()


if __name__ == "__main__":
    main()