"""只读本地缓存，只输出汇总计数。"""
import argparse
import json
from collections import Counter
from pathlib import Path

from delta_rca.adapter import load_adapter
from . import audit_snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--telemetry-cache", type=Path, required=True)
    args = parser.parse_args()
    adapter = load_adapter(args.adapter)
    totals = Counter()
    for path in sorted(args.telemetry_cache.glob("session-*.json")):
        totals.update(audit_snapshot(json.loads(path.read_text(encoding="utf-8")), adapter))
    if not totals["series"]:
        parser.error("未找到可对账的双窗序列，请检查遥测缓存目录")
    print(json.dumps(totals, sort_keys=True))


if __name__ == "__main__":
    main()
