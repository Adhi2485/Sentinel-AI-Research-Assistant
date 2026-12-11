"""Check exact dependency pins against PyPI's public advisory metadata.

This checks known version advisories, not whether a vulnerability is exploitable
in Sentinel. Network, metadata, and installed-version errors fail the check.
Only package names and versions are sent to pypi.org; no project content is sent.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from importlib import metadata
import json
from pathlib import Path
import re
import sys
from urllib.request import Request, urlopen


def read_pins(path):
    pins = {}
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.partition("#")[0].strip()
        if not line:
            continue
        match = re.fullmatch(r"([A-Za-z0-9_.-]+)==([A-Za-z0-9_.+!-]+)", line)
        if not match:
            raise ValueError(f"{path}:{number}: expected an exact name==version pin")
        name, version = match.groups()
        name = re.sub(r"[-_.]+", "-", name).lower()
        if name in pins:
            raise ValueError(f"{path}:{number}: duplicate package {name}")
        pins[name] = version
    if not pins:
        raise ValueError(f"No dependency pins in {path}")
    return pins


def check_package(item, check_installed=False):
    name, version = item
    result = {"name": name, "version": version, "advisories": []}
    try:
        if check_installed and metadata.version(name) != version:
            raise ValueError(f"Installed version {metadata.version(name)} differs from pin")
        request = Request(
            f"https://pypi.org/pypi/{name}/{version}/json",
            headers={"User-Agent": "Sentinel-dependency-audit/1.0"},
        )
        with urlopen(request, timeout=30) as response:
            data = json.load(response)
        if data["info"]["version"] != version:
            raise ValueError("PyPI returned a different package version")
        if data["info"].get("yanked"):
            raise ValueError(f"Release is yanked: {data['info'].get('yanked_reason')}")
        # Require this field: malformed/incomplete metadata is not a clean audit.
        for advisory in data["vulnerabilities"]:
            if advisory.get("withdrawn"):
                continue
            result["advisories"].append({
                "id": advisory["id"],
                "aliases": advisory.get("aliases", []),
                "fixed_in": advisory.get("fixed_in", []),
                "url": advisory["link"],
            })
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--constraints", type=Path, default=Path(__file__).resolve().parents[1] / "constraints.txt")
    parser.add_argument("--check-installed", action="store_true")
    parser.add_argument("--output", type=Path, help="Optional JSON report path")
    args = parser.parse_args()
    try:
        pins = read_pins(args.constraints)
    except (OSError, ValueError) as exc:
        print(f"Dependency audit failed: {exc}", file=sys.stderr)
        return 2
    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(lambda item: check_package(item, args.check_installed), sorted(pins.items())))
    affected = [result for result in results if result["advisories"]]
    errors = [result for result in results if "error" in result]
    report = {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "source": "https://pypi.org/pypi/<package>/<version>/json",
        "packages_checked": len(results),
        "packages_with_advisories": len(affected),
        "errors": len(errors),
        "results": results,
    }
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Checked {len(results)} pinned versions: {len(affected)} packages with advisories; {len(errors)} errors.")
    for result in affected:
        print(f"{result['name']}=={result['version']}:")
        for advisory in result["advisories"]:
            print(f"  {advisory['id']}: {advisory['url']}")
    for result in errors:
        print(f"{result['name']}=={result['version']}: {result['error']}", file=sys.stderr)
    return 1 if affected or errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
