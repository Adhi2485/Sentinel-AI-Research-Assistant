import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.audit_dependencies import check_package, read_pins


class DependencyAuditTests(unittest.TestCase):
    def test_pin_file_rejects_unpinned_or_duplicate_packages(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "constraints.txt"
            for text in ("package>=1.0\n", "package==1.0\npackage==2.0\n", "# empty\n"):
                path.write_text(text, encoding="utf-8")
                with self.assertRaises(ValueError):
                    read_pins(path)
            path.write_text("Example_Package==1.2.3 # comment\n", encoding="utf-8")
            self.assertEqual(read_pins(path), {"example-package": "1.2.3"})

    def check_metadata(self, data):
        response = io.BytesIO(json.dumps(data).encode())
        with patch("scripts.audit_dependencies.urlopen", return_value=response):
            return check_package(("example", "1.0"))

    def test_success_requires_explicit_advisory_metadata(self):
        data = {"info": {"version": "1.0"}, "vulnerabilities": []}
        self.assertNotIn("error", self.check_metadata(data))
        del data["vulnerabilities"]
        self.assertIn("error", self.check_metadata(data))

    def test_yanked_version_fails(self):
        result = self.check_metadata({"info": {"version": "1.0", "yanked": True}, "vulnerabilities": []})
        self.assertIn("yanked", result["error"])

    def test_withdrawn_advisories_are_ignored_but_active_advisories_remain(self):
        result = self.check_metadata({
            "info": {"version": "1.0"},
            "vulnerabilities": [
                {"id": "ACTIVE", "link": "https://example.test/advisory", "withdrawn": None},
                {"id": "WITHDRAWN", "withdrawn": "2026-01-01"},
            ],
        })
        self.assertEqual([item["id"] for item in result["advisories"]], ["ACTIVE"])

    def test_network_failure_is_not_reported_as_clean(self):
        with patch("scripts.audit_dependencies.urlopen", side_effect=OSError("network unavailable")):
            result = check_package(("example", "1.0"))
        self.assertIn("network unavailable", result["error"])

    def test_installed_version_mismatch_fails_before_lookup(self):
        with patch("scripts.audit_dependencies.metadata.version", return_value="2.0"), patch("scripts.audit_dependencies.urlopen") as lookup:
            result = check_package(("example", "1.0"), check_installed=True)
        lookup.assert_not_called()
        self.assertIn("differs from pin", result["error"])


if __name__ == "__main__":
    unittest.main()
