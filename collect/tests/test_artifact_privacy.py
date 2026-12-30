import unittest

from collect.package_acl_artifact import check_text


class ArtifactPrivacyTests(unittest.TestCase):
    def test_four_component_package_version_is_not_a_network_address(self):
        version = ".".join(["4", "12", "0", "88"])
        self.assertIsNone(check_text("research/acl/requirements-development-observed.txt", f"opencv-python=={version}\n".encode(), []))

    def test_version_context_does_not_hide_an_address_on_another_line(self):
        version = ".".join(["4", "12", "0", "88"])
        text = f"opencv-python=={version}\n# endpoint http://{version}/service\n".encode()
        issue = check_text("research/acl/requirements-development-observed.txt", text, [])
        self.assertIn("literal_nonlocal_network_address_or_version_needs_review", issue["reasons"])


if __name__ == "__main__":
    unittest.main()
