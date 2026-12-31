"""Only unambiguous reselection of an observed navigation item is blocked."""

import unittest

from collect.androidworld_ui_rules import check_ui_action


def hierarchy(child="", overlay="", selected="true"):
    return f"""<hierarchy>
      <node resource-id="app:id/nav" bounds="[0,700][500,900]" enabled="true"
            selected="{selected}" clickable="false">
        <node resource-id="app:id/navigation_bar_item_icon_container"
              bounds="[150,710][350,820]" clickable="false"/>
        {child}
      </node>
      <node selected="false" clickable="true" bounds="[500,700][1000,900]">
        <node text="Files" clickable="false" bounds="[550,710][950,820]"/>
      </node>
      {overlay}
    </hierarchy>"""


CLICK = {"action_type": "click", "x": 250, "y": 750}


class AndroidWorldUIRulesTests(unittest.TestCase):
    def test_block_selected_navigation_but_follow_changed_selection(self):
        self.assertEqual(check_ui_action(hierarchy(), CLICK), (False, "already_selected_navigation"))
        self.assertTrue(check_ui_action(hierarchy(selected="false"), CLICK)[0])

    def test_label_in_clickable_parent_and_adjacent_boundary_are_allowed(self):
        for x in (500, 750):
            self.assertTrue(check_ui_action(hierarchy(), dict(CLICK, x=x))[0])

    def test_selected_content_is_not_navigation(self):
        xml = hierarchy().replace("navigation_bar_item_icon_container", "message_icon")
        self.assertTrue(check_ui_action(xml, CLICK)[0])

    def test_nested_control_or_overlay_may_have_its_own_action(self):
        button = '<node clickable="true" bounds="[210,720][310,780]"/>'
        for xml in (hierarchy(child=button), hierarchy(overlay=button)):
            self.assertTrue(check_ui_action(xml, CLICK)[0])

    def test_editing_remains_possible_even_inside_selected_item(self):
        field = '<node class="android.widget.EditText" focused="true" bounds="[200,700][400,800]"/>'
        xml = hierarchy(child=field)
        self.assertTrue(check_ui_action(xml, CLICK)[0])
        self.assertTrue(check_ui_action(xml, {"action_type": "input_text", "text": "updated"})[0])

    def test_do_not_guess_missing_or_normalized_coordinates(self):
        for action in ({"action_type": "click", "x": 250}, {"action": "click", "parameters": {"point": [250, 750]}}):
            self.assertTrue(check_ui_action(hierarchy(), action)[0])

    def test_invalid_tree_is_an_observation_error(self):
        for xml in ("<hierarchy>", "<root/>", "<hierarchy/>"):
            with self.assertRaises(ValueError):
                check_ui_action(xml, CLICK)
