from __future__ import annotations

import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from streamlit_app.services.model_registry import inventory


ROOT = Path(__file__).resolve().parents[2]


class StreamlitSmokeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.app = AppTest.from_file(str(ROOT / "streamlit_app" / "app.py"), default_timeout=20).run()

    def test_home_renders_without_exceptions(self) -> None:
        self.assertFalse(self.app.exception)
        self.assertTrue(any("Every Gesture" in item.value for item in self.app.markdown))

    def test_navigation_renders_all_seven_pages(self) -> None:
        expectations = {
            "Home": "Every Gesture",
            "Recognition Studio": "A workspace for real recognition",
            "Model Hub": "The systems behind SIGNOVA",
            "Dataset Explorer": "Five datasets",
            "Technology": "A modular recognition pipeline",
            "Research & Evaluation": "Results with their full context",
            "About SIGNOVA": "Communication with context",
        }
        for page, expected in expectations.items():
            self.app.radio(key="page").set_value(page).run()
            self.assertFalse(self.app.exception, f"{page}: {self.app.exception}")
            visible_text = "\n".join(item.value for item in self.app.markdown)
            visible_text += "\n".join(item.value for item in self.app.title)
            self.assertIn(expected, visible_text, page)

    def test_registry_gates_engines_by_real_readiness(self) -> None:
        rows = inventory()
        for spec, adapter, selectable, _ in rows:
            self.assertEqual(selectable, adapter.readiness().ready and spec.state != "Research only")
        self.assertFalse(next(row for row in rows if row[0].id == "karsl_502")[2])

    def test_model_hub_opens_ready_model_in_studio(self) -> None:
        self.app.radio(key="page").set_value("Model Hub").run()
        self.assertFalse(self.app.exception)
        ready = [spec for spec, _, selectable, _ in inventory() if selectable]
        if ready:
            spec = ready[0]
            self.app.button(key=f"open_{spec.id}").click().run()
            self.assertFalse(self.app.exception)
            self.assertEqual(self.app.session_state["page"], "Recognition Studio")
            self.assertEqual(self.app.selectbox(key="studio_model").value, spec.name)
        else:
            self.assertFalse(any(button.key and button.key.startswith("open_") for button in self.app.button))
            self.app.radio(key="page").set_value("Recognition Studio").run()
            self.assertFalse(self.app.exception)
            self.assertFalse(any(element.key == "studio_model" for element in self.app.selectbox))

    def test_light_appearance_uses_light_theme_overrides(self) -> None:
        self.app.selectbox(key="appearance").set_value("Light").run()
        self.assertFalse(self.app.exception)
        self.assertTrue(any("--night:#f6f4ff" in item.value for item in self.app.markdown))

    def test_only_ready_model_is_selectable_and_arabic_navigation_works(self) -> None:
        self.app.radio(key="page").set_value("Recognition Studio").run()
        self.assertFalse(self.app.exception)
        ready_names = [spec.name for spec, _, selectable, _ in inventory() if selectable]
        if ready_names:
            models = self.app.selectbox(key="studio_model")
            self.assertEqual(models.options, ready_names)
        else:
            self.assertFalse(any(element.key == "studio_model" for element in self.app.selectbox))
        self.app.radio(key="page").set_value("Dataset Explorer").run()
        self.assertFalse(self.app.exception)
        self.app.selectbox(key="ui_language").set_value("العربية").run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.app.session_state["page"], "Dataset Explorer")
        self.assertTrue(any(any("\u0600" <= char <= "\u06ff" for char in option)
                            for option in self.app.radio(key="page").options))
        self.assertTrue(any("direction:rtl" in item.value for item in self.app.markdown))
        arabic_text = "".join(item.value for item in self.app.markdown)
        self.assertTrue(any("\u0600" <= char <= "\u06ff" for char in arabic_text))

    def test_arabic_result_survives_navigation(self) -> None:
        self.app.session_state["recognition_result"] = {
            "text": "مرحبا",
            "language": "Saudi Sign Language",
            "model_name": "SLI Phone V1",
        }
        self.app.radio(key="page").set_value("Recognition Studio").run()
        self.assertFalse(self.app.exception)
        self.assertTrue(any('dir="rtl"' in item.value and "مرحبا" in item.value for item in self.app.markdown))
        self.app.radio(key="page").set_value("Model Hub").run()
        self.app.radio(key="page").set_value("Recognition Studio").run()
        self.assertFalse(self.app.exception)
        self.assertTrue(any("مرحبا" in item.value for item in self.app.markdown))


if __name__ == "__main__":
    unittest.main()
