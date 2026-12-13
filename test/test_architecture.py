"""Guard the architectural and Designer conventions of the refactor."""
import ast
import re
import tomllib
import unittest
from pathlib import Path
from xml.etree import ElementTree


ROOT = Path(__file__).resolve().parents[1]


class ArchitectureTests(unittest.TestCase):
    def test_designer_object_names_are_snake_case_and_unique(self):
        for folder in ('src/ui', 'src/widgets'):
            for path in (ROOT / folder).rglob('*.ui'):
                names = []
                for element in ElementTree.parse(path).iter():
                    if element.tag in ('widget', 'layout', 'spacer'):
                        name = element.attrib['name']
                        with self.subTest(form=path.relative_to(ROOT), name=name):
                            self.assertRegex(name, r'^[a-z][a-z0-9_]*$')
                            self.assertNotIn(name, names)
                        names.append(name)

    def test_core_does_not_depend_on_ui_or_widget_modules(self):
        for path in (ROOT / 'src/core').glob('*.py'):
            tree = ast.parse(path.read_text(encoding='utf-8'))
            for node in ast.walk(tree):
                modules = ([node.module or ''] if isinstance(node, ast.ImportFrom)
                           else [alias.name for alias in node.names] if isinstance(node, ast.Import)
                           else [])
                for module in modules:
                    with self.subTest(file=path.name, module=module):
                        self.assertFalse(module.startswith(('src.ui', 'src.widgets', 'PySide6.QtWidgets')))

    def test_reusable_widgets_do_not_require_generated_forms(self):
        for path in (ROOT / 'src/widgets').rglob('*.py'):
            if path.name.startswith(('ui_', 'old_')):
                continue
            tree = ast.parse(path.read_text(encoding='utf-8'))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    with self.subTest(file=path.relative_to(ROOT)):
                        self.assertIsNone(re.search(r'(^|\.)ui_', node.module or ''))

    def test_project_manifest_has_existing_unique_paths(self):
        with (ROOT / 'pyproject.toml').open('rb') as file:
            paths = tomllib.load(file)['tool']['pyside6-project']['files']
        self.assertEqual(len(paths), len(set(paths)))
        for path in paths:
            with self.subTest(path=path):
                self.assertTrue((ROOT / path).is_file())
        for folder in ('src/core', 'src/ui', 'src/widgets'):
            for path in (ROOT / folder).rglob('*'):
                if path.suffix not in ('.py', '.ui') or path.name.startswith(('ui_', 'old_')):
                    continue
                with self.subTest(source=path.relative_to(ROOT)):
                    self.assertIn(path.relative_to(ROOT).as_posix(), paths)

    def test_main_window_folder_only_contains_application_shell(self):
        sources = {path.name for path in (ROOT / 'src/ui/main_window').iterdir()
                   if path.suffix in ('.py', '.ui') and not path.name.startswith(('ui_', 'old_'))}
        self.assertEqual(sources, {'main_window.py', 'main_window.ui'})


if __name__ == '__main__':
    unittest.main()
