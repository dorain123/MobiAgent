import json
import os
import subprocess
import sys
from pathlib import Path
from unittest import TestCase


class CaptureIntegrationTests(TestCase):
    def run_in_fresh_python(self, script):
        env = os.environ.copy()
        root = Path(__file__).resolve().parents[2]
        env['PYTHONPATH'] = os.pathsep.join((str(root / 'auto_explore' / 'src'), str(root)))
        result = subprocess.run([sys.executable, '-c', script], env=env, capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_adapter_import_does_not_load_runner_drivers_or_replace_logging(self):
        result = self.run_in_fresh_python('''
import json, logging, sys
handler = logging.NullHandler()
logging.getLogger().addHandler(handler)
import auto_explore.adapters.device
print(json.dumps({'runner': 'runner.mobiagent.mobiagent' in sys.modules,
                  'android': 'uiautomator2' in sys.modules,
                  'harmony': 'hmdriver2.driver' in sys.modules,
                  'handler_preserved': handler in logging.getLogger().handlers}))
''')
        self.assertEqual(result, dict(runner=False, android=False, harmony=False, handler_preserved=True))

    def test_concurrent_sessions_keep_real_images_in_their_own_run(self):
        result = self.run_in_fresh_python('''
import base64, io, json, tempfile, threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from utils.screen_capture import capture_session, get_screenshot, get_current_screenshot_path
barrier = threading.Barrier(2)
class Device:
    def __init__(self, color): self.color = color
    def screenshot(self, path): Image.new('RGB', (20, 20), self.color).save(path)
def collect(root, color):
    root.mkdir()
    with capture_session(root):
        encoded = get_screenshot(Device(color), 'Android')
        path = Path(get_current_screenshot_path('Android'))
        barrier.wait(timeout=3)
        with Image.open(path) as image: raw = image.getpixel((0, 0))
        with Image.open(io.BytesIO(base64.b64decode(encoded))) as image: model = image.getpixel((0, 0))
        return {'inside_run': path.is_relative_to(root), 'raw': raw, 'model': model}
with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    with ThreadPoolExecutor(max_workers=2) as executor:
        a = executor.submit(collect, root / 'a', 'red')
        b = executor.submit(collect, root / 'b', 'blue')
        print(json.dumps([a.result(), b.result()]))
''')
        self.assertTrue(all(item['inside_run'] for item in result))
        self.assertGreater(result[0]['raw'][0], 240)
        self.assertLess(result[0]['raw'][2], 15)
        self.assertGreater(result[1]['model'][2], 240)
        self.assertLess(result[1]['model'][0], 15)

    def test_legacy_harmony_navigation_keeps_lazy_key_support(self):
        result = self.run_in_fresh_python('''
import ast, json, types
from pathlib import Path
from unittest import mock
source = ast.parse(Path('runner/mobiagent/mobiagent.py').read_text(encoding='utf-8'))
nodes = [n for n in source.body if isinstance(n, ast.FunctionDef) and n.name in ('handle_press_home_action', 'handle_press_back_action')]
namespace = {'append_action_and_history': lambda *args: None}
import sys
proto = types.ModuleType('hmdriver2.proto')
proto.KeyCode = types.SimpleNamespace(HOME=1, BACK=2)
with mock.patch.dict(sys.modules, {'hmdriver2.proto': proto}):
    exec(compile(ast.Module(body=nodes, type_ignores=[]), '<legacy-actions>', 'exec'), namespace)
    device = mock.Mock()
    namespace['handle_press_home_action']({}, device, 'Harmony', 1, [], [])
    namespace['handle_press_back_action']({}, device, 'Harmony', 2, [], [])
    print(json.dumps([call.args[0] for call in device.keyevent.call_args_list]))
''')
        self.assertEqual(result, [1, 2])

    def test_real_images_and_hierarchies_are_published_together(self):
        result = self.run_in_fresh_python('''
import json, tempfile
from pathlib import Path
from unittest import mock
from PIL import Image
from utils.screen_capture import capture_session, get_screenshot
from auto_explore.core.artifacts import artifact_session, save_raw_screenshot, save_hierarchy
from auto_explore.core.trace_store import save_complete_trace
class Device:
    def screenshot(self, path): Image.new('RGB', (20, 20), 'red').save(path)
    def dump_hierarchy(self): return '<hierarchy><node text="Home"/></hierarchy>'
with tempfile.TemporaryDirectory() as directory:
    root = Path(directory); step = root / 'steps' / 'step_0001'; step.mkdir(parents=True)
    paths = root / 'paths'; paths.mkdir()
    device = Device()
    with capture_session(root), artifact_session():
        get_screenshot(device)
        save_raw_screenshot(str(step), 1, 'Android')
        save_hierarchy(device, 'Android', str(step), 1)
        save_complete_trace(paths_dir=str(paths), path_id=1, steps_dir=str(root / 'steps'),
                            actions=[{'type':'click','action_index':1}], reacts=[{}],
                            device=device, device_type='Android', app_name='Demo', metrics=mock.Mock(),
                            collection_mode='free_explore', app_profile_path=None)
    published = paths / 'path_0001'
    print(json.dumps({'files':sorted(p.name for p in published.iterdir()),
                      'metadata':json.loads((published / 'trace_meta.json').read_text()),
                      'temporary_captures':len(list(root.glob('.capture-*')))}))
''')
        self.assertTrue({'1.jpg', '1.xml', '2.jpg', '2.xml', 'actions.json', 'react.json'} <= set(result['files']))
        self.assertEqual(result['metadata']['semantic_completion'], 'unknown')
        self.assertEqual(result['temporary_captures'], 0)

    def test_skipped_decider_step_closes_image_before_windows_cleanup(self):
        result = self.run_in_fresh_python('''
import json, shutil, tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from PIL import Image
from utils.screen_capture import capture_session
from auto_explore.core.decider import execute_decider_one_step, WaitActionSkip
from auto_explore.core.runtime import FeatureFlags, MetricsCollector
class Device:
    def screenshot(self, path): Image.new('RGB', (20, 20), 'red').save(path)
    def dump_hierarchy(self): return '<hierarchy/>'
with tempfile.TemporaryDirectory() as directory:
    root = Path(directory); step = root / 'steps' / 'step_0001'; step.mkdir(parents=True)
    runtime = SimpleNamespace(features=FeatureFlags(hierarchy_text_decider=False, async_artifact_io=False), metrics=MetricsCollector())
    with capture_session(root), mock.patch('auto_explore.core.decider.call_model_with_validation_retry', return_value={'action':'wait','parameters':{},'reasoning':'wait'}), mock.patch('auto_explore.core.decider.time.sleep'):
        try:
            execute_decider_one_step(object(), 'model', Device(), 'Android', 'Demo', 'wait for loading', False, False, str(step), 1, runtime)
        except WaitActionSkip:
            shutil.rmtree(step)
    print(json.dumps({'removed':not step.exists()}))
''')
        self.assertTrue(result['removed'])
