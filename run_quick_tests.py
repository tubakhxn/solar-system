import sys
import os
from importlib.machinery import SourceFileLoader
here = os.path.abspath(os.path.dirname(__file__))
module_path = os.path.join(here, 'tests', 'test_gesture_detection.py')
tg = SourceFileLoader('test_gesture_detection', module_path).load_module()

funcs = [
    tg.test_detect_pinch_true,
    tg.test_detect_pinch_false,
    tg.test_open_palm,
    tg.test_two_hand_zoom,
    tg.test_detect_rotate_no_history,
]

ok = True
for f in funcs:
    try:
        f()
        print(f'{f.__name__}: PASS')
    except AssertionError as e:
        print(f'{f.__name__}: FAIL - {e}')
        ok = False
    except Exception as e:
        print(f'{f.__name__}: ERROR - {e}')
        ok = False

if not ok:
    raise SystemExit(1)
print('All quick tests passed')
