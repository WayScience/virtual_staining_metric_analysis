"""Standalone stdlib tests: no imaging/model dependencies required."""
import importlib.util
import json
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('cp_warning_log',
    Path(__file__).resolve().parents[2] / 'utils/profiling/warning_log.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
logged_cp_batches = module.logged_cp_batches


class WarningLogTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'warnings.jsonl'

    def records(self):
        return [json.loads(line) for line in self.path.read_text().splitlines()]

    def test_runtime_warnings_logged_and_output_unchanged(self):
        obj = object()
        def batches():
            for _ in range(3):
                warnings.warn('undefined', RuntimeWarning)
            yield obj
        with warnings.catch_warnings(record=True) as console:
            warnings.simplefilter('always')
            result = list(logged_cp_batches(batches(), self.path, {'fov_id': 'f1', 'variant_id': 'blur'}))
        self.assertEqual(console, [])
        self.assertIs(result[0], obj)
        rows = self.records()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['count'], 3)
        self.assertEqual(rows[0]['variant_id'], 'blur')

    def test_exception_propagates_after_warning_saved(self):
        def batches():
            warnings.warn('before failure', RuntimeWarning)
            raise ValueError('fatal')
            yield
        with self.assertRaisesRegex(ValueError, 'fatal'):
            list(logged_cp_batches(batches(), self.path, {}))
        self.assertEqual(self.records()[0]['message'], 'before failure')

    def test_other_warnings_stay_visible_and_handlers_restore(self):
        def batches():
            warnings.warn('keep visible', UserWarning)
            yield 1
        with warnings.catch_warnings():
            warnings.simplefilter('always')
            with patch.object(warnings, 'showwarning') as show:
                list(logged_cp_batches(batches(), self.path, {}))
                self.assertEqual(str(show.call_args.args[0]), 'keep visible')
                warnings.warn('outside', RuntimeWarning)
                self.assertEqual(str(show.call_args.args[0]), 'outside')
        self.assertFalse(self.path.exists())

    def test_append_and_warning_after_last_yield(self):
        def batches():
            yield 1
            warnings.warn('at end', RuntimeWarning)
        for _ in range(2):
            self.assertEqual(list(logged_cp_batches(batches(), self.path, {})), [1])
        rows = self.records()
        self.assertEqual(len(rows), 2)
        self.assertNotEqual(rows[0]['attempt_id'], rows[1]['attempt_id'])

    def test_warning_handler_not_active_while_consumer_writes(self):
        def batches():
            warnings.warn('inside', RuntimeWarning)
            yield 1
        with warnings.catch_warnings(record=True) as console:
            warnings.simplefilter('always')
            for _ in logged_cp_batches(batches(), self.path, {}):
                warnings.warn('writer warning', RuntimeWarning)
        self.assertEqual([str(w.message) for w in console], ['writer warning'])
        self.assertEqual(self.records()[0]['message'], 'inside')


if __name__ == '__main__':
    unittest.main()
