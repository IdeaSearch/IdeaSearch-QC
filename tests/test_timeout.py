import multiprocessing
import os
import time
import unittest
from unittest.mock import patch

from ideasearch_TF_and_XY.user_code import evaluation


def simulate(idea, model, timeout):
    if idea == "slow":
        time.sleep(30)
    if idea == "failure":
        raise ValueError("invalid circuit")
    if idea == "crash":
        os._exit(1)
    return 17.0, model


class TimeoutTests(unittest.TestCase):
    def setUp(self):
        children = {p.pid for p in multiprocessing.active_children()}
        self.addCleanup(self.assert_no_new_children, children)
        mock = patch.object(evaluation, "_evaluate_with_timeout", simulate)
        mock.start()
        self.addCleanup(mock.stop)

    def assert_no_new_children(self, children):
        self.assertFalse({p.pid for p in multiprocessing.active_children()} - children)

    def test_timeout_and_next_evaluation(self):
        start = time.monotonic()
        score, message = evaluation.evaluate("slow", "XY", timeout=1)
        self.assertLess(time.monotonic() - start, 8)
        self.assertEqual(score, 0)
        self.assertIn("timeout", message)
        self.assertEqual(evaluation.evaluate("ok", "XY", timeout=10), (17., "XY"))

    def test_failure_and_abrupt_exit(self):
        self.assertIn("invalid circuit", evaluation.evaluate("failure", "TF", 10)[1])
        self.assertIn("without a result", evaluation.evaluate("crash", "TF", 10)[1])

    def test_invalid_model(self):
        self.assertIn("Invalid model_type", evaluation.evaluate("ok", "bad")[1])
