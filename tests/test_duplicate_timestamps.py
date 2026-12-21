"""Regression tests for duplicate timestamps in gaze event detection."""

import csv
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np

from eyetrax.events.fixation import FixationDetector, save_fixations_from_csv
from eyetrax.events.preprocessing import remove_duplicate_timestamps
from eyetrax.events.saccades import SaccadeDetector, save_saccades_from_csv


class DuplicateTimestampTests(unittest.TestCase):
    def clean(self, timestamps, x, y, blinks=None):
        with redirect_stdout(io.StringIO()):
            return remove_duplicate_timestamps(
                timestamps, x, y, blinks, 1000, 1000
            )

    def test_priority_and_multiple_duplicates(self):
        t = [0, 0, 1, 1, 2, 2, 2, 3, 3, 4, 4, 5]
        x = [100, 200, np.nan, 300, 400, np.nan, 500,
             -10, 600, np.nan, np.inf, 700]
        y = [100, 200, np.nan, 300, 400, np.nan, 500,
             100, 600, np.nan, np.inf, 700]
        b = [0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0]
        expected = [0, 3, 5, 8, 9, 11]
        result = self.clean(t, x, y, b)
        for actual, original in zip(result, (t, x, y, b)):
            np.testing.assert_array_equal(actual, np.asarray(original)[expected])
        self.assertTrue(np.all(np.diff(result[0]) > 0))

    def test_blink_first_is_retained(self):
        result = self.clean([1, 1], [np.nan, 100], [np.nan, 100], [1, 0])
        np.testing.assert_array_equal(result[3], [1])
        self.assertTrue(np.isnan(result[1][0]))

    def test_unique_and_empty_data(self):
        for t in ([], [0], [0, 1]):
            x = [10] * len(t)
            result = self.clean(t, x, x)
            np.testing.assert_array_equal(result[0], t)
            np.testing.assert_array_equal(result[1], x)
            np.testing.assert_array_equal(result[3], np.zeros(len(t)))

    def test_backwards_and_invalid_input_not_hidden(self):
        for t in ([1, 1, 0], [0, np.nan, 1], [0, np.inf]):
            with self.subTest(t=t), self.assertRaises(ValueError):
                self.clean(t, [100] * len(t), [100] * len(t))
        with self.assertRaises(ValueError):
            self.clean([0, 0], [100], [100, 100])
        with self.assertRaises(ValueError):
            self.clean([0, 0], [100, 100], [100, 100], [0, 2])

    def test_both_detectors_match_manually_deduplicated_data(self):
        t = np.arange(30) * 0.02
        x = np.concatenate((np.full(12, 100), np.full(18, 600)))
        y = np.full(30, 100)
        t_duplicate = np.insert(t, 6, t[5])
        x_duplicate = np.insert(x, 6, 950)
        y_duplicate = np.insert(y, 6, 950)
        for detector in (FixationDetector(), SaccadeDetector()):
            with self.subTest(detector=type(detector).__name__):
                expected = detector.detect(t, x, y, 1000, 1000)
                self.assertGreater(len(expected), 0)
                with redirect_stdout(io.StringIO()):
                    actual = detector.detect(
                        t_duplicate, x_duplicate, y_duplicate, 1000, 1000
                    )
                self.assertEqual(actual, expected)

    def test_csv_outputs_and_raw_data_unchanged(self):
        with tempfile.TemporaryDirectory() as folder:
            gaze = Path(folder) / "gaze_data_test.csv"
            with gaze.open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["timestamp", "x_raw", "y_raw", "blink"])
                for i in range(30):
                    writer.writerow([i * 0.02, 100 if i < 12 else 600, 100, 0])
                    if i == 5:
                        writer.writerow([i * 0.02, 950, 950, 0])

            original = gaze.read_bytes()
            for save in (save_fixations_from_csv, save_saccades_from_csv):
                with self.subTest(save=save.__name__):
                    log = io.StringIO()
                    with redirect_stdout(log):
                        output = save(gaze, 1000, 1000)
                    self.assertIn("Removed 1 duplicate timestamp samples", log.getvalue())
                    self.assertTrue(output.exists())
                    with output.open(newline="") as file:
                        self.assertGreater(len(list(csv.DictReader(file))), 0)
                    self.assertEqual(gaze.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
