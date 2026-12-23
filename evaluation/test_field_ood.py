import unittest

from evaluation.field_ood import choose_threshold, validate_negatives


class FieldCalibrationTest(unittest.TestCase):
    def test_coverage_constrains_even_a_separating_high_threshold(self):
        # Raising the cutoff to .6 rejects every negative, but also 20% of leaves.
        t, stats = choose_threshold([.48, .51] + [.68] * 8, [.49, .59, .59])
        self.assertGreater(t, .49)
        self.assertLessEqual(t, .51)
        self.assertEqual(stats['positive_kept'], 9)
        self.assertEqual(stats['negative_rejected'], 1)

    def test_equality_passes_as_in_worker(self):
        t, stats = choose_threshold([.5] * 10, [.5, .45])
        self.assertLessEqual(t, .5)
        self.assertEqual(stats['positive_kept'], 10)
        self.assertEqual(stats['negative_rejected'], 1)

    def test_missing_or_invalid_data_cannot_select_a_threshold(self):
        for pos, neg in [([], [.5]), ([.5], []), ([float('nan')], [.5])]:
            with self.assertRaises(ValueError):
                choose_threshold(pos, neg)

    def test_development_source_gate(self):
        row = dict(path='data/field_ood_dev/pear/leaf.jpg', split='train', crop='pear')
        for bad in [dict(split='test'), dict(crop='apple'), dict(path='data/negative/plant_04.jpg'),
                    dict(path='data/field_ood_dev/../plantwild/leak.jpg')]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_negatives([{**row, **bad}], {'apple'})
