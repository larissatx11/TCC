import unittest

from cimt_experiment.cad_result import present_result


class ResultPresentationTests(unittest.TestCase):
    def test_formats_percent_and_position(self) -> None:
        result = present_result(0.874)
        self.assertEqual(result.percent, "87,4%")
        self.assertEqual(result.cutoff_label, "Ponto de corte: 50%")
        self.assertEqual(result.relation, "Acima do ponto de corte")
        self.assertTrue(result.meets_cutoff)
        self.assertEqual(present_result(0).percent, "0,0%")
        self.assertEqual(present_result(1).percent, "100,0%")

    def test_does_not_round_below_cutoff_up_to_cutoff(self) -> None:
        self.assertEqual(present_result(0.4999).percent, "49,99%")
        self.assertEqual(present_result(0.49999999999999).percent, "Menos de 50%")
        self.assertFalse(present_result(0.4999).meets_cutoff)
        cutoff = present_result(0.5)
        self.assertTrue(cutoff.meets_cutoff)
        self.assertEqual(cutoff.percent, "50,0%")
        self.assertEqual(cutoff.relation, "No ponto de corte")


if __name__ == "__main__":
    unittest.main()
