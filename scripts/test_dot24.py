"""Local regression checks. No Kaggle access."""
import unittest
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from dot24 import log_ratio_scores, paired


class LogRatioTests(unittest.TestCase):
    def test_inference_independent_of_validation_peers(self):
        x = csr_matrix(np.tile(np.eye(3), (5, 1)))
        y = np.arange(15) % 3
        a = log_ratio_scores(x, y, x[:1], np.unique(y))
        b = log_ratio_scores(x, y, x, np.unique(y))
        np.testing.assert_allclose(a, b[:1])
        np.testing.assert_array_equal(b.argmax(axis=1), y)

    def test_same_folds_and_complete_coverage(self):
        frame = pd.DataFrame([(str(i)*8+" topic"+str(j),i,j)
                              for i in range(4) for j in range(25)],
                             columns=["text","model","prompt_id"])
        r = paired(frame)
        self.assertEqual((r['base'],r['candidate']), (1.,1.))
        self.assertEqual(r['ci'], [0.,0.])
        self.assertEqual(r['fold_delta'], [0.]*5)
        self.assertEqual((r['rescue'], r['regress']), (0,0))
        with self.assertRaises(AssertionError):
            paired(frame[frame.model.ne(3) | frame.prompt_id.eq(1)])


if __name__ == "__main__":
    unittest.main()
