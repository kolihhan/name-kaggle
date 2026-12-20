import unittest
from dot_kernel_identity import resolve_read_target

OLD = 'kolihhan/ntl-exp22c-grouped-train-charwb-20261218'
REAL = 'kolihhan/ntl-exp22c-grouped-train-word-boundary-20261218'
TITLE = 'NTL Exp22C Grouped Train Word Boundary 20261218'
SAVE = dict(kernelId=153062468, versionNumber=1)
ROW = dict(ref=REAL, title=TITLE)


def resolve(catalog, receipt=SAVE):
    return resolve_read_target(owner='kolihhan', title=TITLE, receipt=receipt,
                               catalog=catalog, denied=[OLD])


class TestReadback(unittest.TestCase):
    def test_22c(self):
        result = resolve([ROW])
        self.assertEqual((result.ref,result.version), (REAL, 'v1'))
        self.assertEqual(result.evidence, 'title_only_verify_signature')

    def test_stronger_identity(self):
        self.assertEqual(resolve([],dict(SAVE,ref='https://www.kaggle.com/code/'+REAL)).ref, REAL)
        self.assertEqual(resolve([dict(ROW,kernelId='153062468'),dict(ROW,ref=OLD)]).ref, REAL)

    def test_stop_without_a_unique_safe_target(self):
        for rows in ([], [dict(ROW,ref=OLD)], [ROW,dict(ROW,ref=OLD)],
                     [dict(ROW,kernelId=12)], [dict(ROW,ref='stranger/test')]):
            with self.assertRaises(ValueError):
                resolve(rows)
        with self.assertRaises(ValueError):
            resolve([dict(ROW,kernelId=153062468)],dict(SAVE,ref='kolihhan/other'))
        with self.assertRaises(ValueError):
            resolve([ROW],dict(kernelId=153062468))


if __name__ == '__main__':
    unittest.main()
