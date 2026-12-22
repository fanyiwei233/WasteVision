import unittest
from ml.prepare import split_rows
from ml.labels import CLASSES
class PrepareTest(unittest.TestCase):
    def test_group_partition(self):
        rows=[dict(label=c,group=f"{c}-{i//2}",path=f"{c}-{i}") for c in CLASSES for i in range(40)]
        result=split_rows(rows,42);self.assertEqual(len(rows),len(result))
        groups={}
        for r in result:
            if r["group"] in groups:self.assertEqual(groups[r["group"]],r["split"])
            groups[r["group"]]=r["split"]
        for c in CLASSES:self.assertEqual({r["split"] for r in result if r["label"]==c},{"train","val","test"})
if __name__=="__main__":unittest.main()
