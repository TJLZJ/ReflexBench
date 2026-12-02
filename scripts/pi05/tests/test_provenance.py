import copy
import json
from pathlib import Path
import tempfile
import unittest
from checkpoint_manifest import publish,verify
from provenance import IMMUTABLE,begin_run,validate_resume


class ProvenanceTests(unittest.TestCase):
    def metadata(self):
        return {**{key:'fixed' for key in IMMUTABLE},'requested_steps':100}

    def test_resume_rejects_data_norm_batch_and_code_changes(self):
        old=self.metadata()
        for key in IMMUTABLE:
            new={**old,key:'changed','requested_steps':10000}
            with self.assertRaises(ValueError,msg=key): validate_resume(old,new)
        validate_resume(old,{**old,'requested_steps':10000})
        with self.assertRaises(ValueError): validate_resume({},old)

    def test_completion_marker_moves_only_after_identity_matches(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);old=self.metadata()
            (root/'run.json').write_text(json.dumps(old))
            (root/'completed.json').write_text(json.dumps({'steps':100}))
            with self.assertRaises(ValueError): begin_run(root,{**old,'batch_size':99,'requested_steps':10000},True)
            self.assertTrue((root/'completed.json').exists())
            begin_run(root,{**old,'requested_steps':10000},True)
            self.assertFalse((root/'completed.json').exists())
            self.assertTrue((root/'completed-step-100.json').exists())

    def test_checkpoint_identity_detects_same_size_corruption(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'params').mkdir();(root/'assets').mkdir()
            (root/'params/data').write_bytes(b'abc');(root/'run.json').write_text('{}')
            identity=publish(root,100)
            self.assertEqual(verify(root)['checkpoint_id'],identity['checkpoint_id'])
            (root/'params/data').write_bytes(b'abd')
            with self.assertRaises(ValueError): verify(root)


if __name__=='__main__': unittest.main()
