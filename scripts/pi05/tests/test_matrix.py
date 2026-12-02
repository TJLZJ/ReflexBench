import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from evaluate_matrix import selected_cells


class MatrixTests(unittest.TestCase):
    def test_subset_selection_and_reject_changed_checkpoint(self):
        matrix=json.loads((Path(__file__).resolve().parents[1]/'evaluation_matrix.json').read_text())
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/'run.json').write_text(json.dumps({'task':'ball_catching','horizon':10}))
            (root/'checkpoint-manifest.json').write_text(json.dumps({'checkpoint_id':'a'}))
            registry={'ball_catching:h10':{'path':str(root),'checkpoint_id':'a'}}
            cells=selected_cells(matrix,registry)
            self.assertEqual(len(cells),18)
            self.assertEqual(sum(row['episodes'] for _,row,_ in cells),900)
            (root/'checkpoint-manifest.json').write_text(json.dumps({'checkpoint_id':'b'}))
            with self.assertRaises(ValueError): selected_cells(matrix,registry)
            with self.assertRaises(ValueError): selected_cells(matrix,{'typo':str(root)})

    def test_failed_config_generation_never_reports_matrix_complete(self):
        # Exercise the shell's failure propagation, without model imports or GPUs.
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);scripts=root/'scripts/pi05';scripts.mkdir(parents=True)
            shutil.copy2(Path(__file__).resolve().parents[1]/'train_matrix.sh',scripts/'train_matrix.sh')
            (scripts/'run_python.sh').write_text('#!/usr/bin/env bash\ncase "$2" in *"seen=set()"*) exit 17;; *) exit 0;; esac\n')
            proc=subprocess.run(['bash',str(scripts/'train_matrix.sh'),'0,1','0','3','unused'],
                env={**os.environ,'PI05_RUN_ROOT':str(root/'runs'),'PI05_LOG_ROOT':str(root/'logs')},capture_output=True,text=True)
            self.assertEqual(proc.returncode,17,proc.stderr)
            self.assertNotIn('MATRIX_SHARD_COMPLETE',proc.stdout)


if __name__=='__main__': unittest.main()
