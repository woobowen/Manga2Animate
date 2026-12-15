import csv
import json
import unittest
from pathlib import Path
from probes import questionnaire_stats as qs
from probes.release_check import check

class Publication(unittest.TestCase):
    def test_replay(self):
        for story, calls, greedy in [('lovehina',15,49),('kick',15,45),('elf3',36,45)]:
            d=check(story)
            self.assertEqual(d['A']['calls'],calls)
            self.assertEqual(d['A']['greedy_calls'],greedy)
            self.assertEqual(len(d['vary_seams_only']),10)
    def test_ballot_key_versions(self):
        row=dict(rater='P01',video='Q1',rank=None,overall=None,quality=None,fidelity=None,coherence=None)
        for k in ['path','source']:
            result=qs.summarize([row],{'Q1':{k:'test'}})
            self.assertEqual(result['raters'],0)
            self.assertIn('Q1=test',result['per_video'])
    def test_index(self):
        base=Path(__file__).resolve().parents[1]
        manifest=json.loads((base/'records/R07/benchmark.json').read_text(encoding='utf8'))
        hashes={v['path']:v['sha256'] for v in manifest['media']}
        with (base/'records/R07/inputs.csv').open(encoding='utf-8-sig') as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),33)
        for r in rows:
            self.assertEqual(r['output_sha256'],hashes[r['file']])
