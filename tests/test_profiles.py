"""Test profiles."""
import importlib
import json
from pathlib import Path
import unittest

class Profiles(unittest.TestCase):
    def test_options(self):
        profiles=json.loads((Path(__file__).resolve().parents[1]/'configs/paper.json').read_text())
        for key,(name,*options) in profiles.items():
            with self.subTest(profile=key):
                mod=importlib.import_module(name)
                factory=getattr(mod,'build_parser',None) or mod.parser
                inputs=['--seed17-dir','parent'] if key=='train' else ['--coral-dir','model','--evaluation-dir','evaluation']
                args=factory().parse_args([*options,*inputs,'--output-dir','output'])
                self.assertEqual(str(args.output_dir),'output')
