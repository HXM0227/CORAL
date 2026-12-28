"""Run an experiment or list the available entry points."""
from pathlib import Path
import json
import os
import sys
import runpy

ROOT = Path(__file__).resolve().parent
def modules():
    paths = {}
    for group in ('coral', 'baselines', 'experiments', 'tests'):
        for file in sorted((ROOT / group).rglob('*.py')):
            if file.name in ('conftest.py', '__init__.py'):
                continue
            if file.stem in paths:
                raise RuntimeError(f'Duplicate module {file.stem}')
            paths[file.stem] = file
    return paths

def activate():
    available = modules()
    dirs = sorted({str(p.parent) for p in available.values()})
    sys.path[:0] = [d for d in dirs if d not in sys.path]
    return available

if __name__ == '__main__':
    available = activate()
    profiles = json.loads((ROOT / 'configs/paper.json').read_text())
    if sys.argv[1:2] == ['--profile']:
        if len(sys.argv) < 3 or sys.argv[2] not in profiles:
            sys.exit('Choose a profile from ' + ', '.join(profiles))
        sys.argv[1:3] = profiles[sys.argv[2]]
    if len(sys.argv) < 2 or sys.argv[1] in ('--list', '--help'):
        print('python run.py MODULE [arguments]')
        print('python run.py --profile PROFILE [arguments]', list(profiles))
        for name, path in sorted(available.items()):
            print(name, path.relative_to(ROOT))
    else:
        key = sys.argv.pop(1).removesuffix('.py')
        if key not in available:
            sys.exit('Unknown module. Use python run.py --list')
        os.environ['PYTHONPATH'] = os.pathsep.join(sorted({str(p.parent) for p in available.values()}))
        runpy.run_path(str(available[key]), run_name='__main__')
