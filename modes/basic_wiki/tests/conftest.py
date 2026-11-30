import hashlib
from pathlib import Path
import sys

MODE = Path(__file__).resolve().parents[1]
ROOT = MODE.parents[1]
sys.path[:0] = [str(MODE), str(ROOT), str(ROOT / 'evaluator'), str(ROOT / 'evaluator/tests')]


def hashes(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob('*') if p.is_file() and p.name != '.session.lock'}
