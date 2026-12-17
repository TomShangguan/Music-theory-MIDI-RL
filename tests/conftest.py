import sys
from pathlib import Path

# Make `import relabel` work when pytest is run from any directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
