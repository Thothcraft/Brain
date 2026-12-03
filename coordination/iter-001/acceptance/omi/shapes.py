"""Required-field oracle extracted from thothcraft-apps/backend pydantic models (AST, no import).

Regenerate: python3 omi/shapes.py <apps-dir>  → omi/shapes.json
"""
import ast
import json
import sys
from pathlib import Path

MODELS = {"Conversation": "models/conversation.py", "MemoryDB": "models/memories.py",
          "Memory": "models/memories.py", "TranscriptSegment": "models/transcript_segment.py",
          "Message": "models/chat.py", "ChatSession": "models/chat.py", "ActionItem": "models/integrations.py"}
OUT = Path(__file__).with_name("shapes.json")


def _required(tree, cls):
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == cls:
            req = [s.target.id for s in node.body if isinstance(s, ast.AnnAssign)
                   and isinstance(s.target, ast.Name) and s.value is None]
            bases = [b.id for b in node.bases if isinstance(b, ast.Name)]
            return req, bases
    return [], []


def generate(apps: Path) -> dict:
    out = {}
    for cls, rel in MODELS.items():
        tree = ast.parse((apps / "backend" / rel).read_text())
        req, bases = _required(tree, cls)
        for b in bases:
            req = _required(tree, b)[0] + req
        out[cls] = sorted(set(req))
    return out


def assert_shape(cls: str, obj: dict):
    req = json.loads(OUT.read_text())[cls]
    missing = [k for k in req if k not in obj]
    assert not missing, f"{cls} missing {missing}"


if __name__ == "__main__":
    OUT.write_text(json.dumps(generate(Path(sys.argv[1])), indent=2) + "\n")
