"""3DMatch loader scaffold for post-course indoor-domain checks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator


@dataclass
class ThreeDMatchFragment:
    path: Path
    scene: str


class ThreeDMatchLoader:
    def __init__(self, root: Path = Path("/data/3dmatch")) -> None:
        self.root = Path(root)

    def iter_fragments(self) -> Iterator[ThreeDMatchFragment]:
        for path in sorted(self.root.rglob("*.ply")):
            yield ThreeDMatchFragment(path=path, scene=path.parent.name)
