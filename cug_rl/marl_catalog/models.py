from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class Algorithm:
    """Metadata for one MARL algorithm.

    ``status`` describes this repository, not the maturity of the paper.
    """

    key: str
    name: str
    family: str
    training: str
    action_spaces: Tuple[str, ...]
    on_policy: bool
    paper_url: str
    reference_impl: str
    summary: str
    status: str = "catalogued"
