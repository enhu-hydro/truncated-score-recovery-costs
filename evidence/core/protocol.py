"""Canonical dataset registry and semantic Text-Attributed Graph (TAG) prompt builder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass(frozen=True)
class DatasetSpec:
    """Immutable evaluation and semantic prompt specification for a benchmark dataset."""

    name: str
    num_classes: int
    primary_metric: str  # "roc_auc" or "accuracy"
    is_heterophilous: bool
    class_names: List[str]
    task_prompt_header: str

    def __post_init__(self) -> None:
        if self.primary_metric not in ("roc_auc", "accuracy"):
            raise ValueError(f"Unsupported primary_metric: {self.primary_metric}")
        if self.primary_metric == "roc_auc" and self.num_classes != 2:
            raise ValueError(f"roc_auc requires binary task, got {self.num_classes}")
        if len(self.class_names) != self.num_classes:
            raise ValueError(
                f"{self.name}: len(class_names)={len(self.class_names)} != num_classes={self.num_classes}"
            )
        for cname in self.class_names:
            if cname.startswith("Class_"):
                raise ValueError(f"Dummy class label '{cname}' is forbidden in {self.name}")


DATASET_REGISTRY: Dict[str, DatasetSpec] = {
    # Binary imbalanced heterophilous benchmarks (Platonov et al., ICLR 2023): ROC-AUC ONLY
    "tolokers": DatasetSpec(
        name="tolokers",
        num_classes=2,
        primary_metric="roc_auc",
        is_heterophilous=True,
        class_names=["Not_Banned", "Banned"],
        task_prompt_header="Predict whether this crowdsourcing worker account on Toloka will be banned based on profile and collaboration neighborhood.",
    ),
    "minesweeper": DatasetSpec(
        name="minesweeper",
        num_classes=2,
        primary_metric="roc_auc",
        is_heterophilous=True,
        class_names=["Safe_Cell", "Mine"],
        task_prompt_header="Predict whether this grid cell in the Minesweeper graph contains a mine given local clues and multi-hop board structure.",
    ),
    "questions": DatasetSpec(
        name="questions",
        num_classes=2,
        primary_metric="roc_auc",
        is_heterophilous=True,
        class_names=["Active_User", "Inactive_User"],
        task_prompt_header="Predict whether this Yandex Q user remains active based on profile attributes and question-answering interactions.",
    ),
    # Multi-class benchmarks: Accuracy primary, Macro-F1 secondary
    "cora": DatasetSpec(
        name="cora",
        num_classes=7,
        primary_metric="accuracy",
        is_heterophilous=False,
        class_names=[
            "Case_Based",
            "Genetic_Algorithms",
            "Neural_Networks",
            "Probabilistic_Methods",
            "Reinforcement_Learning",
            "Rule_Learning",
            "Theory",
        ],
        task_prompt_header="Classify the machine learning research paper into its subject subfield based on its text and citation neighborhood.",
    ),
    "pubmed": DatasetSpec(
        name="pubmed",
        num_classes=3,
        primary_metric="accuracy",
        is_heterophilous=False,
        class_names=[
            "Diabetes_Mellitus_Experimental",
            "Diabetes_Mellitus_Type_1",
            "Diabetes_Mellitus_Type_2",
        ],
        task_prompt_header="Classify the biomedical publication into the corresponding diabetes category from its abstract and citation links.",
    ),
    "roman_empire": DatasetSpec(
        name="roman_empire",
        num_classes=18,
        primary_metric="accuracy",
        is_heterophilous=True,
        class_names=[
            "root",
            "nsubj",
            "obj",
            "obl",
            "amod",
            "advmod",
            "nmod",
            "conj",
            "cc",
            "case",
            "det",
            "mark",
            "aux",
            "aux_pass",
            "nsubj_pass",
            "compound",
            "acl",
            "other_dep",
        ],
        task_prompt_header="Predict the syntactic dependency tag of this token in the Roman Empire Wikipedia article given its lexical context and dependency/sequence graph.",
    ),
    "amazon_ratings": DatasetSpec(
        name="amazon_ratings",
        num_classes=5,
        primary_metric="accuracy",
        is_heterophilous=True,
        class_names=[
            "3.5_Stars",
            "4.0_Stars",
            "4.5_Stars",
            "5.0_Stars_Standard",
            "5.0_Stars_Top",
        ],
        task_prompt_header="Predict the average product rating tier on Amazon co-purchasing metadata based on product description and co-purchase links.",
    ),
    "chameleon": DatasetSpec(
        name="chameleon",
        num_classes=5,
        primary_metric="accuracy",
        is_heterophilous=True,
        class_names=[
            "Traffic_Tier_1_Lowest",
            "Traffic_Tier_2_Low",
            "Traffic_Tier_3_Medium",
            "Traffic_Tier_4_High",
            "Traffic_Tier_5_Highest",
        ],
        task_prompt_header="Classify the Wikipedia page on chameleons into its average monthly traffic quintile using page text features and hyperlinks.",
    ),
    "squirrel": DatasetSpec(
        name="squirrel",
        num_classes=5,
        primary_metric="accuracy",
        is_heterophilous=True,
        class_names=[
            "Traffic_Tier_1_Lowest",
            "Traffic_Tier_2_Low",
            "Traffic_Tier_3_Medium",
            "Traffic_Tier_4_High",
            "Traffic_Tier_5_Highest",
        ],
        task_prompt_header="Classify the Wikipedia page on squirrels into its average monthly traffic quintile using page text features and hyperlinks.",
    ),
    "actor": DatasetSpec(
        name="actor",
        num_classes=5,
        primary_metric="accuracy",
        is_heterophilous=True,
        class_names=[
            "Actor_Cluster_A",
            "Actor_Cluster_B",
            "Actor_Cluster_C",
            "Actor_Cluster_D",
            "Actor_Cluster_E",
        ],
        task_prompt_header="Classify the film actor Wikipedia entity into its functional category using biographical keywords and co-occurrence edges.",
    ),
    "wikics": DatasetSpec(
        name="wikics",
        num_classes=10,
        primary_metric="accuracy",
        is_heterophilous=False,
        class_names=[
            "Computational_Linguistics",
            "Databases",
            "Operating_Systems",
            "Computer_Architecture",
            "Computer_Security",
            "Internet_Protocols",
            "Computer_File_Systems",
            "Distributed_Computing_Architecture",
            "Web_Technology",
            "Programming_Language_Topics",
        ],
        task_prompt_header="Classify the Computer Science Wikipedia article into its branch using article text and hyperlink neighborhood.",
    ),
    "ogbn_arxiv": DatasetSpec(
        name="ogbn_arxiv",
        num_classes=40,
        primary_metric="accuracy",
        is_heterophilous=False,
        class_names=[f"cs.{code}" for code in [
            "NA", "MM", "LO", "CY", "CR", "DC", "HC", "CE", "NI", "CC",
            "AI", "MA", "GL", "NE", "SC", "AR", "CV", "GR", "ET", "SY",
            "CG", "OH", "PL", "SE", "LG", "SI", "RO", "IT", "PF", "CL",
            "IR", "MS", "FL", "DS", "OS", "GT", "DB", "DL", "DM", "SD",
        ]],
        task_prompt_header="Classify the arXiv CS paper into one of the 40 arXiv CS subject subcategories based on title, abstract, and citation graph.",
    ),
}


def build_tag_prompt(
    dataset_name: str,
    node_text: str,
    neighbor_summaries: Optional[List[str]] = None,
    max_chars: int = 1200,
    strict_text: bool = True,
) -> str:
    """Format a semantic Text-Attributed Graph prompt with real label descriptions."""
    if dataset_name not in DATASET_REGISTRY:
        raise KeyError(f"Unknown dataset '{dataset_name}'. Registered: {sorted(DATASET_REGISTRY)}")
    spec = DATASET_REGISTRY[dataset_name]

    cleaned = (node_text or "").strip()
    if strict_text and not cleaned:
        raise ValueError(
            f"Empty node_text is forbidden for '{dataset_name}' when strict_text=True."
        )
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rstrip() + "..."

    sections = [
        f"Task: {spec.task_prompt_header}",
        f"Target Node Text: {cleaned}" if cleaned else "Target Node Text: [Unavailable]",
    ]
    if neighbor_summaries:
        trimmed = [s.strip()[:240] for s in neighbor_summaries if s and s.strip()]
        if trimmed:
            nei_block = "\n".join(f"- Neighbor {idx + 1}: {txt}" for idx, txt in enumerate(trimmed))
            sections.append(f"Neighborhood Context:\n{nei_block}")

    options = ", ".join(spec.class_names)
    sections.append(f"Candidate Labels: {options}")
    sections.append("Answer:")
    return "\n\n".join(sections)
