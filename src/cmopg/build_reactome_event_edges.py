import argparse
import re
from pathlib import Path

import pandas as pd


def parse_depmap_gene_headers(raw_crispr_path):
    """
    Parse DepMap-style gene headers like:
        A1BG (1)
        TP53 (7157)

    Returns:
        symbol_to_entrez
        entrez_to_symbol
    """
    df = pd.read_csv(raw_crispr_path, nrows=1)

    symbol_to_entrez = {}
    entrez_to_symbol = {}

    pat = re.compile(r"^(.+?)\s+\((\d+)\)$")

    for col in df.columns:
        m = pat.match(str(col))
        if not m:
            continue

        symbol = m.group(1).strip()
        entrez = m.group(2).strip()

        symbol_to_entrez[symbol] = entrez
        entrez_to_symbol[entrez] = symbol

    return symbol_to_entrez, entrez_to_symbol


def read_reactome_pathways(pathways_file):
    """
    ReactomePathways.txt commonly has:
      reactome_id, pathway_name, species

    No header.
    """
    rows = []
    with open(pathways_file, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue

            rid, name, species = parts[0], parts[1], parts[2]

            if species != "Homo sapiens":
                continue

            rows.append({
                "reactome_id": rid,
                "name": name,
                "species": species,
            })

    return pd.DataFrame(rows)


def read_reactome_relations(rel_file):
    """
    ReactomePathwaysRelation.txt commonly has:
      parent_id, child_id

    No header.

    We use this to connect lower-level events/reactions to parent pathways.
    """
    rows = []
    with open(rel_file, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue

            rows.append({
                "parent": parts[0],
                "child": parts[1],
            })

    return pd.DataFrame(rows)


def read_ncbi2reactome(ncbi_file, entrez_to_symbol):
    """
    NCBI2Reactome_All_Levels.txt usually contains:
      NCBI Gene ID, Reactome ID, URL, Event Name, Evidence Code, Species

    We keep Homo sapiens rows and only genes present in our DepMap gene universe.
    """
    rows = []

    with open(ncbi_file, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 6:
                continue

            entrez = parts[0].strip()
            reactome_id = parts[1].strip()
            event_name = parts[3].strip()
            species = parts[5].strip()

            if species != "Homo sapiens":
                continue

            if entrez not in entrez_to_symbol:
                continue

            rows.append({
                "gene": entrez_to_symbol[entrez],
                "entrez": entrez,
                "reactome_event": reactome_id,
                "event_name": event_name,
                "species": species,
            })

    return pd.DataFrame(rows)


def main(args):
    raw_crispr = Path(args.raw_crispr)
    reactome_dir = Path(args.reactome_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ncbi_file = reactome_dir / "NCBI2Reactome_All_Levels.txt"
    rel_file = reactome_dir / "ReactomePathwaysRelation.txt"
    pathways_file = reactome_dir / "ReactomePathways.txt"

    for p in [raw_crispr, ncbi_file, rel_file, pathways_file]:
        if not p.exists():
            raise FileNotFoundError(f"Missing required file: {p}")

    symbol_to_entrez, entrez_to_symbol = parse_depmap_gene_headers(raw_crispr)
    print(f"Parsed DepMap gene headers: {len(symbol_to_entrez):,}")

    pathways = read_reactome_pathways(pathways_file)
    relations = read_reactome_relations(rel_file)
    gene_events = read_ncbi2reactome(ncbi_file, entrez_to_symbol)

    print(f"Reactome human pathways/events in pathways file: {len(pathways):,}")
    print(f"Reactome relations: {len(relations):,}")
    print(f"Gene-event mappings in DepMap gene universe: {len(gene_events):,}")

    # All Reactome IDs that are officially listed as pathway IDs.
    pathway_ids = set(pathways["reactome_id"].astype(str))

    # Candidate reaction/event nodes:
    # Keep lower-level Reactome events from NCBI2Reactome.
    # Some of these may be pathways, but they still represent Reactome biological events.
    gene_events = gene_events.drop_duplicates(["gene", "reactome_event"])

    # Link Reactome event to parent pathway if relation exists.
    rel = relations.rename(columns={"child": "reactome_event", "parent": "parent_pathway"})
    event_to_pathway = gene_events[["reactome_event"]].drop_duplicates().merge(
        rel,
        on="reactome_event",
        how="left",
    )

    # Keep parent IDs that are known human pathway IDs where possible.
    event_to_pathway = event_to_pathway[
        event_to_pathway["parent_pathway"].notna()
    ].copy()

    event_to_pathway = event_to_pathway[
        event_to_pathway["parent_pathway"].astype(str).isin(pathway_ids)
    ]

    event_to_pathway = event_to_pathway.drop_duplicates(["reactome_event", "parent_pathway"])

    # Add readable pathway names.
    pathway_names = pathways[["reactome_id", "name"]].rename(
        columns={"reactome_id": "parent_pathway", "name": "pathway_name"}
    )

    event_to_pathway = event_to_pathway.merge(
        pathway_names,
        on="parent_pathway",
        how="left",
    )

    # Save outputs.
    gene_events_out = out_dir / "reactome_gene_event_edges.csv"
    event_pathway_out = out_dir / "reactome_event_pathway_edges.csv"
    event_nodes_out = out_dir / "reactome_event_nodes.csv"

    gene_events[["gene", "reactome_event", "event_name"]].to_csv(
        gene_events_out,
        index=False,
    )

    event_to_pathway[["reactome_event", "parent_pathway", "pathway_name"]].to_csv(
        event_pathway_out,
        index=False,
    )

    event_nodes = gene_events[["reactome_event", "event_name"]].drop_duplicates()
    event_nodes.to_csv(event_nodes_out, index=False)

    print(f"Wrote {gene_events_out}")
    print(f"Wrote {event_pathway_out}")
    print(f"Wrote {event_nodes_out}")
    print(f"Gene-event edges: {len(gene_events):,}")
    print(f"Event-pathway edges: {len(event_to_pathway):,}")
    print(f"Reactome event nodes: {len(event_nodes):,}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_crispr", default="data/raw/CRISPRGeneEffect.csv")
    parser.add_argument("--reactome_dir", default="data/raw/reactome")
    parser.add_argument("--output_dir", default="data/raw/standardized")
    args = parser.parse_args()

    main(args)
