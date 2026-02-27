"""
expression_utils.py — Utility module for target gene expression validation.

Provides functions for:
- Loading configuration
- Gene ID resolution (HGNC symbol → Ensembl, UniProt, Entrez)
- Cached HTTP requests
- Fetching expression data from HPA, ProteomicsDB, CCLE/DepMap, ARCHS4
- Loading local mass spec and RNA-seq data
- Building cross-source evidence tables
- Visualization (heatmap, dot plot, styled table)
"""

import hashlib
import json
import time
import zipfile
import io
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import requests
import seaborn as sns
import yaml


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def load_config(config_path: str = "config_targets.yaml") -> dict:
    """Load YAML configuration file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------

def _cache_path(url: str, cache_dir: Path) -> Path:
    """Return the cache file path for a given URL."""
    url_hash = hashlib.md5(url.encode()).hexdigest()
    return cache_dir / f"{url_hash}.json"


def _cache_is_valid(cache_file: Path, expiry_days: int) -> bool:
    """Check if a cache file exists and is not expired."""
    if not cache_file.exists():
        return False
    age_seconds = time.time() - cache_file.stat().st_mtime
    return age_seconds < expiry_days * 86400


def cached_request(url: str, cache_dir: Path, expiry_days: int = 7,
                   delay: float = 1.0, params: dict = None) -> dict | str:
    """
    GET request with file-based caching.
    Returns parsed JSON if Content-Type is JSON, otherwise raw text.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_key = url if params is None else url + json.dumps(params, sort_keys=True)
    cf = _cache_path(cache_key, cache_dir)

    if _cache_is_valid(cf, expiry_days):
        with open(cf, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("_raw_text") if data.get("_is_text") else data

    time.sleep(delay)
    resp = requests.get(url, params=params, timeout=60)
    resp.raise_for_status()

    content_type = resp.headers.get("Content-Type", "")
    if "json" in content_type or "javascript" in content_type:
        data = resp.json()
        with open(cf, "w", encoding="utf-8") as f:
            json.dump(data, f)
        return data
    else:
        wrapper = {"_is_text": True, "_raw_text": resp.text}
        with open(cf, "w", encoding="utf-8") as f:
            json.dump(wrapper, f)
        return resp.text


def cached_download(url: str, filename: str, cache_dir: Path,
                    expiry_days: int = 7) -> Path:
    """Download a file to cache_dir/filename if not already cached."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / filename
    if _cache_is_valid(dest, expiry_days):
        return dest

    resp = requests.get(url, timeout=120, stream=True)
    resp.raise_for_status()
    with open(dest, "wb") as f:
        for chunk in resp.iter_content(chunk_size=8192):
            f.write(chunk)
    return dest


# ---------------------------------------------------------------------------
# Gene ID Resolution
# ---------------------------------------------------------------------------

def resolve_gene_ids(symbols: list[str], cache_dir: Path = None,
                     expiry_days: int = 7) -> pd.DataFrame:
    """
    Query MyGene.info to map HGNC symbols to Ensembl, UniProt, and Entrez IDs.

    Returns a DataFrame with columns: symbol, ensembl, uniprot, entrez
    """
    # Use POST batch endpoint for efficiency
    url = "https://mygene.info/v3/query"

    # Deduplicate while preserving order
    unique_symbols = list(dict.fromkeys(symbols))

    # Check cache first
    if cache_dir is not None:
        cache_file = cache_dir / "gene_id_mapping.json"
        if _cache_is_valid(cache_file, expiry_days):
            with open(cache_file, "r", encoding="utf-8") as f:
                cached = json.load(f)
            df = pd.DataFrame(cached)
            # Check if all requested symbols are in the cache
            if set(unique_symbols).issubset(set(df["symbol"])):
                return df[df["symbol"].isin(unique_symbols)].reset_index(drop=True)

    # Batch query
    results = []
    batch_size = 100
    for i in range(0, len(unique_symbols), batch_size):
        batch = unique_symbols[i:i + batch_size]
        query = ",".join(batch)
        resp = requests.post(
            url,
            data={
                "q": query,
                "scopes": "symbol",
                "fields": "symbol,ensembl.gene,uniprot.Swiss-Prot,entrezgene",
                "species": "human",
            },
            timeout=30,
        )
        resp.raise_for_status()
        results.extend(resp.json())
        if i + batch_size < len(unique_symbols):
            time.sleep(0.5)

    rows = []
    for hit in results:
        if hit.get("notfound"):
            rows.append({
                "symbol": hit.get("query", ""),
                "ensembl": None,
                "uniprot": None,
                "entrez": None,
            })
            continue

        # Extract Ensembl gene ID
        ensembl = hit.get("ensembl", {})
        if isinstance(ensembl, list):
            ensembl_id = ensembl[0].get("gene") if ensembl else None
        else:
            ensembl_id = ensembl.get("gene")

        # Extract UniProt accession
        uniprot = hit.get("uniprot", {})
        if isinstance(uniprot, dict):
            sp = uniprot.get("Swiss-Prot", "")
            if isinstance(sp, list):
                uniprot_id = sp[0] if sp else None
            else:
                uniprot_id = sp or None
        else:
            uniprot_id = None

        rows.append({
            "symbol": hit.get("symbol", hit.get("query", "")),
            "ensembl": ensembl_id,
            "uniprot": uniprot_id,
            "entrez": str(hit.get("entrezgene", "")) or None,
        })

    df = pd.DataFrame(rows)

    # Cache the results
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        df.to_json(cache_dir / "gene_id_mapping.json", orient="records", indent=2)

    return df


# ---------------------------------------------------------------------------
# Human Protein Atlas
# ---------------------------------------------------------------------------

def fetch_hpa_celline(genes: list[str], cell_lines: list[str],
                      cache_dir: Path, expiry_days: int = 7) -> pd.DataFrame:
    """
    Download HPA cell line RNA expression data and filter to target genes/cell lines.
    Returns DataFrame with columns: gene, cell_line, ntpm, source
    """
    url = "https://www.proteinatlas.org/download/rna_celline.tsv.zip"
    zip_path = cached_download(url, "rna_celline.tsv.zip", cache_dir, expiry_days)

    with zipfile.ZipFile(zip_path, "r") as zf:
        tsv_name = zf.namelist()[0]
        with zf.open(tsv_name) as f:
            df = pd.read_csv(f, sep="\t")

    # Standardize column names
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # Find the gene name and cell line columns
    gene_col = next((c for c in df.columns if c in ("gene_name", "gene name", "gene")), df.columns[1])
    cell_col = next((c for c in df.columns if "cell_line" in c or "cell line" in c), None)
    ntpm_col = next((c for c in df.columns if c == "ntpm" or c == "nTPM"), None)
    if ntpm_col is None:
        # Fall back to tpm or ptpm
        ntpm_col = next((c for c in df.columns if "tpm" in c.lower()), df.columns[-1])

    # Build cell line matching patterns
    cell_patterns = []
    for cl in cell_lines:
        cl_clean = cl.upper().replace("-", "").replace(" ", "")
        cell_patterns.append(cl_clean)

    def matches_cell_line(name, patterns):
        name_clean = str(name).upper().replace("-", "").replace(" ", "")
        return any(p in name_clean or name_clean in p for p in patterns)

    # Filter
    mask_gene = df[gene_col].isin(genes)
    mask_cell = df[cell_col].apply(lambda x: matches_cell_line(x, cell_patterns))
    filtered = df[mask_gene & mask_cell].copy()

    result = pd.DataFrame({
        "gene": filtered[gene_col].values,
        "cell_line": filtered[cell_col].values,
        "value": pd.to_numeric(filtered[ntpm_col], errors="coerce").values,
        "unit": "nTPM",
        "source": "HPA",
        "data_type": "RNA",
    })

    return result.dropna(subset=["value"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# ProteomicsDB
# ---------------------------------------------------------------------------

def fetch_proteomicsdb(genes_df: pd.DataFrame, cell_lines: list[str],
                       cache_dir: Path, expiry_days: int = 7) -> pd.DataFrame:
    """
    Query ProteomicsDB for protein expression in cell lines.
    genes_df must have columns: symbol, uniprot
    """
    rows = []
    cell_patterns = [cl.upper().replace("-", "").replace(" ", "") for cl in cell_lines]

    for _, gene in genes_df.iterrows():
        uniprot_id = gene.get("uniprot")
        if not uniprot_id or pd.isna(uniprot_id):
            continue

        url = (
            f"https://www.proteomicsdb.org/proteomicsdb/logic/api/"
            f"proteinexpression.xsodata/InputParams("
            f"PROTEINFILTER='{uniprot_id}',"
            f"SCOPE_ID=2,"
            f"TISSUE_ID_SELECTION='',"
            f"TISSUE_CATEGORY_SELECTION='cell line',"
            f"CALCULATION_METHOD=0,"
            f"EXP_ID=-1"
            f")/Results?$format=json"
        )

        try:
            data = cached_request(url, cache_dir, expiry_days, delay=1.0)
        except Exception as e:
            print(f"  Warning: ProteomicsDB query failed for {gene['symbol']} ({uniprot_id}): {e}")
            continue

        # Parse OData response
        results = []
        if isinstance(data, dict):
            results = data.get("d", {}).get("results", [])

        for entry in results:
            tissue = entry.get("TISSUE_NAME", "")
            tissue_clean = str(tissue).upper().replace("-", "").replace(" ", "")
            if any(p in tissue_clean or tissue_clean in p for p in cell_patterns):
                rows.append({
                    "gene": gene["symbol"],
                    "cell_line": tissue,
                    "value": entry.get("NORMALIZED_INTENSITY") or entry.get("LOG2_INTENSITY"),
                    "unit": "normalized_intensity",
                    "source": "ProteomicsDB",
                    "data_type": "Protein",
                })

    if not rows:
        return pd.DataFrame(columns=["gene", "cell_line", "value", "unit", "source", "data_type"])

    return pd.DataFrame(rows).dropna(subset=["value"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# CCLE / DepMap
# ---------------------------------------------------------------------------

def load_ccle_expression(genes_df: pd.DataFrame, cell_lines: list[str],
                         cache_dir: Path) -> pd.DataFrame:
    """
    Load DepMap CCLE expression data. The user must download the file manually.

    Expected files in cache_dir:
    - OmicsExpressionProteinCodingGenesTPMLogp1.csv (expression matrix)
    - Model.csv (cell line metadata with DepMap IDs)

    Returns DataFrame with columns: gene, cell_line, value, unit, source, data_type
    """
    expr_file = cache_dir / "OmicsExpressionProteinCodingGenesTPMLogp1.csv"
    model_file = cache_dir / "Model.csv"

    if not expr_file.exists():
        print(
            "  CCLE expression file not found.\n"
            "  Please download 'OmicsExpressionProteinCodingGenesTPMLogp1.csv' from:\n"
            "    https://depmap.org/portal/data_page/\n"
            f"  and place it in: {cache_dir.resolve()}"
        )
        return pd.DataFrame(columns=["gene", "cell_line", "value", "unit", "source", "data_type"])

    if not model_file.exists():
        print(
            "  DepMap Model.csv not found.\n"
            "  Please download 'Model.csv' from:\n"
            "    https://depmap.org/portal/data_page/\n"
            f"  and place it in: {cache_dir.resolve()}"
        )
        return pd.DataFrame(columns=["gene", "cell_line", "value", "unit", "source", "data_type"])

    # Load model metadata to map DepMap IDs to cell line names
    models = pd.read_csv(model_file)
    name_col = next((c for c in models.columns if c in ("CellLineName", "StrippedCellLineName", "cell_line_name")), None)
    id_col = next((c for c in models.columns if c in ("ModelID", "DepMap_ID")), models.columns[0])

    cell_patterns = [cl.upper().replace("-", "").replace(" ", "") for cl in cell_lines]

    def matches(name):
        name_clean = str(name).upper().replace("-", "").replace(" ", "")
        return any(p in name_clean or name_clean in p for p in cell_patterns)

    if name_col:
        matching_models = models[models[name_col].apply(matches)]
    else:
        matching_models = pd.DataFrame()

    if matching_models.empty:
        print(f"  No matching cell lines found in Model.csv for: {cell_lines}")
        return pd.DataFrame(columns=["gene", "cell_line", "value", "unit", "source", "data_type"])

    target_ids = dict(zip(matching_models[id_col], matching_models[name_col]))

    # Load expression matrix (rows = cell lines, columns = genes)
    expr = pd.read_csv(expr_file, index_col=0, nrows=0)  # Just headers first
    # Column format is "GENENAME (ENTREZID)"
    gene_symbols_in_file = {c.split(" (")[0]: c for c in expr.columns}

    target_gene_cols = []
    for _, row in genes_df.iterrows():
        if row["symbol"] in gene_symbols_in_file:
            target_gene_cols.append(gene_symbols_in_file[row["symbol"]])

    if not target_gene_cols:
        print("  No target genes found in CCLE expression file.")
        return pd.DataFrame(columns=["gene", "cell_line", "value", "unit", "source", "data_type"])

    # Read only the relevant columns
    expr = pd.read_csv(expr_file, index_col=0, usecols=[expr_file.name.split("/")[-1] and 0] + [
        list(gene_symbols_in_file.values()).index(c) + 1 for c in target_gene_cols
        if c in gene_symbols_in_file.values()
    ])

    # Simpler approach: read full file and filter
    expr = pd.read_csv(expr_file, index_col=0)
    expr = expr[[c for c in target_gene_cols if c in expr.columns]]
    expr = expr.loc[expr.index.isin(target_ids.keys())]

    rows = []
    for depmap_id, cell_name in target_ids.items():
        if depmap_id not in expr.index:
            continue
        for col in expr.columns:
            gene_symbol = col.split(" (")[0]
            rows.append({
                "gene": gene_symbol,
                "cell_line": cell_name,
                "value": expr.loc[depmap_id, col],
                "unit": "log2(TPM+1)",
                "source": "CCLE",
                "data_type": "RNA",
            })

    return pd.DataFrame(rows).dropna(subset=["value"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# ARCHS4
# ---------------------------------------------------------------------------

def fetch_archs4(genes: list[str], cache_dir: Path,
                 expiry_days: int = 7) -> pd.DataFrame:
    """
    Query ARCHS4 tissue/cell line expression API for each gene.
    Returns median expression across samples.
    """
    rows = []
    for gene in genes:
        url = "https://maayanlab.cloud/archs4/search/loadExpressionTissue.php"
        try:
            data = cached_request(url, cache_dir, expiry_days, delay=0.5,
                                  params={"search": gene, "species": "human"})
        except Exception as e:
            print(f"  Warning: ARCHS4 query failed for {gene}: {e}")
            continue

        if isinstance(data, str):
            try:
                data = json.loads(data)
            except json.JSONDecodeError:
                continue

        if not isinstance(data, dict):
            continue

        # ARCHS4 returns tissue-level data; look for cell line entries
        for tissue_name, expression_val in data.items():
            rows.append({
                "gene": gene,
                "tissue": tissue_name,
                "value": expression_val,
                "unit": "median_expression",
                "source": "ARCHS4",
                "data_type": "RNA",
            })

    if not rows:
        return pd.DataFrame(columns=["gene", "tissue", "value", "unit", "source", "data_type"])

    return pd.DataFrame(rows).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Local Data Loading
# ---------------------------------------------------------------------------

def load_local_mass_spec(data_dir: Path, target_genes: list[str]) -> pd.DataFrame:
    """
    Load mass spec CSV/TSV files from data_dir.
    Flexible column detection for gene name and abundance columns.
    """
    data_dir = Path(data_dir)
    if not data_dir.exists():
        return pd.DataFrame(columns=["gene", "cell_line", "value", "unit", "source", "data_type"])

    files = list(data_dir.glob("*.csv")) + list(data_dir.glob("*.tsv"))
    if not files:
        print(f"  No CSV/TSV files found in {data_dir}")
        return pd.DataFrame(columns=["gene", "cell_line", "value", "unit", "source", "data_type"])

    all_rows = []
    for f in files:
        sep = "\t" if f.suffix == ".tsv" else ","
        df = pd.read_csv(f, sep=sep)
        cols_lower = {c: c.lower() for c in df.columns}

        # Find gene column
        gene_col = None
        for c, cl in cols_lower.items():
            if any(kw in cl for kw in ("gene", "protein", "symbol", "name")):
                gene_col = c
                break
        if gene_col is None:
            gene_col = df.columns[0]

        # Find abundance column
        abund_col = None
        for c, cl in cols_lower.items():
            if any(kw in cl for kw in ("abundance", "intensity", "lfq", "ibaq", "tpm", "value")):
                abund_col = c
                break

        # Find cell line column
        cell_col = None
        for c, cl in cols_lower.items():
            if any(kw in cl for kw in ("cell_line", "cell line", "sample", "condition")):
                cell_col = c
                break

        if abund_col is None:
            # Try numeric columns (skip the gene column)
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if numeric_cols:
                # Assume wide format: each numeric column is a sample
                for nc in numeric_cols:
                    filtered = df[df[gene_col].isin(target_genes)]
                    for _, row in filtered.iterrows():
                        all_rows.append({
                            "gene": row[gene_col],
                            "cell_line": nc,
                            "value": row[nc],
                            "unit": "intensity",
                            "source": "Local Mass Spec",
                            "data_type": "Protein",
                        })
                continue

        if abund_col is not None:
            filtered = df[df[gene_col].isin(target_genes)]
            for _, row in filtered.iterrows():
                all_rows.append({
                    "gene": row[gene_col],
                    "cell_line": row[cell_col] if cell_col else f.stem,
                    "value": row[abund_col],
                    "unit": "intensity",
                    "source": "Local Mass Spec",
                    "data_type": "Protein",
                })

    if not all_rows:
        return pd.DataFrame(columns=["gene", "cell_line", "value", "unit", "source", "data_type"])

    return pd.DataFrame(all_rows).dropna(subset=["value"]).reset_index(drop=True)


def load_local_rnaseq(data_dir: Path, target_genes: list[str]) -> pd.DataFrame:
    """
    Load RNA-seq count/TPM tables from data_dir.
    Supports both wide (gene × sample matrix) and tidy formats.
    """
    data_dir = Path(data_dir)
    if not data_dir.exists():
        return pd.DataFrame(columns=["gene", "cell_line", "value", "unit", "source", "data_type"])

    files = list(data_dir.glob("*.csv")) + list(data_dir.glob("*.tsv"))
    if not files:
        print(f"  No CSV/TSV files found in {data_dir}")
        return pd.DataFrame(columns=["gene", "cell_line", "value", "unit", "source", "data_type"])

    all_rows = []
    for f in files:
        sep = "\t" if f.suffix == ".tsv" else ","
        df = pd.read_csv(f, sep=sep)
        cols_lower = {c: c.lower() for c in df.columns}

        # Find gene column
        gene_col = None
        for c, cl in cols_lower.items():
            if any(kw in cl for kw in ("gene", "symbol", "name", "id")):
                gene_col = c
                break
        if gene_col is None:
            gene_col = df.columns[0]

        # Check if tidy or wide format
        value_col = None
        for c, cl in cols_lower.items():
            if any(kw in cl for kw in ("tpm", "fpkm", "count", "value", "expression")):
                value_col = c
                break

        sample_col = None
        for c, cl in cols_lower.items():
            if any(kw in cl for kw in ("sample", "cell_line", "cell line", "condition")):
                sample_col = c
                break

        if value_col and sample_col:
            # Tidy format
            filtered = df[df[gene_col].isin(target_genes)]
            unit = "TPM" if "tpm" in value_col.lower() else "counts"
            for _, row in filtered.iterrows():
                all_rows.append({
                    "gene": row[gene_col],
                    "cell_line": row[sample_col],
                    "value": row[value_col],
                    "unit": unit,
                    "source": "Local RNA-seq",
                    "data_type": "RNA",
                })
        else:
            # Wide format: gene × sample matrix
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            filtered = df[df[gene_col].isin(target_genes)]
            for nc in numeric_cols:
                for _, row in filtered.iterrows():
                    all_rows.append({
                        "gene": row[gene_col],
                        "cell_line": nc,
                        "value": row[nc],
                        "unit": "expression",
                        "source": "Local RNA-seq",
                        "data_type": "RNA",
                    })

    if not all_rows:
        return pd.DataFrame(columns=["gene", "cell_line", "value", "unit", "source", "data_type"])

    return pd.DataFrame(all_rows).dropna(subset=["value"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Evidence Table
# ---------------------------------------------------------------------------

def build_evidence_table(dfs: dict[str, pd.DataFrame],
                         thresholds: dict = None) -> pd.DataFrame:
    """
    Merge all source DataFrames into a unified evidence table.

    Args:
        dfs: dict mapping source name to DataFrame
             Each DataFrame must have columns: gene, cell_line, value, unit, source, data_type
        thresholds: dict with detection threshold settings

    Returns:
        Unified DataFrame with an added 'detected' column.
    """
    if thresholds is None:
        thresholds = {
            "hpa_ntpm": 1.0,
            "ccle_log2tpm": 1.0,
            "local_rnaseq_tpm": 1.0,
            "local_rnaseq_counts": 10,
        }

    combined = pd.concat(dfs.values(), ignore_index=True)

    # Apply detection thresholds by source
    def is_detected(row):
        src = row["source"]
        val = row["value"]
        if src == "HPA":
            return val >= thresholds.get("hpa_ntpm", 1.0)
        elif src == "CCLE":
            return val >= thresholds.get("ccle_log2tpm", 1.0)
        elif src == "ProteomicsDB":
            return val > 0
        elif src == "Local Mass Spec":
            return val > 0
        elif src == "Local RNA-seq":
            if row.get("unit") == "counts":
                return val >= thresholds.get("local_rnaseq_counts", 10)
            return val >= thresholds.get("local_rnaseq_tpm", 1.0)
        elif src == "ARCHS4":
            return val > 0
        return val > 0

    combined["detected"] = combined.apply(is_detected, axis=1)

    return combined.reset_index(drop=True)


def make_summary_table(evidence: pd.DataFrame,
                       target_genes: list[str]) -> pd.DataFrame:
    """
    Create a gene × (cell_line, source) summary table with detection calls.
    Values: 'High', 'Low', 'Not detected', 'No data'
    """
    if evidence.empty:
        return pd.DataFrame(index=target_genes)

    # Compute percentile rank within each source for classification
    def classify(group):
        if group.empty:
            return group
        group = group.copy()
        median_val = group["value"].median()
        group["level"] = group.apply(
            lambda r: (
                "Not detected" if not r["detected"]
                else "High" if r["value"] >= median_val
                else "Low"
            ),
            axis=1,
        )
        return group

    evidence = evidence.groupby("source", group_keys=False).apply(classify)

    # Pivot to summary
    pivot = evidence.pivot_table(
        index="gene", columns=["cell_line", "source"],
        values="level", aggfunc="first",
    )

    # Add missing genes as "No data"
    for gene in target_genes:
        if gene not in pivot.index:
            pivot.loc[gene] = "No data"

    pivot = pivot.fillna("No data")
    return pivot.loc[pivot.index.isin(target_genes)].sort_index()


# ---------------------------------------------------------------------------
# Visualizations
# ---------------------------------------------------------------------------

def plot_source_barplot(df: pd.DataFrame, source_name: str,
                        value_col: str = "value", unit: str = "",
                        max_genes: int = 50) -> plt.Figure:
    """
    Bar plot of expression values per gene, grouped by cell line.
    For a single data source section.
    """
    if df.empty:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.text(0.5, 0.5, f"No data available from {source_name}",
                ha="center", va="center", transform=ax.transAxes, fontsize=12)
        ax.set_title(source_name)
        return fig

    # Limit number of genes for readability
    top_genes = df.groupby("gene")[value_col].max().nlargest(max_genes).index
    plot_df = df[df["gene"].isin(top_genes)].copy()

    fig, ax = plt.subplots(figsize=(max(12, len(top_genes) * 0.4), 6))
    sns.barplot(data=plot_df, x="gene", y=value_col, hue="cell_line", ax=ax)
    ax.set_title(f"{source_name} Expression", fontsize=14)
    ax.set_ylabel(unit or value_col)
    ax.set_xlabel("")
    plt.xticks(rotation=90, fontsize=8)
    plt.legend(title="Cell Line", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    return fig


def plot_summary_heatmap(evidence: pd.DataFrame,
                         target_genes: list[str] = None,
                         figsize: tuple = None) -> plt.Figure:
    """
    Heatmap of expression across genes × (cell_line, source).
    Color represents within-source percentile rank.
    """
    if evidence.empty:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.text(0.5, 0.5, "No data available for heatmap",
                ha="center", va="center", transform=ax.transAxes)
        return fig

    # Compute percentile rank within each source
    def percentile_rank(group):
        group = group.copy()
        group["pct_rank"] = group["value"].rank(pct=True) * 100
        return group

    ranked = evidence.groupby("source", group_keys=False).apply(percentile_rank)

    # Pivot for heatmap
    pivot = ranked.pivot_table(
        index="gene", columns=["cell_line", "source"],
        values="pct_rank", aggfunc="mean",
    )

    if target_genes:
        genes_present = [g for g in target_genes if g in pivot.index]
        pivot = pivot.loc[genes_present]

    n_genes = len(pivot)
    if figsize is None:
        figsize = (max(10, len(pivot.columns) * 1.5), max(8, n_genes * 0.25))

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        pivot, cmap="YlOrRd", ax=ax, linewidths=0.5,
        cbar_kws={"label": "Percentile Rank (within source)"},
        annot=False, xticklabels=True, yticklabels=True,
    )
    ax.set_title("Cross-Source Expression Summary", fontsize=14)
    ax.set_ylabel("")
    ax.set_xlabel("")

    # Format multi-level column labels
    col_labels = [f"{cl}\n{src}" for cl, src in pivot.columns]
    ax.set_xticklabels(col_labels, rotation=45, ha="right", fontsize=9)
    plt.yticks(fontsize=7)
    plt.tight_layout()
    return fig


def plot_dot_plot(evidence: pd.DataFrame,
                  cell_lines: list[str],
                  figsize: tuple = None) -> plt.Figure:
    """
    Dot plot: x = source, y = gene, size = value magnitude, color = detected.
    Faceted by cell line.
    """
    if evidence.empty:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No data available", ha="center", va="center",
                transform=ax.transAxes)
        return fig

    n_lines = len(cell_lines)
    if figsize is None:
        n_genes = evidence["gene"].nunique()
        figsize = (6 * n_lines, max(6, n_genes * 0.2))

    fig, axes = plt.subplots(1, n_lines, figsize=figsize, sharey=True)
    if n_lines == 1:
        axes = [axes]

    # Compute percentile rank for sizing
    evidence = evidence.copy()
    evidence["pct_rank"] = evidence.groupby("source")["value"].rank(pct=True)

    sources = evidence["source"].unique()

    for ax, cl in zip(axes, cell_lines):
        cl_data = evidence[evidence["cell_line"].str.upper().str.replace("-", "").str.replace(" ", "").str.contains(
            cl.upper().replace("-", "").replace(" ", "")
        )]

        if cl_data.empty:
            ax.set_title(cl)
            continue

        source_map = {s: i for i, s in enumerate(sources)}
        gene_map = {g: i for i, g in enumerate(sorted(cl_data["gene"].unique()))}

        x = cl_data["source"].map(source_map)
        y = cl_data["gene"].map(gene_map)
        sizes = cl_data["pct_rank"] * 200 + 10
        colors = cl_data["detected"].map({True: "#2ecc71", False: "#e74c3c"})

        ax.scatter(x, y, s=sizes, c=colors, alpha=0.7, edgecolors="gray", linewidth=0.5)
        ax.set_xticks(range(len(sources)))
        ax.set_xticklabels(sources, rotation=45, ha="right", fontsize=9)
        ax.set_yticks(range(len(gene_map)))
        ax.set_yticklabels(sorted(cl_data["gene"].unique()), fontsize=7)
        ax.set_title(cl, fontsize=12)
        ax.grid(True, alpha=0.3)

    # Legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#2ecc71',
               markersize=10, label='Detected'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#e74c3c',
               markersize=10, label='Not detected'),
    ]
    fig.legend(handles=legend_elements, loc="upper right", fontsize=10)
    plt.suptitle("Expression Evidence by Source", fontsize=14, y=1.02)
    plt.tight_layout()
    return fig


def style_summary_table(summary: pd.DataFrame) -> "pd.io.formats.style.Styler":
    """
    Apply color-coded styling to the summary table.
    """
    def color_cell(val):
        if val == "High":
            return "background-color: #27ae60; color: white"
        elif val == "Low":
            return "background-color: #f39c12; color: white"
        elif val == "Not detected":
            return "background-color: #e74c3c; color: white"
        elif val == "No data":
            return "background-color: #bdc3c7; color: #7f8c8d"
        return ""

    return summary.style.map(color_cell)
