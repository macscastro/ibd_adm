def agg_seed_arg(chrom):
    """--seed for the random donor left out of the between-cluster entries (aggregate_ibd.py). Unset by
    default (a new draw per chromosome and per run). With `aggregation.seed` set, the seed is that value plus
    the chromosome number, so a rerun reproduces the palettes and the left-out donor still differs between
    chromosomes."""
    base = config.get("aggregation", {}).get("seed")
    if base is None:
        return ""
    try:
        return f"--seed {int(base) + int(chrom)}"
    except ValueError:
        return f"--seed {int(base) + sum(ord(c) for c in str(chrom))}"


def cluster_agg_dir(height):
    return f"{PANELS_DIR}/{cluster_panel_name(height)}/aggregation"

def cluster_clust_dir(height):
    return f"{PANELS_DIR}/{cluster_panel_name(height)}/clustering"


def panel_agg_dir(panel):
    return f"{PANELS_DIR}/{panel}/aggregation"


def agg_sample_file(panel, height):
    # Default branches use generated panel files per clustering height.
    if panel == "default":
        return f"{cluster_agg_dir(height)}/panels/default.tsv"
    # Custom branches read user-provided panel definitions.
    if panel in CUSTOM_PANELS:
        return f"{PANELS_CFG_DIR}/{panel}/aggregate.tsv"
    raise ValueError(f"Unknown aggregation panel: {panel}")


DEFAULT_AGG_PANELS = []
if ENABLE_DEFAULT_PIPELINE:
    DEFAULT_AGG_PANELS = [
        f"{cluster_agg_dir(_height)}/panels/default.tsv"
        for _height in CLUSTER_HEIGHTS
    ]

AGG_IBD_POP = []
if ENABLE_DEFAULT_PIPELINE:
    AGG_IBD_POP += expand(
        f"{cluster_agg_dir('{height}')}/tables/{{chrom}}.{PREFIX}.ibd_pop.tsv.gz",
        height=CLUSTER_HEIGHTS,
        chrom=CHROMS,
    )
AGG_IBD_POP += expand(
    f"{panel_agg_dir('{panel}')}/tables/{{chrom}}.{PREFIX}.ibd_pop.tsv.gz",
    panel=CUSTOM_PANELS,
    chrom=CHROMS,
)

AGG_TVD_OUTPUTS = []
DEFAULT_COLOR_MAPS = []
DEFAULT_TVD_PLOTS = []
if ENABLE_DEFAULT_PIPELINE:
    AGG_TVD_OUTPUTS += [
        f"{cluster_agg_dir(_height)}/tables/{PREFIX}.ibd_pop_tvd.tsv"
        for _height in CLUSTER_HEIGHTS
    ]
    DEFAULT_COLOR_MAPS = [
        f"{cluster_agg_dir(_height)}/panels/default_color_map.tsv"
        for _height in CLUSTER_HEIGHTS
    ]
    DEFAULT_TVD_PLOTS = [
        f"{cluster_agg_dir(_height)}/plots/{PREFIX}.ibd_pop_tvd.pdf"
        for _height in CLUSTER_HEIGHTS
    ] + [
        f"{cluster_agg_dir(_height)}/plots/{PREFIX}.ibd_pop_tvd_heatmap.pdf"
        for _height in CLUSTER_HEIGHTS
    ]
if CUSTOM_PANELS_WITH_COLOR:
    AGG_TVD_OUTPUTS += (
        expand(
            f"{panel_agg_dir('{panel}')}/tables/{PREFIX}.ibd_pop_tvd.tsv",
            panel=CUSTOM_PANELS_WITH_COLOR,
        )
        + expand(
            f"{panel_agg_dir('{panel}')}/plots/{PREFIX}.ibd_pop_tvd.pdf",
            panel=CUSTOM_PANELS_WITH_COLOR,
        )
        + expand(
            f"{panel_agg_dir('{panel}')}/plots/{PREFIX}.ibd_pop_tvd_heatmap.pdf",
            panel=CUSTOM_PANELS_WITH_COLOR,
        )
    )

# Per-merge TVD at full tree resolution (base -> leaf), base-donor and
# leaf-donor variants. Additive: reuses the base-height per-sample ibd_pop
# tables (base variant) and a leaf-resolution aggregation (leaf variant); no
# existing stage is changed.
AGG_TVD_TREE_OUTPUTS = []
if ENABLE_DEFAULT_PIPELINE:
    for _base in ("base", "leaf"):
        AGG_TVD_TREE_OUTPUTS += [
            f"{cluster_agg_dir(_height)}/tables/{PREFIX}.ibd_pop_tvd_tree_{_base}.tsv"
            for _height in CLUSTER_HEIGHTS
        ] + [
            f"{cluster_agg_dir(_height)}/tables/{PREFIX}.ibd_pop_tvd_tree_{_base}_pairs.tsv"
            for _height in CLUSTER_HEIGHTS
        ]


# --- TVD-cut clusters: the descent stopping rule --------------------------
# Measuring every split is only half of it. These settings turn the splits into
# a *cut*: the descent from the root stops where a node's children stop being
# separable, so the clusters that exist downstream change. Off by default --
# set aggregation.tvd_cut.thresholds to switch it on.
def tvd_cut_cfg(key, default):
    return config.get("aggregation", {}).get("tvd_cut", {}).get(key, default)

# The per-node permutation null lives on tvd_tree, not tvd_cut: the tree table
# is built whether or not the cut stage runs.
def tvd_tree_cfg(key, default):
    return config.get("aggregation", {}).get("tvd_tree", {}).get(key, default)

TVD_TREE_PERMUTE = int(tvd_tree_cfg("permute", 0))
TVD_TREE_PERMUTE_SEED = int(tvd_tree_cfg("permute_seed", 0))
TVD_PERMUTE_ARG = (f"--permute {TVD_TREE_PERMUTE} "
                   f"--permute-seed {TVD_TREE_PERMUTE_SEED}"
                   if TVD_TREE_PERMUTE > 0 else "")

TVD_CUT_THRESHOLDS = [f"{float(_t):g}" for _t in tvd_cut_cfg("thresholds", [])]
# min_z values descend on split_z instead; they need tvd_tree.permute set, and
# they are tagged "z" in the output names so both kinds can coexist.
TVD_CUT_MIN_Z = [f"{float(_z):g}" for _z in tvd_cut_cfg("min_z", [])]
if TVD_CUT_MIN_Z and TVD_TREE_PERMUTE <= 0:
    raise ValueError("aggregation.tvd_cut.min_z needs aggregation.tvd_tree.permute "
                     "> 0: split_z only exists when the null has been computed")
TVD_CUT_MIN_SIZE = int(tvd_cut_cfg("min_size", 2))
TVD_CUT_MIN_CHILD_SIZE = int(tvd_cut_cfg("min_child_size", 1))
TVD_CUT_DONORS = str(tvd_cut_cfg("donors", "base"))
if TVD_CUT_DONORS not in ("base", "leaf"):
    raise ValueError("aggregation.tvd_cut.donors must be 'base' or 'leaf', "
                     f"got {TVD_CUT_DONORS!r}")

AGG_TVD_CUT_OUTPUTS = []
if ENABLE_DEFAULT_PIPELINE and (TVD_CUT_THRESHOLDS or TVD_CUT_MIN_Z):
    _stems = ([f"{TVD_CUT_DONORS}{_t}" for _t in TVD_CUT_THRESHOLDS]
              + [f"{TVD_CUT_DONORS}z{_z}" for _z in TVD_CUT_MIN_Z])
    AGG_TVD_CUT_OUTPUTS += [
        f"{cluster_clust_dir(_height)}/tvdcut{_s}.{PREFIX}.clusters.tsv"
        for _height in CLUSTER_HEIGHTS for _s in _stems
    ] + [
        f"{cluster_agg_dir(_height)}/panels/tvdcut{_s}.tsv"
        for _height in CLUSTER_HEIGHTS for _s in _stems
    ]

AGG_OUTPUTS = (
    DEFAULT_AGG_PANELS
    + AGG_IBD_POP
    + AGG_TVD_OUTPUTS
    + DEFAULT_COLOR_MAPS
    + DEFAULT_TVD_PLOTS
    + AGG_TVD_TREE_OUTPUTS
    + AGG_TVD_CUT_OUTPUTS
)


if ENABLE_DEFAULT_PIPELINE:
    rule make_default_agg_panel:
        input:
            clusters=(
                f"{cluster_clust_dir('{height}')}/{CLUSTER_DEFAULT_PANEL}.{PREFIX}.clusters.tsv"
            )
        output:
            panel=(
                f"{cluster_agg_dir('{height}')}/panels/default.tsv"
            )
        shell:
            """
            mkdir -p $(dirname {output.panel})
            python3 workflow/scripts/python/make_agg_panel_from_clusters.py \
                --clusters {input.clusters} \
                --height {wildcards.height} \
                --out {output.panel}
            """


if ENABLE_DEFAULT_PIPELINE:
    rule aggregate_ibd_default:
        input:
            ibd_file=RESULTS_DIR + "/ibd_tot/tables/{chrom}." + PREFIX + ".ibd_tot.tsv.gz",
            sample_file=lambda wc: agg_sample_file("default", wc.height),
        output:
            f"{cluster_agg_dir('{height}')}/tables/{{chrom}}.{PREFIX}.ibd_pop.tsv.gz"
        resources:
            aggregation_ibd_jobs=1
        priority:
            80
        params:
            seed_arg=lambda wc: agg_seed_arg(wc.chrom),
        shell:
            """
            mkdir -p $(dirname {output})
            python3 workflow/scripts/python/aggregate_ibd.py -i {input.ibd_file} -s {input.sample_file} -o {output} {params.seed_arg}
            """


if CUSTOM_PANELS:
    rule aggregate_ibd_custom:
        wildcard_constraints:
            panel="|".join(CUSTOM_PANELS)
        input:
            ibd_file=RESULTS_DIR + "/ibd_tot/tables/{chrom}." + PREFIX + ".ibd_tot.tsv.gz",
            sample_file=lambda wc: agg_sample_file(wc.panel, "custom"),
        output:
            f"{panel_agg_dir('{panel}')}/tables/{{chrom}}.{PREFIX}.ibd_pop.tsv.gz"
        resources:
            aggregation_ibd_jobs=1
        priority:
            80
        params:
            seed_arg=lambda wc: agg_seed_arg(wc.chrom),
        shell:
            """
            mkdir -p {PANELS_DIR}/{wildcards.panel}/aggregation/tables
            python3 workflow/scripts/python/aggregate_ibd.py -i {input.ibd_file} -s {input.sample_file} -o {output} {params.seed_arg}
            """


if ENABLE_DEFAULT_PIPELINE:
    rule tvd_default:
        input:
            ibd_files=lambda wc: expand(
                f"{cluster_agg_dir('{height}')}/tables/{{chrom}}.{PREFIX}.ibd_pop.tsv.gz",
                height=wc.height,
                chrom=CHROMS,
            ),
            sample_file=lambda wc: agg_sample_file("default", wc.height),
        output:
            tsv=f"{cluster_agg_dir('{height}')}/tables/{PREFIX}.ibd_pop_tvd.tsv",
        params:
            # scoping key "default": the raw clustering panel, keyed by bare
            # tree cluster_label, is a different pop_id namespace from any
            # custom panel -- see the note above full_cluster_pop_flags() in the
            # Snakefile before adding an override here.
            pop_flags=full_cluster_pop_flags("default"),
        priority:
            75
        shell:
            """
            mkdir -p $(dirname {output.tsv})
            python3 workflow/scripts/python/tvd_matrix.py -s {input.sample_file} {params.pop_flags} -o {output.tsv} {input.ibd_files}
            """

    rule default_color_map:
        input:
            tsv=f"{cluster_agg_dir('{height}')}/tables/{PREFIX}.ibd_pop_tvd.tsv",
        output:
            cmap=f"{cluster_agg_dir('{height}')}/panels/default_color_map.tsv",
        params:
            chroma_min=COLOR_TSNE_CHROMA_MIN,
            chroma_max=COLOR_TSNE_CHROMA_MAX,
            lum_min=COLOR_TSNE_LUM_MIN,
            lum_max=COLOR_TSNE_LUM_MAX,
            gamma_c=COLOR_TSNE_GAMMA_C,
            gamma_l=COLOR_TSNE_GAMMA_L,
            hue_scale=COLOR_TSNE_HUE_SCALE,
            hue_rotate=COLOR_TSNE_HUE_ROTATE,
            hue_spread=COLOR_TSNE_HUE_SPREAD,
            lc_spread=COLOR_TSNE_LC_SPREAD,
            shapes=COLOR_MAP_SHAPES_ARG,
            embedding=COLOR_MAP_EMBEDDING,
            mapping=COLOR_MAP_MAPPING,
        priority:
            70
        shell:
            """
            mkdir -p $(dirname {output.cmap})
            Rscript workflow/scripts/r/make_color_map_mds.R -i {input.tsv} -o {output.cmap} --shapes {params.shapes} --embedding {params.embedding} --mapping {params.mapping} --chroma_min {params.chroma_min} --chroma_max {params.chroma_max} --lum_min {params.lum_min} --lum_max {params.lum_max} --gamma_c {params.gamma_c} --gamma_l {params.gamma_l} --hue_scale {params.hue_scale} --hue_rotate {params.hue_rotate} --hue_spread_mode {params.hue_spread} --lc_spread_mode {params.lc_spread}
            """

    rule tvd_plot_default:
        input:
            tsv=f"{cluster_agg_dir('{height}')}/tables/{PREFIX}.ibd_pop_tvd.tsv",
            color_file=f"{cluster_agg_dir('{height}')}/panels/default_color_map.tsv",
        output:
            pdf=f"{cluster_agg_dir('{height}')}/plots/{PREFIX}.ibd_pop_tvd.pdf",
            pdf_hm=f"{cluster_agg_dir('{height}')}/plots/{PREFIX}.ibd_pop_tvd_heatmap.pdf",
        priority:
            65
        shell:
            """
            mkdir -p $(dirname {output.pdf})
            Rscript workflow/scripts/r/tvd_plot.R -i {input.tsv} -c {input.color_file} -p {output.pdf} -m {output.pdf_hm}
            """

if CUSTOM_PANELS_WITH_COLOR:
    rule tvd_custom:
        wildcard_constraints:
            panel="|".join(CUSTOM_PANELS_WITH_COLOR)
        input:
            ibd_files=lambda wc: expand(
                f"{panel_agg_dir('{panel}')}/tables/{{chrom}}.{PREFIX}.ibd_pop.tsv.gz",
                panel=wc.panel,
                chrom=CHROMS,
            ),
            sample_file=lambda wc: agg_sample_file(wc.panel, "custom"),
        output:
            tsv=f"{panel_agg_dir('{panel}')}/tables/{PREFIX}.ibd_pop_tvd.tsv",
        params:
            pop_flags=lambda wc: full_cluster_pop_flags(wc.panel),
        priority:
            75
        shell:
            """
            mkdir -p {PANELS_DIR}/{wildcards.panel}/aggregation/tables
            python3 workflow/scripts/python/tvd_matrix.py -s {input.sample_file} {params.pop_flags} -o {output.tsv} {input.ibd_files}
            """

    rule tvd_plot_custom:
        wildcard_constraints:
            panel="|".join(CUSTOM_PANELS_WITH_COLOR)
        input:
            tsv=f"{panel_agg_dir('{panel}')}/tables/{PREFIX}.ibd_pop_tvd.tsv",
            color_file=lambda wc: f"{PANELS_CFG_DIR}/{wc.panel}/color_map.tsv",
        output:
            pdf=f"{panel_agg_dir('{panel}')}/plots/{PREFIX}.ibd_pop_tvd.pdf",
            pdf_hm=f"{panel_agg_dir('{panel}')}/plots/{PREFIX}.ibd_pop_tvd_heatmap.pdf",
        priority:
            65
        shell:
            """
            mkdir -p {PANELS_DIR}/{wildcards.panel}/aggregation/plots
            Rscript workflow/scripts/r/tvd_plot.R -i {input.tsv} -c {input.color_file} -p {output.pdf} -m {output.pdf_hm}
            """


# ---------------------------------------------------------------------------
# Per-merge TVD at full tree resolution (base -> leaf)
#
# tvd_matrix.py gives pairwise TVD only between the clusters of one cut height.
# tvd_tree.py instead walks the whole clustering tree and, at every internal
# node, takes the TVD between the palettes of the node's two merging children,
# giving a real merge height for every split from base clusters down to leaf
# clusters. Two donor bases are produced:
#   * base: reuses the base-height per-sample ibd_pop tables (donors = base
#     clusters); a base<->base merge height then equals the matching
#     ibd_pop_tvd.tsv entry exactly.
#   * leaf: a leaf-resolution aggregation (donors = leaf clusters) for finer
#     sub-base differences.
# Both read clusters.tsv (cut_height == -1 rows) for the tree topology; node
# membership is by sample, so the pop_id1 column of the ibd_pop tables is not
# used. Join the output on cluster_id (cluster_label repeats across depths).
if ENABLE_DEFAULT_PIPELINE:

    # leaf-resolution aggregation panel (pop_id = leaf cluster_label)
    rule make_leaf_agg_panel:
        input:
            clusters=(
                f"{cluster_clust_dir('{height}')}/{CLUSTER_DEFAULT_PANEL}.{PREFIX}.clusters.tsv"
            )
        output:
            panel=f"{cluster_agg_dir('{height}')}/panels/leaf.tsv"
        shell:
            """
            mkdir -p $(dirname {output.panel})
            python3 workflow/scripts/python/make_agg_panel_from_clusters.py \
                --clusters {input.clusters} --height -1 --out {output.panel}
            """

    rule aggregate_ibd_leaf:
        input:
            ibd_file=RESULTS_DIR + "/ibd_tot/tables/{chrom}." + PREFIX + ".ibd_tot.tsv.gz",
            sample_file=f"{cluster_agg_dir('{height}')}/panels/leaf.tsv",
        output:
            f"{cluster_agg_dir('{height}')}/tables_leaf/{{chrom}}.{PREFIX}.ibd_pop.tsv.gz"
        resources:
            aggregation_ibd_jobs=1
        priority:
            80
        params:
            seed_arg=lambda wc: agg_seed_arg(wc.chrom),
        shell:
            """
            mkdir -p $(dirname {output})
            python3 workflow/scripts/python/aggregate_ibd.py -i {input.ibd_file} -s {input.sample_file} -o {output} {params.seed_arg}
            """

    # base-donor per-merge TVD: reuse the base-height ibd_pop tables
    rule tvd_tree_base_default:
        input:
            clusters=(
                f"{cluster_clust_dir('{height}')}/{CLUSTER_DEFAULT_PANEL}.{PREFIX}.clusters.tsv"
            ),
            ibd_files=lambda wc: expand(
                f"{cluster_agg_dir('{height}')}/tables/{{chrom}}.{PREFIX}.ibd_pop.tsv.gz",
                height=wc.height,
                chrom=CHROMS,
            ),
        output:
            tsv=f"{cluster_agg_dir('{height}')}/tables/{PREFIX}.ibd_pop_tvd_tree_base.tsv",
            pairs=f"{cluster_agg_dir('{height}')}/tables/{PREFIX}.ibd_pop_tvd_tree_base_pairs.tsv",
        priority:
            75
        shell:
            """
            mkdir -p $(dirname {output.tsv})
            python3 workflow/scripts/python/tvd_tree.py -c {input.clusters} -o {output.tsv} \
                --out-pairs {output.pairs} {TVD_PERMUTE_ARG} {input.ibd_files}
            """

    # leaf-donor per-merge TVD: use the leaf-resolution aggregation
    rule tvd_tree_leaf_default:
        input:
            clusters=(
                f"{cluster_clust_dir('{height}')}/{CLUSTER_DEFAULT_PANEL}.{PREFIX}.clusters.tsv"
            ),
            ibd_files=lambda wc: expand(
                f"{cluster_agg_dir('{height}')}/tables_leaf/{{chrom}}.{PREFIX}.ibd_pop.tsv.gz",
                height=wc.height,
                chrom=CHROMS,
            ),
        output:
            tsv=f"{cluster_agg_dir('{height}')}/tables/{PREFIX}.ibd_pop_tvd_tree_leaf.tsv",
            pairs=f"{cluster_agg_dir('{height}')}/tables/{PREFIX}.ibd_pop_tvd_tree_leaf_pairs.tsv",
        priority:
            75
        shell:
            """
            mkdir -p $(dirname {output.tsv})
            python3 workflow/scripts/python/tvd_tree.py -c {input.clusters} -o {output.tsv} \
                --out-pairs {output.pairs} {TVD_PERMUTE_ARG} {input.ibd_files}
            """


# ---------------------------------------------------------------------------
# TVD-cut clusters (the descent stopping rule)
#
# The rules above measure every split; these two turn the measurements into a
# cut. tvd_cut.py descends from the root and stops where a node's children stop
# being separable, writing a clusters.tsv-shaped table, so the rest of the
# pipeline consumes it unchanged: the panel below is an ordinary aggregation
# panel, and PCA, the mixture models and everything downstream follow from it.
# Switched on by aggregation.tvd_cut.thresholds; see docs/CONFIGURATION.md.
if ENABLE_DEFAULT_PIPELINE and (TVD_CUT_THRESHOLDS or TVD_CUT_MIN_Z):

    rule tvd_cut_default:
        input:
            clusters=(
                f"{cluster_clust_dir('{height}')}/{CLUSTER_DEFAULT_PANEL}.{PREFIX}.clusters.tsv"
            ),
            # the donor basis comes from the wildcard, so both bases can be
            # built side by side and compared on the same thresholds
            tvd=(
                f"{cluster_agg_dir('{height}')}/tables/{PREFIX}"
                f".ibd_pop_tvd_tree_{{donors}}.tsv"
            ),
        output:
            clusters=(f"{cluster_clust_dir('{height}')}/tvdcut{{donors}}{{crit}}{{value}}"
                      f".{PREFIX}.clusters.tsv"),
            nodes=(f"{cluster_clust_dir('{height}')}/tvdcut{{donors}}{{crit}}{{value}}"
                   f".{PREFIX}.stop_nodes.tsv"),
        wildcard_constraints:
            donors=r"base|leaf",
            # "" descends on the raw split_tvd_min, "z" on split_z; keeping them
            # apart in the name lets both kinds sit in one directory
            crit=r"z?",
            value=r"[0-9]+(\.[0-9]+)?",
        priority:
            74
        shell:
            """
            mkdir -p $(dirname {output.clusters})
            python3 workflow/scripts/python/tvd_cut.py \
                --clusters {input.clusters} --tvd-tree {input.tvd} \
                --out {output.clusters} --out-nodes {output.nodes} \
                $([ "{wildcards.crit}" = z ] \
                    && echo --min-z {wildcards.value} \
                    || echo --threshold {wildcards.value}) \
                --min-size {TVD_CUT_MIN_SIZE} \
                --min-child-size {TVD_CUT_MIN_CHILD_SIZE} \
                --tag tvdcut{wildcards.donors}{wildcards.crit}{wildcards.value}
            """

    rule make_tvd_cut_agg_panel:
        input:
            clusters=(f"{cluster_clust_dir('{height}')}/tvdcut{{donors}}{{crit}}{{value}}"
                      f".{PREFIX}.clusters.tsv")
        output:
            panel=f"{cluster_agg_dir('{height}')}/panels/tvdcut{{donors}}{{crit}}{{value}}.tsv"
        wildcard_constraints:
            donors=r"base|leaf",
            crit=r"z?",
            value=r"[0-9]+(\.[0-9]+)?",
        shell:
            """
            mkdir -p $(dirname {output.panel})
            python3 workflow/scripts/python/make_agg_panel_from_clusters.py \
                --clusters {input.clusters} \
                --height tvdcut{wildcards.donors}{wildcards.crit}{wildcards.value} \
                --out {output.panel}
            """
