#!/usr/bin/env python3
# Copyright 2025 Martin Sikora <martin.sikora@sund.ku.dk>
#
#  This file is free software: you may copy, redistribute and/or modify it
#  under the terms of the GNU General Public License as published by the
#  Free Software Foundation, either version 2 of the License, or (at your
#  option) any later version.
#
#  This file is distributed in the hope that it will be useful, but
#  WITHOUT ANY WARRANTY; without even the implied warranty of
#  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
#  General Public License for more details.
#
#  You should have received a copy of the GNU General Public License
#  along with this program.  If not, see <http://www.gnu.org/licenses/>.

"""Cut the clustering tree where its children stop being separable by TVD.

``tvd_tree.py`` measures every split. This script uses those measurements as a
*stopping rule for the descent*: starting at the root, a node is split only if
all of its children are separable, i.e. the closest pair of them is at least
``--threshold`` apart in total variation distance; otherwise the descent stops
and that node becomes a cluster.

Why a stopping rule and not a post-hoc collapse. Collapsing final clusters on
TVD merges donors, which changes the palettes the TVD was computed from, so the
answer depends on the order of the merges and single linkage runs away (on one
panel it merged 22 clusters and 192 individuals into one). A stopping rule never
merges anything: it chooses how deep to descend on a fixed donor basis, so the
palettes it reads are the same whatever it decides.

Monotonicity. TVD heights are badly non-monotone with the topology -- on the
panel this was written for, 75 of 105 internal nodes sit above their parent --
so ``tvd_tree.py`` also reports ``split_tvd_min_mono``, each node capped at its
parent. That capped height is for plotting a dendrogram; it cannot change this
cut, and the rule deliberately offers no choice between them. The reason is that
a node is only ever tested after the descent passed every ancestor above it, so
every ancestor is at or above the threshold; the capped height is the running
minimum down that path, hence ``min(raw, something >= threshold)``, which is
below the threshold exactly when the raw height is. Tested across thresholds
from 0.02 to 0.35: identical clusters either way.

Inputs
------
* ``--clusters``   the ``clusters.tsv`` the tree came from. The ``cut_height ==
  -1`` rows give the topology and the sample membership, exactly as in
  ``tvd_tree.py``.
* ``--tvd-tree``   the per-node table written by ``tvd_tree.py --out``.

Output
------
A ``clusters.tsv``-shaped file (``sample_id, cut_height, cluster_id,
cluster_label, group``) carrying the stopped assignment, so the existing panel
machinery consumes it unchanged: ``make_agg_panel_from_clusters.py --height
<tag>`` turns it into a population panel, and aggregation, PCA and the mixture
models follow from there. ``cut_height`` is set to ``--tag`` on every row.

``--out-nodes`` additionally writes one row per *stopped* node with the reason it
stopped, which is what to read when asking why a cluster exists.
"""
import argparse

import numpy as np
import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('-c', '--clusters', dest='clusters', required=True,
                   help='clusters.tsv from cluster_cut.R.')
    p.add_argument('-t', '--tvd-tree', dest='tvd_tree', required=True,
                   help='Per-node table from tvd_tree.py --out.')
    p.add_argument('-o', '--out', dest='out_file', required=True,
                   help='clusters.tsv-shaped output.')
    p.add_argument('--out-nodes', dest='out_nodes', default=None,
                   help='Optional: one row per stopped node, with the reason.')
    p.add_argument('--threshold', type=float, default=None,
                   help='Minimum TVD between the closest pair of a node\'s '
                        'children for the descent to continue. Give this or '
                        '--min-z, not both.')
    p.add_argument('--min-z', dest='min_z', type=float, default=None,
                   help='Descend instead while split_z is at least this, where '
                        'split_z is split_tvd_min in units of the node\'s own '
                        'permutation null (tvd_tree.py --permute). Scale-aware: a '
                        'raw threshold cannot tell a real small split from a noisy '
                        'one, since both land in the same range, while the null '
                        'rescales every node by the floor measured at its own '
                        'size. Read it as an effect size, not a test; see '
                        'tvd_tree.py on why a p-value here would be '
                        'anti-conservative.')
    p.add_argument('--min-size', type=int, default=2,
                   help='A node holding fewer than this many members is not '
                        'split. Default 2: splitting a pair makes two '
                        'singletons, which have no palette of their own.')
    p.add_argument('--min-child-size', type=int, default=1,
                   help='Refuse a split that would create a child below this. '
                        'Default 1 (never refuses). Note the side effect: one '
                        'small child then blocks its large siblings too, which '
                        'at a node of eight children is rarely what is wanted. '
                        'dynamicTreeCut leaves singletons at internal nodes, so '
                        'small clusters are expected; prefer filtering sources '
                        'by size at model time over blocking the descent here.')
    p.add_argument('--tag', default=None,
                   help='Value written in the cut_height column, so the panel '
                        'builder can select these rows. Default: the threshold.')
    p.add_argument('--root', default=None,
                   help='Descend from this cluster_id instead of the tree root. '
                        'Everything outside it keeps its leaf assignment.')
    return p.parse_args()


def parent_id(cid):
    tokens = cid.split('_')
    return '_'.join(tokens[:-1]) if len(tokens) > 1 else None


def main():
    args = parse_args()

    print('__ reading clusters __')
    cl = pd.read_table(args.clusters, dtype=str)
    for col in ('sample_id', 'cut_height', 'cluster_id'):
        if col not in cl.columns:
            raise ValueError(f'clusters file must include column: {col}')
    full = cl[cl['cut_height'] == '-1'].copy()
    full = full[full['cluster_id'].notna() & (full['cluster_id'] != 'unassigned')]
    if full.empty:
        raise ValueError('no cut_height == -1 (full-hierarchy) rows found')
    leaf_of = dict(zip(full['sample_id'], full['cluster_id']))
    group_of = dict(zip(full['sample_id'], full.get('group', pd.Series(dtype=str))))
    print(f'__ {len(leaf_of)} samples, {full["cluster_id"].nunique()} leaf clusters __')

    print('__ reading the per-node TVD table __')
    tv = pd.read_table(args.tvd_tree)
    if (args.threshold is None) == (args.min_z is None):
        raise ValueError('give exactly one of --threshold and --min-z')
    stat = 'split_tvd_min' if args.threshold is not None else 'split_z'
    cutoff = args.threshold if args.threshold is not None else args.min_z
    need = {'cluster_id', 'n_children', stat}
    missing = need - set(tv.columns)
    if missing:
        raise ValueError(
            f'tvd-tree table is missing {sorted(missing)}. A table with '
            f'child1/child2/merge_tvd columns is the superseded binary form: '
            f'regenerate it with the current tvd_tree.py. A table without '
            f'split_z was written without --permute: rerun tvd_tree.py with it '
            f'to use --min-z.')
    # split_tvd_min, not the capped split_tvd_min_mono: see the module docstring
    # for why the two cannot give different cuts.
    height = dict(zip(tv['cluster_id'].astype(str), tv[stat]))
    # NOT tv['cluster_label']: that label repeats across depths (two nodes at
    # different depths share one label), and make_agg_panel_from_clusters.py
    # uses cluster_label as pop_id, so repeated labels would silently merge
    # clusters in every downstream panel. The cluster_id is unique and is
    # already the name this project's panels use (ibd.C6_7_7_5_2).
    tree_label = dict(zip(tv['cluster_id'].astype(str), tv['cluster_label'].astype(str)))

    # --- the node tree, as tvd_tree.py builds it -------------------------------
    nodes, members = set(), {}
    for sid, cid in leaf_of.items():
        toks = cid.split('_')
        for k in range(1, len(toks) + 1):
            nodes.add('_'.join(toks[:k]))
        members.setdefault(cid, []).append(sid)
    children = {n: [] for n in nodes}
    for n in nodes:
        p = parent_id(n)
        if p is not None and p in children:
            children[p].append(n)
    for n in children:
        children[n].sort()

    n_mem = {}
    for n in sorted(nodes, key=lambda x: len(x.split('_')), reverse=True):
        n_mem[n] = len(members.get(n, [])) + sum(n_mem[c] for c in children[n])

    def samples_under(n):
        out = list(members.get(n, []))
        for c in children[n]:
            out.extend(samples_under(c))
        return out

    roots = ([args.root] if args.root else
             sorted({n for n in nodes if parent_id(n) not in nodes}))
    if args.root and args.root not in nodes:
        raise ValueError(f'--root {args.root} is not a node of this tree')
    print(f'__ descending from {roots} on {stat} >= {cutoff} '
          f'(min size {args.min_size}) __')

    # --- the descent -----------------------------------------------------------
    stopped, stack = [], list(roots)
    while stack:
        n = stack.pop()
        ch = children[n]
        h = height.get(n, np.nan)
        if len(ch) < 2:
            reason = 'terminal'
        elif n_mem[n] < args.min_size:
            reason = f'node under min_size ({n_mem[n]} < {args.min_size})'
        elif min(n_mem[c] for c in ch) < args.min_child_size:
            reason = (f'a child would be under min_child_size '
                      f'({min(n_mem[c] for c in ch)} < {args.min_child_size})')
        elif not np.isfinite(h):
            reason = 'no split height (node absent from the TVD table)'
        elif h < cutoff:
            reason = f'children not separable ({stat} {h:.4f} < {cutoff})'
        else:
            # dynamicTreeCut leaves individuals at internal nodes. Descending
            # past such a node would drop them, so they become a `.self`
            # cluster of their own, which is the convention the panel builder
            # already uses for them.
            if members.get(n):
                stopped.append({'cluster_id': n + '.self',
                                'cluster_label': n + '.self',
                                'cluster_label_tree': tree_label.get(n, ''),
                                'cluster_depth': max(0, len(n.split('_')) - 1),
                                'n_members': len(members[n]),
                                'n_children': 0,
                                'split_tvd': np.nan,
                                'reason': 'self members at a split node'})
            stack.extend(ch)
            continue
        stopped.append({'cluster_id': n,
                        'cluster_label': n,
                        'cluster_label_tree': tree_label.get(n, ''),
                        'cluster_depth': max(0, len(n.split('_')) - 1),
                        'n_members': n_mem[n],
                        'n_children': len(ch),
                        'split_tvd': h,
                        'reason': reason})

    # --- write the assignment --------------------------------------------------
    rows = []
    for s in stopped:
        cid = s['cluster_id']
        under = (members[cid[:-5]] if cid.endswith('.self') else samples_under(cid))
        for sid in under:
            rows.append({'sample_id': sid,
                         'cut_height': args.tag or str(args.threshold),
                         'cluster_id': s['cluster_id'],
                         'cluster_label': s['cluster_label'],
                         'group': group_of.get(sid, '')})
    out = pd.DataFrame(rows).sort_values(['cluster_id', 'sample_id'])
    dup = len(out) - len(set(out['sample_id']))
    if dup:
        raise AssertionError(f'{dup} samples landed in more than one cluster')
    n_lab = out.groupby('cluster_label')['cluster_id'].nunique()
    if (n_lab > 1).any():
        raise AssertionError(
            f'cluster_label is not unique per cluster: '
            f'{n_lab[n_lab > 1].index.tolist()[:5]} -- downstream panels use it '
            f'as pop_id, so repeats would merge clusters')
    lost = set(leaf_of) - set(out['sample_id'])
    if lost:
        raise AssertionError(
            f'{len(lost)} samples are in no cluster, e.g. '
            f'{sorted(lost)[:5]} -- every sample of the tree must be placed')
    out.to_csv(args.out_file, sep='\t', index=False)

    nd = pd.DataFrame(stopped).sort_values(['cluster_depth', 'cluster_id'])
    if args.out_nodes:
        nd.to_csv(args.out_nodes, sep='\t', index=False)

    sizes = nd['n_members']
    print(f'__ done! {len(nd)} clusters over {len(out)} samples; '
          f'sizes {sizes.min()}-{sizes.max()} (median {int(sizes.median())}); '
          f'{int((sizes >= 3).sum())} with 3+ members, usable as a source __')
    print('__ why the descent stopped __')
    for r, k in nd['reason'].str.replace(r' \(.*', '', regex=True).value_counts().items():
        print(f'    {k:4d}  {r}')


if __name__ == '__main__':
    main()
