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

"""Per-split TVD at full tree resolution (base -> leaf), over all children.

The pairwise ``ibd_pop_tvd.tsv`` matrix (tvd_matrix.py) is computed only between
the clusters of one cut height. This script instead walks the *whole* clustering
tree and, at every internal node, computes the IBD-sharing palette of each child
and the total variation distance between *every pair* of them, giving a real
split height for every split from the base clusters down to the leaf clusters.

The label hierarchy is not binary: a node routinely has three to eight children,
so one binary merge height per node both discards most of the comparisons that
exist and has to pick an arbitrary pair. Every child pair is reported instead,
and the per-node table summarises them (min, max, mean). The minimum is the
statistic a stopping rule wants: a node's children are all separable only if the
closest pair of them is.

Inputs
------
* ``--clusters``  the cluster_cut.R ``clusters.tsv``. Only the full-hierarchy rows
  (``cut_height == -1``) are used: they map each cluster_full sample to its leaf
  ``cluster_id`` (the root-to-node path, tokens joined by ``_``), from which the
  entire node tree is reconstructed by prefixing.
* ``files``       the per-chromosome ``*.ibd_pop.tsv.gz`` tables from
  aggregate_ibd.py (columns ``sample1, pop_id2, ibd`` are used). The donor
  resolution of the resulting heights is whatever ``pop_id2`` is in these tables:
  pass the base-height aggregation for base-donor heights, or a leaf-resolution
  aggregation for leaf-donor heights.

A node's palette is the sum of its member samples' IBD to each donor population,
normalised to a distribution; because a node's members are the union of its
children's members, palettes are accumulated up the tree (parent = sum of
children) rather than re-summed per node. ``merge_tvd`` of an internal node is
0.5 * sum_d |p_child1(d) - p_child2(d)|.

Output
------
``--out``, one row per tree node:
``cluster_id, cluster_label, parent_cluster_id, cluster_parent_label,
cluster_depth, n_members, n_children, n_child_pairs, split_tvd_min,
split_tvd_max, split_tvd_mean, split_tvd_min_mono``. The three statistics are
over the node's C(n_children, 2) child pairs and are NA for terminal
(leaf-cluster) nodes, whose children are individuals rather than cluster nodes.
``split_tvd_min_mono`` is ``split_tvd_min`` made monotone down the tree (a node
capped at its parent, i.e. the running minimum from the root), so it never
increases toward the leaves and can be plotted as a dendrogram height directly;
join on ``cluster_id`` to use the raw values.

``--out-pairs`` (optional), one row per child pair:
``cluster_id, cluster_label, cluster_depth, child_a, child_b, child_a_label,
child_b_label, n_members_a, n_members_b, split_tvd``. This is the all-pairs
matrix, in long form, for use as a source filter at model time: two clusters
whose palettes are closer than the threshold should not both be offered to a
mixture model.

Heights need not be monotone with the topology, so a plain "descend while
split_tvd > t" rule can meet a node whose child sits higher. ``tvd_cut.py``
takes an explicit policy for that; see its ``--monotone``.
"""
import argparse

import numpy as np
import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('files', nargs='+',
                   help='Per-chromosome ibd_pop.tsv(.gz) tables (aggregate_ibd.py).')
    p.add_argument('-c', '--clusters', dest='clusters', required=True,
                   help='clusters.tsv from cluster_cut.R.')
    p.add_argument('-o', '--out', dest='out_file', required=True,
                   help='Per-node table: one row per tree node.')
    p.add_argument('--out-pairs', dest='out_pairs', default=None,
                   help='Optional long table: one row per (node, childA, childB) '
                        'pair. This is the all-pairs matrix a source filter uses.')
    return p.parse_args()


# --- cluster_id -> label, mirroring cluster_lib.R (add_cluster_labels) ---------
def cluster_depth_from_id(cid):
    return max(0, len(cid.split('_')) - 1)


def cluster_bits_from_id(cid):
    tokens = cid.split('_')
    if len(tokens) <= 1:
        return ''
    bits = []
    for x in tokens[1:]:
        if x == '1':
            bits.append('0')
        elif x == '2':
            bits.append('1')
        elif x.lstrip('-').isdigit():
            bits.append(str(int(x) % 2))
        else:
            bits.append('0')
    return ''.join(bits)


def bits_to_octal_triplets(bits):
    if len(bits) == 0:
        return '0'
    pad = (3 - (len(bits) % 3)) % 3
    bits = bits + '0' * pad
    return '_'.join(str(int(bits[i:i + 3], 2)) for i in range(0, len(bits), 3))


def cluster_label_from_id(cid):
    return 'C' + bits_to_octal_triplets(cluster_bits_from_id(cid))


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
    leaves = cl[cl['cut_height'] == '-1'][['sample_id', 'cluster_id']].copy()
    leaves = leaves[leaves['cluster_id'].notna() & (leaves['cluster_id'] != 'unassigned')]
    if leaves.empty:
        raise ValueError('no cut_height == -1 (full-hierarchy) rows found in clusters file')
    leaf_of = dict(zip(leaves['sample_id'], leaves['cluster_id']))
    print(f'__ {len(leaf_of)} cluster_full samples; '
          f'{leaves["cluster_id"].nunique()} leaf clusters __')

    print('__ reading ibd_pop tables __')
    dfs = [pd.read_table(f, usecols=['sample1', 'pop_id2', 'ibd']) for f in args.files]
    ibd = pd.concat(dfs, ignore_index=True)
    # sum each recipient sample's IBD to each donor population over chromosomes
    s = ibd.groupby(['sample1', 'pop_id2'], as_index=False)['ibd'].sum()

    donors = sorted(s['pop_id2'].unique())
    d_index = {d: i for i, d in enumerate(donors)}
    D = len(donors)

    # per-sample donor vectors, only for samples that are in the tree (cluster_full)
    s = s[s['sample1'].isin(leaf_of)]
    sample_ids = sorted(s['sample1'].unique())
    row_of = {sid: i for i, sid in enumerate(sample_ids)}
    S = np.zeros((len(sample_ids), D), dtype=float)
    S[s['sample1'].map(row_of).to_numpy(),
      s['pop_id2'].map(d_index).to_numpy()] = s['ibd'].to_numpy()
    print(f'__ {len(sample_ids)} recipients present in IBD data; {D} donor populations __')

    # --- build the node tree from leaf paths -----------------------------------
    nodes = set()
    direct = {}            # node -> summed donor vector of samples whose leaf == node
    members = {}           # node -> member count (accumulated below)
    for sid, cid in leaf_of.items():
        if sid not in row_of:
            continue
        toks = cid.split('_')
        for k in range(1, len(toks) + 1):
            nodes.add('_'.join(toks[:k]))
        if cid not in direct:
            direct[cid] = np.zeros(D, dtype=float)
            members[cid] = 0
        direct[cid] += S[row_of[sid]]
        members[cid] += 1

    children = {n: [] for n in nodes}
    for n in nodes:
        p = parent_id(n)
        if p is not None and p in children:
            children[p].append(n)
    for n in children:
        children[n].sort()

    # accumulate palettes up the tree: node = direct(node) + sum(children)
    depth_of = {n: cluster_depth_from_id(n) for n in nodes}
    order_up = sorted(nodes, key=lambda n: depth_of[n], reverse=True)
    raw = {}
    n_mem = {}
    for n in order_up:
        v = direct.get(n, np.zeros(D, dtype=float)).copy()
        m = members.get(n, 0)
        for c in children[n]:
            v += raw[c]
            m += n_mem[c]
        raw[n] = v
        n_mem[n] = m

    def palette(n):
        tot = raw[n].sum()
        return raw[n] / tot if tot > 0 else raw[n]

    # --- per-split TVD over every child pair -----------------------------------
    # The label hierarchy is not binary, so a node contributes C(k, 2) heights,
    # not one. Palettes are computed once per child and reused across its pairs.
    rows = []
    pair_rows = []
    n_pairs_total = 0
    for n in nodes:
        ch = children[n]
        pal = {c: palette(c) for c in ch}
        tvds = []
        for i in range(len(ch)):
            for j in range(i + 1, len(ch)):
                a, b = ch[i], ch[j]
                t = 0.5 * np.abs(pal[a] - pal[b]).sum()
                tvds.append(t)
                pair_rows.append({
                    'cluster_id': n,
                    'cluster_label': cluster_label_from_id(n),
                    'cluster_depth': depth_of[n],
                    'child_a': a,
                    'child_b': b,
                    'child_a_label': cluster_label_from_id(a),
                    'child_b_label': cluster_label_from_id(b),
                    'n_members_a': n_mem[a],
                    'n_members_b': n_mem[b],
                    'split_tvd': t,
                })
        n_pairs_total += len(tvds)
        rows.append({
            'cluster_id': n,
            'cluster_label': cluster_label_from_id(n),
            'parent_cluster_id': parent_id(n),
            'cluster_parent_label': (cluster_label_from_id(parent_id(n))
                                     if parent_id(n) is not None else None),
            'cluster_depth': depth_of[n],
            'n_members': n_mem[n],
            'n_children': len(ch),
            'n_child_pairs': len(tvds),
            'split_tvd_min': min(tvds) if tvds else np.nan,
            'split_tvd_max': max(tvds) if tvds else np.nan,
            'split_tvd_mean': float(np.mean(tvds)) if tvds else np.nan,
        })

    out = pd.DataFrame(rows).sort_values(['cluster_depth', 'cluster_id']).reset_index(drop=True)

    # --- monotone height: running minimum from the root down -------------------
    tvd_by_id = dict(zip(out['cluster_id'], out['split_tvd_min']))
    mono = {}
    for n in sorted(nodes, key=lambda n: depth_of[n]):          # root -> leaves
        t = tvd_by_id.get(n, np.nan)
        p = parent_id(n)
        if p is None or np.isnan(mono.get(p, np.nan)):
            mono[n] = t
        elif np.isnan(t):
            mono[n] = np.nan
        else:
            mono[n] = min(t, mono[p])
    out['split_tvd_min_mono'] = out['cluster_id'].map(mono)

    print('__ writing output __')
    out.to_csv(args.out_file, sep='\t', index=False)
    if args.out_pairs:
        pairs = (pd.DataFrame(pair_rows)
                 .sort_values(['cluster_depth', 'cluster_id', 'child_a', 'child_b'])
                 .reset_index(drop=True))
        pairs.to_csv(args.out_pairs, sep='\t', index=False)
        print(f'__ {len(pairs)} child pairs written __')
    n_split = int(out['split_tvd_min'].notna().sum())
    n_multi = int((out['n_children'] > 2).sum())
    print(f'__ done! {len(out)} nodes, {n_split} with a split height, '
          f'{n_pairs_total} child pairs ({n_multi} nodes have more than two '
          f'children; every pair of them is reported) __')


if __name__ == '__main__':
    main()
