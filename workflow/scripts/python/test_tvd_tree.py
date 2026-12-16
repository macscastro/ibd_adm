#!/usr/bin/env python3
"""Self-test for tvd_tree.py and tvd_cut.py on a synthetic tree.

Run: python3 workflow/scripts/python/test_tvd_tree.py

Builds a small tree that carries the three cases the real label hierarchies
have and a binary reading gets wrong -- a node with more than two children, an
individual sitting at an internal node, and a child whose TVD height is above
its parent's -- then checks the invariants the downstream panels depend on.
"""
import itertools
import pathlib
import subprocess
import sys
import tempfile

import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent

# leaf cluster per sample. C1 has four children (non-binary); s_self sits at the
# internal node C1 itself; C1_3 splits again.
ASSIGN = {
    's01': 'C1_1', 's02': 'C1_1', 's03': 'C1_2', 's04': 'C1_2',
    's05': 'C1_3_1', 's06': 'C1_3_1', 's07': 'C1_3_2', 's08': 'C1_3_2',
    's09': 'C1_4', 's10': 'C1_4',
    's_self': 'C1',
    's11': 'C2_1', 's12': 'C2_1', 's13': 'C2_2', 's14': 'C2_2',
}
# donor palettes, chosen so C1's children are far apart and C1_3's are close
PALETTE = {
    'C1_1': (9, 1, 0, 0), 'C1_2': (0, 9, 1, 0), 'C1_4': (0, 0, 1, 9),
    'C1_3_1': (1, 1, 5, 3), 'C1_3_2': (1, 1, 5, 3),   # identical -> TVD 0
    'C1': (2, 2, 3, 3),
    'C2_1': (5, 5, 0, 0), 'C2_2': (4, 6, 0, 0),       # close -> small TVD
}
DONORS = ['d1', 'd2', 'd3', 'd4']


def write_inputs(d):
    rows = [{'sample_id': s, 'cut_height': '-1', 'cluster_id': c,
             'cluster_label': c, 'group': 'cluster_full'}
            for s, c in ASSIGN.items()]
    pd.DataFrame(rows).to_csv(d / 'clusters.tsv', sep='\t', index=False)
    ibd = [{'sample1': s, 'pop_id2': dn, 'ibd': float(v)}
           for s, c in ASSIGN.items()
           for dn, v in zip(DONORS, PALETTE[c])]
    pd.DataFrame(ibd).to_csv(d / 'chr1.ibd_pop.tsv.gz', sep='\t', index=False)


def run(script, *args):
    r = subprocess.run([sys.executable, '-I', str(HERE / script), *map(str, args)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f'{script} failed:\n{r.stdout}\n{r.stderr}')
    return r.stdout


def main():
    fails = []

    def check(name, cond, detail=''):
        print(f'{"ok  " if cond else "FAIL"}  {name}{"" if cond else "  -- " + detail}')
        if not cond:
            fails.append(name)

    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        write_inputs(d)
        run('tvd_tree.py', '-c', d / 'clusters.tsv', '-o', d / 'node.tsv',
            '--out-pairs', d / 'pairs.tsv', d / 'chr1.ibd_pop.tsv.gz')
        nd = pd.read_table(d / 'node.tsv').set_index('cluster_id')
        pr = pd.read_table(d / 'pairs.tsv')

        # every pair of children, not just the first two
        internal = {'C1': 4, 'C1_3': 2, 'C2': 2}
        want = sum(len(list(itertools.combinations(range(k), 2)))
                   for k in internal.values())
        check('all child pairs reported', len(pr) == want,
              f'{len(pr)} rows, expected {want}')
        check('C1 contributes 6 pairs, not 1',
              (pr.cluster_id == 'C1').sum() == 6,
              f'{(pr.cluster_id == "C1").sum()}')
        check('no binary-only columns remain',
              not {'child1', 'child2', 'merge_tvd'} & set(nd.columns)
              and not {'child1', 'child2'} & set(pr.columns))

        # the minimum is the statistic, and it is the minimum of the pairs
        for n in internal:
            sub = pr[pr.cluster_id == n].split_tvd
            check(f'{n}: split_tvd_min == min over its pairs',
                  abs(nd.loc[n, 'split_tvd_min'] - sub.min()) < 1e-12,
                  f'{nd.loc[n, "split_tvd_min"]} vs {sub.min()}')
        check('identical children give TVD 0',
              abs(nd.loc['C1_3', 'split_tvd_min']) < 1e-12)
        check('C1_3 sits above its parent (non-monotone case present)',
              nd.loc['C1', 'split_tvd_min'] > nd.loc['C1_3', 'split_tvd_min'])

        # --- the cut -------------------------------------------------------
        prev = None
        for thr in (0.0, 0.05, 0.3, 0.9):
            out = d / f'cut{thr}.tsv'
            run('tvd_cut.py', '-c', d / 'clusters.tsv', '-t', d / 'node.tsv',
                '-o', out, '--out-nodes', d / f'nodes{thr}.tsv',
                '--threshold', thr, '--min-size', 2, '--tag', f'tvdcut{thr}')
            cut = pd.read_table(out)
            check(f'thr {thr}: every sample placed exactly once',
                  sorted(cut.sample_id) == sorted(ASSIGN),
                  f'{len(cut)} rows for {len(ASSIGN)} samples')
            check(f'thr {thr}: cluster_label unique per cluster',
                  cut.groupby('cluster_label').cluster_id.nunique().max() == 1)
            # s_self sits at C1. If the descent split C1 it must have been
            # put in a C1.self cluster; if it stopped at C1 it belongs to C1
            # itself, and there is nothing to pass through.
            got = cut.loc[cut.sample_id == 's_self', 'cluster_id'].iat[0]
            split = (cut.cluster_id != 'C1').all()
            check(f'thr {thr}: the self member is placed correctly',
                  got == ('C1.self' if split else 'C1'),
                  f'{got!r} with C1 {"split" if split else "not split"}')
            n = cut.cluster_id.nunique()
            if prev is not None:
                check(f'thr {thr}: no more clusters than at a lower threshold',
                      n <= prev, f'{n} > {prev}')
            prev = n
        check('a high threshold collapses to the roots', prev == 2, f'{prev}')

    print('\nALL PASS' if not fails else f'\n{len(fails)} FAILED: {fails}')
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
