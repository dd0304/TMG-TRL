"""Plot measured symmetric evaluator CSVs; no embedded or reconstructed results."""
import argparse
import csv
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--summary', type=Path, default=Path('log2/st_direct_eval/mean_sd.csv'))
    p.add_argument('--out', type=Path, default=Path('log2/st_direct_eval/figures'))
    a = p.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with a.summary.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    index = {(r['city'], r['arm'], r['task'], r['subset'], r['control'], r['metric']): r for r in rows}
    arms = ['g', 'gs', 'gt', 'gst']
    colors = ['#444444', '#3878A8', '#59854A', '#AC573C']
    a.out.mkdir(parents=True, exist_ok=True)
    specs = [('spatial', 'all', [('hit_at_1', 'Hit@1'), ('hit_at_3', 'Hit@3'), ('positive_recall_at_5', 'Positive Recall@5')])]
    specs += [('temporal', subset, [('trip_to_text_acc', 'Trip to text'), ('text_to_trip_acc', 'Text to trip'), ('assignment_acc', 'Pair assignment')]) for subset in ('strict', 'equal_text_total')]
    for task, subset, metrics in specs:
        fig, axes = plt.subplots(2, 3, figsize=(11, 6), constrained_layout=True)
        for i, city in enumerate(('bj', 'porto')):
            for j, (metric, title) in enumerate(metrics):
                values = [index[(city, arm, task, subset, 'original', metric)] for arm in arms]
                means = [100 * float(r['mean']) for r in values]
                sd = [100 * float(r['sample_sd']) for r in values]
                axes[i, j].bar([x.upper() for x in arms], means, yerr=sd, color=colors, capsize=3)
                axes[i, j].set(title=f'{city.upper()} — {title}', ylabel='Score (%)', ylim=(0, 105))
                if task == 'temporal':
                    axes[i, j].axhline(50, color='#777777', linestyle='--', linewidth=.8)
        fig.suptitle(f'{task.capitalize()} / {subset}; three-seed mean ± sample SD')
        for suffix in ('pdf', 'png', 'svg'):
            fig.savefig(a.out / f'{task}_{subset}.{suffix}', dpi=300)
        plt.close(fig)
    print('WROTE', a.out)


if __name__ == '__main__':
    main()
