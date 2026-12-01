from pathlib import Path
import matplotlib.pyplot as plt

# Saved epochs and completed evaluations from the three dated status checks.
labels = ['11/30 02:43', '11/30 12:57', '12/01 09:21']
counts = [[1366, 1812, 2327], [2, 3, 8]]
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout='constrained')
for ax, values, total, title in zip(axes, counts, [2560, 10], ['Saved training epochs', 'Fully evaluated variants']):
    bars = ax.bar(labels, values, color=['#b9cbd3', '#779aad', '#246885'], width=.62)
    ax.bar_label(bars, padding=4)
    ax.set_ylim(0, total*1.12)
    ax.axhline(total, color='gray', linestyle=':', linewidth=1)
    ax.set_title(title)
    ax.set_xlabel('Snapshot time (UTC)')
    ax.spines[['top', 'right']].set_visible(False)
fig.savefig(Path(__file__).with_name('progress.png'), dpi=220)
