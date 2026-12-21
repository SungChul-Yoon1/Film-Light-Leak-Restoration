from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parents[1]
ratings = pd.read_csv(root / 'data/real_photo_ratings.csv')
criteria = ['removal', 'structure', 'color', 'context', 'artifacts']
ratings['mean'] = ratings[criteria].mean(axis=1)
groups = ratings.groupby(['experiment', 'method'])
summary = groups[criteria + ['mean']].mean().join(groups[['best', 'imputed']].sum())
print(summary.round(3).to_string())
