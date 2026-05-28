import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from pathlib import Path
from scipy import stats

warnings.filterwarnings('ignore')

# Set style for better visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['font.size'] = 10

# Load data
csv_path = 'Paths/experiment_summary.csv'
df = pd.read_csv(csv_path)

print("=" * 80)
print("MACHINE LEARNING EXPERIMENT RESULTS ANALYSIS")
print("=" * 80)

# ===== STEP 1: BASIC DATASET INFORMATION =====
print("\n" + "=" * 80)
print("1. BASIC DATASET INFORMATION")
print("=" * 80)

print(f"\nDataset Shape: {df.shape[0]} experiments, {df.shape[1]} features")
print(f"\nExperiment Types:")
print(df['experiment_type'].value_counts())

# Data type corrections
print("\nCleaning data types...")
numeric_cols = ['feature_extraction_time', 'backbone_total_params', 'backbone_trainable_params']
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# ===== STEP 2: BASIC STATISTICS =====
print("\n" + "=" * 80)
print("2. STATISTICAL SUMMARY")
print("=" * 80)

print("\nAccuracy Statistics (Test Accuracy):")
print(df['test_acc'].describe())

print("\nF1 Score Statistics (Weighted):")
print(df['f1_weighted'].describe())

# ===== STEP 3: CLASSIFY SINGLE VS ENSEMBLE =====
print("\n" + "=" * 80)
print("3. SINGLE BACKBONE VS ENSEMBLE MODELS COMPARISON")
print("=" * 80)

df['model_type'] = df['backbones'].apply(lambda x: 'Ensemble' if pd.notna(x) and ',' in str(x) else 'Single')

print(f"\nModel Type Distribution:")
print(df['model_type'].value_counts())

# Compare metrics
comparison = df.groupby('model_type').agg({
    'test_acc': ['mean', 'std', 'min', 'max'],
    'f1_weighted': ['mean', 'std', 'min', 'max'],
    'precision_weighted': ['mean', 'std'],
    'recall_weighted': ['mean', 'std'],
    'linear_probe_total_params': ['mean', 'min', 'max'],
    'feature_extraction_time': ['mean', 'min', 'max']
}).round(4)

print("\nPerformance Comparison (Single vs Ensemble):")
print(comparison)

# Statistical test
single_acc = df[df['model_type'] == 'Single']['test_acc'].dropna()
ensemble_acc = df[df['model_type'] == 'Ensemble']['test_acc'].dropna()

if len(single_acc) > 0 and len(ensemble_acc) > 0:
    t_stat, p_value = stats.ttest_ind(single_acc, ensemble_acc)
    print(f"\nT-test (Single vs Ensemble Accuracy):")
    print(f"  T-statistic: {t_stat:.4f}")
    print(f"  P-value: {p_value:.6f}")
    print(f"  Significant difference: {'Yes' if p_value < 0.05 else 'No'}")

# ===== STEP 4: EXTRACT DATASET INFO =====
print("\n" + "=" * 80)
print("4. EXTRACTING DATASET INFORMATION")
print("=" * 80)

def extract_dataset(run_name):
    run_lower = str(run_name).lower()
    if 'gtsrb' in run_lower: return 'GTSRB'
    elif 'cifar100' in run_lower: return 'CIFAR-100'
    elif 'cifar10' in run_lower: return 'CIFAR-10'
    elif 'eurosat' in run_lower: return 'EuroSAT'
    elif 'svhn' in run_lower: return 'SVHN'
    elif 'imagenet' in run_lower: return 'ImageNet'
    elif 'mnist' in run_lower: return 'MNIST'
    else: return 'Other'

df['dataset'] = df['run_name'].apply(extract_dataset)

print(f"\nDatasets Found:")
print(df['dataset'].value_counts())

# ===== STEP 5: TOP MODELS =====
print("\n" + "=" * 80)
print("5. TOP MODELS BY PERFORMANCE")
print("=" * 80)

top_models = df.nlargest(10, 'test_acc')[['model_name', 'experiment_type', 'dataset', 'test_acc', 'f1_weighted', 'model_type', 'linear_probe_total_params']]
print("\nTop 10 Models by Test Accuracy:")
print(top_models.to_string())

# ===== STEP 6: STATISTICS BY MODEL TYPE =====
print("\n" + "=" * 80)
print("6. STATISTICS BY MODEL TYPE")
print("=" * 80)

stats_by_type = df.groupby('model_type').agg({
    'test_acc': lambda x: f"{x.mean():.4f} +/- {x.std():.4f}",
    'f1_weighted': lambda x: f"{x.mean():.4f} +/- {x.std():.4f}",
    'precision_weighted': lambda x: f"{x.mean():.4f} +/- {x.std():.4f}",
    'recall_weighted': lambda x: f"{x.mean():.4f} +/- {x.std():.4f}",
})

print("\nPerformance Metrics by Model Type (Mean +/- Std):")
print(stats_by_type)

# ===== STEP 7: PERFORMANCE BY DATASET =====
print("\n" + "=" * 80)
print("7. PERFORMANCE BY DATASET")
print("=" * 80)

dataset_stats = df.groupby('dataset').agg({
    'test_acc': ['count', 'mean', 'std', 'min', 'max'],
    'f1_weighted': ['mean', 'std'],
    'best_val_acc': ['mean'],
}).round(4)

print("\nDataset Performance Summary:")
print(dataset_stats)

print("\nBest Model Per Dataset:")
best_per_dataset = df.loc[df.groupby('dataset')['test_acc'].idxmax()]
print(best_per_dataset[['dataset', 'model_name', 'model_type', 'test_acc', 'f1_weighted', 'linear_probe_total_params']].to_string())

# ===== STEP 8: EFFICIENCY ANALYSIS =====
print("\n" + "=" * 80)
print("8. EFFICIENCY ANALYSIS")
print("=" * 80)

df['efficiency_score'] = df['test_acc'] / (df['linear_probe_total_params'] / 1000)

print("\nMost Efficient Models (Top 10 by Accuracy/Parameters ratio):")
efficient_models = df.nlargest(10, 'efficiency_score')[['model_name', 'test_acc', 'linear_probe_total_params', 'efficiency_score']]
print(efficient_models.to_string())

# ===== GENERATE VISUALIZATIONS =====
print("\n" + "=" * 80)
print("9. GENERATING VISUALIZATIONS")
print("=" * 80)

output_dir = Path('analysis_output')
output_dir.mkdir(exist_ok=True)

# FIGURE 1: Boxplot
fig, ax = plt.subplots(figsize=(14, 6))
sns.boxplot(data=df, x='dataset', y='test_acc', hue='model_type', ax=ax, palette='Set2')
ax.set_title('Test Accuracy Distribution by Dataset and Model Type', fontsize=14, fontweight='bold')
ax.set_xlabel('Dataset', fontsize=12)
ax.set_ylabel('Test Accuracy', fontsize=12)
plt.tight_layout()
plt.savefig(output_dir / 'boxplot_accuracy_by_dataset_modeltype.png', dpi=300, bbox_inches='tight')
print(f"Saved: boxplot_accuracy_by_dataset_modeltype.png")
plt.close()

# FIGURE 2: Scatter plot
fig, ax = plt.subplots(figsize=(12, 7))
scatter = ax.scatter(df['linear_probe_total_params'], df['test_acc'], 
                     c=df['model_type'].map({'Single': 0, 'Ensemble': 1}), 
                     s=100, alpha=0.6, cmap='viridis')
ax.set_xlabel('Linear Probe Total Parameters', fontsize=12)
ax.set_ylabel('Test Accuracy', fontsize=12)
ax.set_title('Model Parameters vs Accuracy', fontsize=14, fontweight='bold')
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor='#440154', label='Single'),
                   Patch(facecolor='#31688e', label='Ensemble')]
ax.legend(handles=legend_elements, loc='best')
plt.tight_layout()
plt.savefig(output_dir / 'scatter_parameters_vs_accuracy.png', dpi=300, bbox_inches='tight')
print(f"Saved: scatter_parameters_vs_accuracy.png")
plt.close()

# FIGURE 3: Bar chart
fig, ax = plt.subplots(figsize=(12, 6))
dataset_acc = df.groupby('dataset')['test_acc'].agg(['mean', 'std']).sort_values('mean', ascending=False)
dataset_acc['mean'].plot(kind='bar', ax=ax, color='skyblue', yerr=dataset_acc['std'], capsize=5)
ax.set_title('Average Test Accuracy by Dataset', fontsize=14, fontweight='bold')
ax.set_xlabel('Dataset', fontsize=12)
ax.set_ylabel('Average Test Accuracy', fontsize=12)
ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
plt.tight_layout()
plt.savefig(output_dir / 'bar_accuracy_by_dataset.png', dpi=300, bbox_inches='tight')
print(f"Saved: bar_accuracy_by_dataset.png")
plt.close()

# FIGURE 4: Violin plot
fig, ax = plt.subplots(figsize=(12, 7))
sns.violinplot(data=df, x='model_type', y='test_acc', ax=ax, palette='muted')
ax.set_title('Accuracy Distribution by Model Type', fontsize=14, fontweight='bold')
ax.set_xlabel('Model Type', fontsize=12)
ax.set_ylabel('Test Accuracy', fontsize=12)
plt.tight_layout()
plt.savefig(output_dir / 'violin_accuracy_by_modeltype.png', dpi=300, bbox_inches='tight')
print(f"Saved: violin_accuracy_by_modeltype.png")
plt.close()

# FIGURE 5: F1 Score
fig, ax = plt.subplots(figsize=(12, 6))
f1_by_dataset = df.groupby('dataset')['f1_weighted'].agg(['mean', 'std']).sort_values('mean', ascending=False)
f1_by_dataset['mean'].plot(kind='bar', ax=ax, color='lightcoral', yerr=f1_by_dataset['std'], capsize=5)
ax.set_title('Average Weighted F1-Score by Dataset', fontsize=14, fontweight='bold')
ax.set_xlabel('Dataset', fontsize=12)
ax.set_ylabel('Average F1-Score', fontsize=12)
ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
plt.tight_layout()
plt.savefig(output_dir / 'bar_f1_by_dataset.png', dpi=300, bbox_inches='tight')
print(f"Saved: bar_f1_by_dataset.png")
plt.close()

# FIGURE 6: Boxplot comparison
fig, ax = plt.subplots(figsize=(12, 6))
single_data = df[df['model_type'] == 'Single']
ensemble_data = df[df['model_type'] == 'Ensemble']
positions = [1, 2]
data_to_plot = [single_data['test_acc'].dropna(), ensemble_data['test_acc'].dropna()]
bp = ax.boxplot(data_to_plot, labels=['Single Backbone', 'Ensemble'], patch_artist=True)
for patch, color in zip(bp['boxes'], ['lightblue', 'lightgreen']):
    patch.set_facecolor(color)
ax.set_ylabel('Test Accuracy', fontsize=12)
ax.set_title('Accuracy Comparison: Single vs Ensemble Models', fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(output_dir / 'boxplot_single_vs_ensemble.png', dpi=300, bbox_inches='tight')
print(f"Saved: boxplot_single_vs_ensemble.png")
plt.close()

print("\nAll visualizations saved to 'analysis_output' directory")

# ===== SAVE SUMMARY TABLES =====
print("\n" + "=" * 80)
print("10. SAVING SUMMARY TABLES")
print("=" * 80)

top_20 = df.nlargest(20, 'test_acc')[['model_name', 'experiment_type', 'dataset', 'model_type', 
                                        'test_acc', 'f1_weighted', 'linear_probe_total_params']]
top_20.to_csv(output_dir / 'top_20_models.csv', index=False)
print("Saved: top_20_models.csv")

best_per_dataset_full = df.loc[df.groupby('dataset')['test_acc'].idxmax()]
best_per_dataset_full[['dataset', 'model_name', 'model_type', 'experiment_type', 'test_acc', 
                       'f1_weighted', 'precision_weighted', 'recall_weighted']].to_csv(
                       output_dir / 'best_models_per_dataset.csv', index=False)
print("Saved: best_models_per_dataset.csv")

model_type_stats = df.groupby('model_type').agg({
    'test_acc': ['count', 'mean', 'std', 'min', 'max'],
    'f1_weighted': ['mean', 'std', 'min', 'max'],
    'precision_weighted': ['mean', 'std'],
    'recall_weighted': ['mean', 'std'],
    'linear_probe_total_params': ['mean', 'min', 'max'],
})
model_type_stats.to_csv(output_dir / 'model_type_statistics.csv')
print("Saved: model_type_statistics.csv")

dataset_perf = df.groupby('dataset').agg({
    'test_acc': ['count', 'mean', 'std', 'min', 'max'],
    'f1_weighted': ['mean', 'std', 'min', 'max'],
    'best_val_acc': ['mean'],
})
dataset_perf.to_csv(output_dir / 'dataset_performance_summary.csv')
print("Saved: dataset_performance_summary.csv")

efficiency_ranking = df[['model_name', 'dataset', 'model_type', 'test_acc', 
                         'linear_probe_total_params', 'efficiency_score']].nlargest(20, 'efficiency_score')
efficiency_ranking.to_csv(output_dir / 'efficiency_ranking_top20.csv', index=False)
print("Saved: efficiency_ranking_top20.csv")

print("\nAll summary tables saved to 'analysis_output' directory")
print("\n" + "=" * 80)
print("ANALYSIS COMPLETE!")
print("=" * 80)
