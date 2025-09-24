"""
Data Visualization Module
Advanced plotting and visualization capabilities for data analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

from typing import Dict, List, Optional, Tuple, Union
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

class DataVisualizer:
    """Advanced data visualization toolkit"""

    def __init__(self, style: str = 'seaborn-v0_8'):
        self.style = style
        plt.style.use(style)
        sns.set_palette("husl")

    def create_comprehensive_eda_plots(self, df: pd.DataFrame,
                                     output_dir: Union[str, Path] = 'visualizations/') -> Dict[str, str]:
        """Create comprehensive EDA plots and save them"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        saved_files = {}

        # 1. Distribution plots for numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            fig = self._plot_numeric_distributions(df, numeric_cols)
            filepath = output_dir / 'numeric_distributions.png'
            fig.savefig(filepath, dpi=300, bbox_inches='tight')
            plt.close(fig)
            saved_files['numeric_distributions'] = str(filepath)

        # 2. Categorical variables analysis
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        if len(categorical_cols) > 0:
            fig = self._plot_categorical_analysis(df, categorical_cols)
            filepath = output_dir / 'categorical_analysis.png'
            fig.savefig(filepath, dpi=300, bbox_inches='tight')
            plt.close(fig)
            saved_files['categorical_analysis'] = str(filepath)

        # 3. Correlation heatmap
        if len(numeric_cols) > 1:
            fig = self._plot_correlation_heatmap(df, numeric_cols)
            filepath = output_dir / 'correlation_heatmap.png'
            fig.savefig(filepath, dpi=300, bbox_inches='tight')
            plt.close(fig)
            saved_files['correlation_heatmap'] = str(filepath)

        # 4. Missing values analysis
        fig = self._plot_missing_values(df)
        filepath = output_dir / 'missing_values.png'
        fig.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close(fig)
        saved_files['missing_values'] = str(filepath)

        # 5. Outlier analysis
        if len(numeric_cols) > 0:
            fig = self._plot_outliers(df, numeric_cols)
            filepath = output_dir / 'outliers.png'
            fig.savefig(filepath, dpi=300, bbox_inches='tight')
            plt.close(fig)
            saved_files['outliers'] = str(filepath)

        logger.info(f"Generated {len(saved_files)} visualization files")
        return saved_files

    def _plot_numeric_distributions(self, df: pd.DataFrame, numeric_cols: List[str]) -> plt.Figure:
        """Plot distributions for numeric columns"""
        n_cols = min(3, len(numeric_cols))
        n_rows = (len(numeric_cols) + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
        if n_rows == 1:
            axes = axes.reshape(1, -1) if n_cols > 1 else [axes]

        for i, col in enumerate(numeric_cols):
            row, col_idx = i // n_cols, i % n_cols
            if n_rows == 1 and n_cols == 1:
                ax = axes[0]
            elif n_rows == 1:
                ax = axes[col_idx]
            else:
                ax = axes[row, col_idx]

            sns.histplot(data=df, x=col, ax=ax, kde=True)
            ax.set_title(f'Distribution of {col}')
            ax.tick_params(axis='x', rotation=45)

        plt.tight_layout()
        return fig

    def _plot_categorical_analysis(self, df: pd.DataFrame, categorical_cols: List[str]) -> plt.Figure:
        """Plot analysis for categorical columns"""
        n_cols = min(2, len(categorical_cols))
        n_rows = (len(categorical_cols) + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 6*n_rows))
        if n_rows == 1 and n_cols == 1:
            axes = [axes]

        for i, col in enumerate(categorical_cols[:n_cols*n_rows]):
            row, col_idx = i // n_cols, i % n_cols
            if n_rows == 1 and n_cols == 1:
                ax = axes[0]
            elif n_rows == 1:
                ax = axes[col_idx]
            else:
                ax = axes[row, col_idx]

            # Get top categories
            top_categories = df[col].value_counts().head(10)
            top_categories.plot(kind='bar', ax=ax)
            ax.set_title(f'Top 10 {col}')
            ax.tick_params(axis='x', rotation=45)

        plt.tight_layout()
        return fig

    def _plot_correlation_heatmap(self, df: pd.DataFrame, numeric_cols: List[str]) -> plt.Figure:
        """Plot correlation heatmap"""
        fig, ax = plt.subplots(figsize=(12, 8))
        correlation_matrix = df[numeric_cols].corr()
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, ax=ax)
        ax.set_title('Correlation Heatmap')
        plt.tight_layout()
        return fig

    def _plot_missing_values(self, df: pd.DataFrame) -> plt.Figure:
        """Plot missing values analysis"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

        # Missing values count
        missing_counts = df.isnull().sum()
        missing_counts = missing_counts[missing_counts > 0]

        if len(missing_counts) > 0:
            missing_counts.plot(kind='bar', ax=ax1)
            ax1.set_title('Missing Values Count')
            ax1.set_ylabel('Count')
            ax1.tick_params(axis='x', rotation=45)

            # Missing values percentage
            missing_percent = (missing_counts / len(df)) * 100
            missing_percent.plot(kind='bar', ax=ax2, color='orange')
            ax2.set_title('Missing Values Percentage')
            ax2.set_ylabel('Percentage')
            ax2.tick_params(axis='x', rotation=45)
        else:
            ax1.text(0.5, 0.5, 'No Missing Values', ha='center', va='center', transform=ax1.transAxes)
            ax2.text(0.5, 0.5, 'No Missing Values', ha='center', va='center', transform=ax2.transAxes)

        plt.tight_layout()
        return fig

    def _plot_outliers(self, df: pd.DataFrame, numeric_cols: List[str]) -> plt.Figure:
        """Plot outlier analysis using box plots"""
        n_cols = min(3, len(numeric_cols))
        n_rows = (len(numeric_cols) + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
        if n_rows == 1:
            axes = axes.reshape(1, -1) if n_cols > 1 else [axes]

        for i, col in enumerate(numeric_cols):
            row, col_idx = i // n_cols, i % n_cols
            if n_rows == 1 and n_cols == 1:
                ax = axes[0]
            elif n_rows == 1:
                ax = axes[col_idx]
            else:
                ax = axes[row, col_idx]

            sns.boxplot(data=df, y=col, ax=ax)
            ax.set_title(f'Outliers in {col}')

        plt.tight_layout()
        return fig

    def create_interactive_dashboard(self, df: pd.DataFrame,
                                   target_col: Optional[str] = None) -> go.Figure:
        """Create interactive dashboard with Plotly"""
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Data Overview', 'Missing Values', 'Feature Distributions', 'Correlations'),
            specs=[[{'type': 'table'}, {'type': 'bar'}],
                   [{'type': 'histogram'}, {'type': 'heatmap'}]]
        )

        # 1. Data overview table
        overview_data = [
            ['Rows', 'Columns', 'Missing Values', 'Duplicate Rows'],
            [len(df), len(df.columns), df.isnull().sum().sum(), df.duplicated().sum()]
        ]

        fig.add_trace(
            go.Table(
                header=dict(values=['Metric', 'Value']),
                cells=dict(values=overview_data)
            ),
            row=1, col=1
        )

        # 2. Missing values bar chart
        missing_data = df.isnull().sum()
        missing_data = missing_data[missing_data > 0]

        if len(missing_data) > 0:
            fig.add_trace(
                go.Bar(x=missing_data.index, y=missing_data.values, name='Missing Values'),
                row=1, col=2
            )

        # 3. Feature distributions (first numeric column)
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            fig.add_trace(
                go.Histogram(x=df[numeric_cols[0]], name=numeric_cols[0]),
                row=2, col=1
            )

        # 4. Correlation heatmap
        if len(numeric_cols) > 1:
            corr_matrix = df[numeric_cols].corr().values
            fig.add_trace(
                go.Heatmap(
                    z=corr_matrix,
                    x=numeric_cols,
                    y=numeric_cols,
                    colorscale='RdBu',
                    zmid=0
                ),
                row=2, col=2
            )

        fig.update_layout(height=800, title_text="Interactive Data Analysis Dashboard")
        return fig

    def plot_feature_importance(self, feature_importance: Dict[str, float],
                              top_n: int = 20) -> plt.Figure:
        """Plot feature importance from ML models"""
        # Sort features by importance
        sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
        top_features = sorted_features[:top_n]

        features, importance = zip(*top_features)

        fig, ax = plt.subplots(figsize=(12, 8))
        bars = ax.barh(range(len(features)), importance)
        ax.set_yticks(range(len(features)))
        ax.set_yticklabels(features)
        ax.set_xlabel('Importance')
        ax.set_title(f'Top {top_n} Feature Importance')

        # Add value labels
        for i, (feature, imp) in enumerate(zip(features, importance)):
            ax.text(imp + 0.01, i, '.3f', va='center')

        plt.tight_layout()
        return fig

    def plot_model_comparison(self, model_results: Dict[str, Dict]) -> plt.Figure:
        """Plot model comparison results"""
        model_names = list(model_results.keys())
        scores = [results.get('best_score', 0) for results in model_results.values()]

        fig, ax = plt.subplots(figsize=(12, 6))
        bars = ax.bar(model_names, scores)
        ax.set_ylabel('Cross-Validation Score')
        ax.set_title('Model Comparison')
        ax.tick_params(axis='x', rotation=45)

        # Add value labels
        for bar, score in zip(bars, scores):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   '.3f', ha='center', va='bottom')

        plt.tight_layout()
        return fig

    def save_plotly_figure(self, fig: go.Figure, filepath: Union[str, Path]):
        """Save Plotly figure as HTML"""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        fig.write_html(str(filepath))
        logger.info(f"Interactive plot saved to {filepath}")