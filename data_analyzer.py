"""
Data Analysis Toolkit
A comprehensive Python module for data analysis and visualization
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

class DataAnalyzer:
    def __init__(self, file_path=None, df=None):
        """
        Initialize DataAnalyzer with either a file path or pandas DataFrame

        Args:
            file_path (str): Path to CSV file
            df (pd.DataFrame): Pandas DataFrame
        """
        if file_path:
            self.df = pd.read_csv(file_path)
        elif df is not None:
            self.df = df.copy()
        else:
            raise ValueError("Either file_path or df must be provided")

        self.original_df = self.df.copy()
        self.cleaned_df = None
        self.analysis_results = {}

    def clean_data(self, remove_duplicates=True, handle_missing='auto'):
        """
        Clean the dataset by handling duplicates and missing values

        Args:
            remove_duplicates (bool): Whether to remove duplicate rows
            handle_missing (str): Strategy for missing values ('auto', 'drop', 'fill')
        """
        print("🧹 Cleaning data...")

        # Remove duplicates
        if remove_duplicates:
            initial_rows = len(self.df)
            self.df.drop_duplicates(inplace=True)
            print(f"Removed {initial_rows - len(self.df)} duplicate rows")

        # Handle missing values
        if handle_missing == 'auto':
            # Drop columns with >50% missing values
            missing_percent = self.df.isnull().sum() / len(self.df) * 100
            cols_to_drop = missing_percent[missing_percent > 50].index
            if len(cols_to_drop) > 0:
                self.df.drop(columns=cols_to_drop, inplace=True)
                print(f"Dropped columns with >50% missing values: {list(cols_to_drop)}")

            # Fill remaining missing values
            for col in self.df.columns:
                if self.df[col].dtype == 'object':
                    self.df[col].fillna(self.df[col].mode()[0] if not self.df[col].mode().empty else 'Unknown', inplace=True)
                else:
                    self.df[col].fillna(self.df[col].median(), inplace=True)

        elif handle_missing == 'drop':
            self.df.dropna(inplace=True)
        elif handle_missing == 'fill':
            self.df.fillna(method='ffill', inplace=True)
            self.df.fillna(method='bfill', inplace=True)

        self.cleaned_df = self.df.copy()
        print(f"✅ Data cleaning completed. Shape: {self.df.shape}")
        return self.df

    def get_basic_stats(self):
        """Get basic statistical information about the dataset"""
        print("📊 Generating basic statistics...")

        stats = {
            'shape': self.df.shape,
            'columns': list(self.df.columns),
            'dtypes': self.df.dtypes.to_dict(),
            'missing_values': self.df.isnull().sum().to_dict(),
            'numeric_summary': self.df.describe().to_dict(),
            'categorical_summary': self.df.select_dtypes(include=['object']).describe().to_dict()
        }

        self.analysis_results['basic_stats'] = stats
        return stats

    def create_visualizations(self, output_dir='visualizations/'):
        """Create comprehensive visualizations of the data"""
        print("📈 Creating visualizations...")

        # Set style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")

        # Create subplots for numeric columns
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns

        if len(numeric_cols) > 0:
            # Correlation heatmap
            plt.figure(figsize=(12, 8))
            correlation_matrix = self.df[numeric_cols].corr()
            sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
            plt.title('Correlation Heatmap')
            plt.tight_layout()
            plt.savefig(f'{output_dir}correlation_heatmap.png', dpi=300, bbox_inches='tight')
            plt.close()

            # Distribution plots
            n_cols = min(3, len(numeric_cols))
            n_rows = (len(numeric_cols) + n_cols - 1) // n_cols

            fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
            if n_rows == 1:
                axes = axes.reshape(1, -1)

            for i, col in enumerate(numeric_cols):
                row, col_idx = i // n_cols, i % n_cols
                if n_rows == 1:
                    ax = axes[col_idx]
                else:
                    ax = axes[row, col_idx]

                sns.histplot(data=self.df, x=col, ax=ax, kde=True)
                ax.set_title(f'Distribution of {col}')

            plt.tight_layout()
            plt.savefig(f'{output_dir}distributions.png', dpi=300, bbox_inches='tight')
            plt.close()

        # Categorical columns analysis
        categorical_cols = self.df.select_dtypes(include=['object']).columns

        if len(categorical_cols) > 0:
            n_cols = min(2, len(categorical_cols))
            n_rows = (len(categorical_cols) + n_cols - 1) // n_cols

            fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 6*n_rows))
            if n_rows == 1 and n_cols == 1:
                axes = [axes]
            elif n_rows == 1:
                axes = axes.reshape(1, -1)

            for i, col in enumerate(categorical_cols):
                if i >= n_cols * n_rows:
                    break

                row, col_idx = i // n_cols, i % n_cols
                if n_rows == 1 and n_cols == 1:
                    ax = axes[0]
                elif n_rows == 1:
                    ax = axes[col_idx]
                else:
                    ax = axes[row, col_idx]

                # Get top 10 categories
                top_categories = self.df[col].value_counts().head(10)
                top_categories.plot(kind='bar', ax=ax)
                ax.set_title(f'Top 10 {col}')
                ax.tick_params(axis='x', rotation=45)

            plt.tight_layout()
            plt.savefig(f'{output_dir}categorical_analysis.png', dpi=300, bbox_inches='tight')
            plt.close()

        print(f"✅ Visualizations saved to {output_dir}")

    def generate_report(self, output_file='analysis_report.md'):
        """Generate a comprehensive analysis report"""
        print("📝 Generating analysis report...")

        report = f"""# Data Analysis Report

## Dataset Overview
- **Shape**: {self.df.shape[0]} rows × {self.df.shape[1]} columns
- **Columns**: {', '.join(self.df.columns)}

## Data Types
{chr(10).join([f"- **{col}**: {dtype}" for col, dtype in self.df.dtypes.items()])}

## Missing Values
{chr(10).join([f"- **{col}**: {count}" for col, count in self.df.isnull().sum().items() if count > 0])}

## Statistical Summary
### Numeric Columns
{self.df.describe().to_markdown()}

### Categorical Columns
{self.df.select_dtypes(include=['object']).describe().to_markdown()}

## Key Insights
- Total records: {len(self.df)}
- Columns with missing values: {sum(self.df.isnull().sum() > 0)}
- Potential data quality issues: Check distributions and correlations

## Recommendations
1. Review and handle outliers in numeric columns
2. Consider encoding categorical variables for ML models
3. Validate data integrity and business rules
4. Create additional derived features if needed

---
*Report generated by Data Analysis Toolkit*
"""

        with open(output_file, 'w') as f:
            f.write(report)

        print(f"✅ Report saved to {output_file}")
        return report

    def prepare_for_ml(self, target_column, test_size=0.2, random_state=42):
        """
        Prepare data for machine learning

        Args:
            target_column (str): Name of the target column
            test_size (float): Proportion of data for testing
            random_state (int): Random state for reproducibility

        Returns:
            dict: Dictionary containing train/test splits and preprocessing objects
        """
        print("🤖 Preparing data for machine learning...")

        # Separate features and target
        X = self.df.drop(columns=[target_column])
        y = self.df[target_column]

        # Encode categorical variables
        categorical_cols = X.select_dtypes(include=['object']).columns
        encoders = {}

        for col in categorical_cols:
            encoder = LabelEncoder()
            X[col] = encoder.fit_transform(X[col].astype(str))
            encoders[col] = encoder

        # Encode target if categorical
        if y.dtype == 'object':
            target_encoder = LabelEncoder()
            y = target_encoder.fit_transform(y)
            encoders['target'] = target_encoder

        # Scale numeric features
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            scaler = StandardScaler()
            X[numeric_cols] = scaler.fit_transform(X[numeric_cols])
            encoders['scaler'] = scaler

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

        ml_data = {
            'X_train': X_train,
            'X_test': X_test,
            'y_train': y_train,
            'y_test': y_test,
            'encoders': encoders,
            'feature_names': list(X.columns),
            'target_name': target_column
        }

        self.analysis_results['ml_data'] = ml_data
        print("✅ Data prepared for machine learning")
        return ml_data

def main():
    """Example usage of DataAnalyzer"""
    # This would be used with actual data
    print("Data Analysis Toolkit")
    print("Run with: analyzer = DataAnalyzer('your_data.csv')")

if __name__ == "__main__":
    main()