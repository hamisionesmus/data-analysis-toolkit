"""
Data Loading Module
Handles data ingestion from various sources with validation and preprocessing
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Union
import logging
from pathlib import Path
import requests
from io import StringIO
import sqlalchemy as sa
from sqlalchemy import create_engine
import json

logger = logging.getLogger(__name__)

class DataLoader:
    """Advanced data loader supporting multiple sources and formats"""

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self._setup_logging()

    def _setup_logging(self):
        """Configure logging for data loading operations"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )

    def load_csv(self, file_path: Union[str, Path], **kwargs) -> pd.DataFrame:
        """Load data from CSV file with advanced options"""
        try:
            logger.info(f"Loading CSV from {file_path}")

            # Handle different encodings
            encodings = ['utf-8', 'latin1', 'iso-8859-1']
            df = None

            for encoding in encodings:
                try:
                    df = pd.read_csv(file_path, encoding=encoding, **kwargs)
                    logger.info(f"Successfully loaded with encoding: {encoding}")
                    break
                except UnicodeDecodeError:
                    continue

            if df is None:
                raise ValueError(f"Could not decode file {file_path} with any encoding")

            # Basic data quality checks
            self._validate_dataframe(df)
            logger.info(f"Loaded {len(df)} rows, {len(df.columns)} columns")

            return df

        except Exception as e:
            logger.error(f"Error loading CSV: {e}")
            raise

    def load_from_api(self, url: str, headers: Optional[Dict] = None,
                     params: Optional[Dict] = None) -> pd.DataFrame:
        """Load data from REST API"""
        try:
            logger.info(f"Loading data from API: {url}")

            response = requests.get(url, headers=headers, params=params)
            response.raise_for_status()

            # Try different data formats
            if 'application/json' in response.headers.get('content-type', ''):
                data = response.json()
                if isinstance(data, list):
                    df = pd.DataFrame(data)
                else:
                    # Handle nested JSON
                    df = pd.json_normalize(data)
            else:
                # Assume CSV-like data
                df = pd.read_csv(StringIO(response.text))

            self._validate_dataframe(df)
            logger.info(f"Loaded {len(df)} rows from API")

            return df

        except Exception as e:
            logger.error(f"Error loading from API: {e}")
            raise

    def load_from_database(self, connection_string: str, query: str,
                          **kwargs) -> pd.DataFrame:
        """Load data from database using SQL query"""
        try:
            logger.info("Loading data from database")

            engine = create_engine(connection_string)
            df = pd.read_sql_query(query, engine, **kwargs)

            self._validate_dataframe(df)
            logger.info(f"Loaded {len(df)} rows from database")

            return df

        except Exception as e:
            logger.error(f"Error loading from database: {e}")
            raise

    def load_multiple_sources(self, sources: List[Dict]) -> pd.DataFrame:
        """Load and merge data from multiple sources"""
        dfs = []

        for source in sources:
            source_type = source.get('type')
            config = source.get('config', {})

            if source_type == 'csv':
                df = self.load_csv(**config)
            elif source_type == 'api':
                df = self.load_from_api(**config)
            elif source_type == 'database':
                df = self.load_from_database(**config)
            else:
                raise ValueError(f"Unsupported source type: {source_type}")

            dfs.append(df)

        # Merge all dataframes
        if len(dfs) == 1:
            return dfs[0]
        else:
            merged_df = dfs[0]
            for df in dfs[1:]:
                # Find common columns for merging
                common_cols = set(merged_df.columns) & set(df.columns)
                if common_cols:
                    merged_df = pd.merge(merged_df, df, on=list(common_cols), how='outer')
                else:
                    # Concatenate if no common columns
                    merged_df = pd.concat([merged_df, df], ignore_index=True)

            logger.info(f"Merged {len(dfs)} sources into {len(merged_df)} rows")
            return merged_df

    def _validate_dataframe(self, df: pd.DataFrame):
        """Perform basic data validation"""
        if df.empty:
            raise ValueError("Loaded dataframe is empty")

        # Check for completely null columns
        null_cols = df.columns[df.isnull().all()]
        if len(null_cols) > 0:
            logger.warning(f"Found completely null columns: {list(null_cols)}")

        # Check data types
        for col in df.columns:
            if df[col].dtype == 'object':
                # Check if numeric columns are stored as strings
                try:
                    pd.to_numeric(df[col], errors='coerce')
                    logger.warning(f"Column '{col}' contains numeric data as strings")
                except:
                    pass

    def get_data_summary(self, df: pd.DataFrame) -> Dict:
        """Generate comprehensive data summary"""
        summary = {
            'shape': df.shape,
            'columns': list(df.columns),
            'dtypes': df.dtypes.to_dict(),
            'missing_values': df.isnull().sum().to_dict(),
            'duplicate_rows': df.duplicated().sum(),
            'numeric_summary': df.describe().to_dict(),
        }

        # Categorical columns summary
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        if len(categorical_cols) > 0:
            summary['categorical_summary'] = df[categorical_cols].describe().to_dict()

        return summary

    def save_data_summary(self, df: pd.DataFrame, output_path: Union[str, Path]):
        """Save data summary to JSON file"""
        summary = self.get_data_summary(df)

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w') as f:
            json.dump(summary, f, indent=2, default=str)

        logger.info(f"Data summary saved to {output_path}")