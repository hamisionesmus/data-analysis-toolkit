"""
Main Flask Application for Data Analysis Toolkit
Provides REST API endpoints for data analysis operations
"""

from flask import Flask, request, jsonify, render_template, send_file
from flask_cors import CORS
import pandas as pd
import numpy as np
import json
import os
from datetime import datetime
import traceback
import logging
from werkzeug.utils import secure_filename
import io
import base64

# Import custom modules
from data_analyzer import DataAnalyzer
from data_loader import DataLoader
from model_trainer import ModelTrainer
from visualizer import DataVisualizer
from neural_network import NeuralNetworkTrainer

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

# Configuration
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['ALLOWED_EXTENSIONS'] = {'csv', 'xlsx', 'xls', 'json', 'parquet'}

# Ensure upload directory exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

@app.route('/')
def index():
    """Serve the main web interface"""
    return render_template('index.html')

@app.route('/api/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.utcnow().isoformat(),
        'version': '1.0.0'
    })

@app.route('/api/upload', methods=['POST'])
def upload_file():
    """Upload and analyze data file"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400

        if not allowed_file(file.filename):
            return jsonify({'error': 'File type not allowed'}), 400

        # Save file securely
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # Load and analyze data
        loader = DataLoader()
        data = loader.load_csv(filepath)

        analyzer = DataAnalyzer()
        analysis_results = analyzer.analyze_data(data)

        # Generate visualizations
        visualizer = DataVisualizer()
        plots = visualizer.create_overview_plots(data)

        # Clean up uploaded file
        os.remove(filepath)

        return jsonify({
            'success': True,
            'filename': filename,
            'shape': data.shape,
            'columns': list(data.columns),
            'analysis': analysis_results,
            'plots': plots
        })

    except Exception as e:
        logger.error(f"Upload error: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/analyze', methods=['POST'])
def analyze_data():
    """Perform advanced data analysis"""
    try:
        data = request.get_json()

        if not data or 'dataset' not in data:
            return jsonify({'error': 'No dataset provided'}), 400

        # Convert to DataFrame
        df = pd.DataFrame(data['dataset'])

        analyzer = DataAnalyzer()
        results = analyzer.perform_comprehensive_analysis(df)

        return jsonify({
            'success': True,
            'results': results
        })

    except Exception as e:
        logger.error(f"Analysis error: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/model/train', methods=['POST'])
def train_model():
    """Train machine learning model"""
    try:
        data = request.get_json()

        if not data or 'dataset' not in data or 'target' not in data:
            return jsonify({'error': 'Dataset and target column required'}), 400

        df = pd.DataFrame(data['dataset'])
        target_column = data['target']
        model_type = data.get('model_type', 'random_forest')

        trainer = ModelTrainer()
        results = trainer.train_model(df, target_column, model_type)

        return jsonify({
            'success': True,
            'model_results': results
        })

    except Exception as e:
        logger.error(f"Model training error: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/neural-network/train', methods=['POST'])
def train_neural_network():
    """Train neural network model"""
    try:
        data = request.get_json()

        if not data or 'dataset' not in data:
            return jsonify({'error': 'Dataset required'}), 400

        df = pd.DataFrame(data['dataset'])
        config = data.get('config', {})

        nn_trainer = NeuralNetworkTrainer()
        results = nn_trainer.train_network(df, config)

        return jsonify({
            'success': True,
            'neural_network_results': results
        })

    except Exception as e:
        logger.error(f"Neural network training error: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/visualize', methods=['POST'])
def create_visualization():
    """Generate custom visualizations"""
    try:
        data = request.get_json()

        if not data or 'dataset' not in data:
            return jsonify({'error': 'Dataset required'}), 400

        df = pd.DataFrame(data['dataset'])
        plot_type = data.get('plot_type', 'scatter')
        config = data.get('config', {})

        visualizer = DataVisualizer()
        plot_data = visualizer.create_custom_plot(df, plot_type, config)

        return jsonify({
            'success': True,
            'plot': plot_data
        })

    except Exception as e:
        logger.error(f"Visualization error: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/export', methods=['POST'])
def export_results():
    """Export analysis results"""
    try:
        data = request.get_json()

        if not data or 'results' not in data:
            return jsonify({'error': 'Results data required'}), 400

        export_format = data.get('format', 'json')
        results = data['results']

        if export_format == 'json':
            output = json.dumps(results, indent=2, default=str)
            mime_type = 'application/json'
            filename = f'analysis_results_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'

        elif export_format == 'csv':
            # Convert results to CSV if possible
            if isinstance(results, dict) and 'data' in results:
                df = pd.DataFrame(results['data'])
                output = df.to_csv(index=False)
                mime_type = 'text/csv'
                filename = f'analysis_results_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
            else:
                return jsonify({'error': 'CSV export requires tabular data'}), 400

        else:
            return jsonify({'error': f'Unsupported export format: {export_format}'}), 400

        # Create in-memory file
        buffer = io.BytesIO()
        buffer.write(output.encode('utf-8'))
        buffer.seek(0)

        return send_file(
            buffer,
            mimetype=mime_type,
            as_attachment=True,
            download_name=filename
        )

    except Exception as e:
        logger.error(f"Export error: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/batch-process', methods=['POST'])
def batch_process():
    """Process multiple datasets in batch"""
    try:
        data = request.get_json()

        if not data or 'datasets' not in data:
            return jsonify({'error': 'Datasets array required'}), 400

        datasets = data['datasets']
        operation = data.get('operation', 'analyze')

        results = []

        for i, dataset in enumerate(datasets):
            try:
                df = pd.DataFrame(dataset.get('data', []))

                if operation == 'analyze':
                    analyzer = DataAnalyzer()
                    result = analyzer.analyze_data(df)
                elif operation == 'visualize':
                    visualizer = DataVisualizer()
                    result = visualizer.create_overview_plots(df)
                else:
                    result = {'error': f'Unknown operation: {operation}'}

                results.append({
                    'dataset_index': i,
                    'dataset_name': dataset.get('name', f'Dataset {i+1}'),
                    'success': True,
                    'result': result
                })

            except Exception as e:
                results.append({
                    'dataset_index': i,
                    'dataset_name': dataset.get('name', f'Dataset {i+1}'),
                    'success': False,
                    'error': str(e)
                })

        return jsonify({
            'success': True,
            'total_datasets': len(datasets),
            'processed_datasets': len([r for r in results if r['success']]),
            'results': results
        })

    except Exception as e:
        logger.error(f"Batch processing error: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/statistics', methods=['POST'])
def calculate_statistics():
    """Calculate advanced statistical measures"""
    try:
        data = request.get_json()

        if not data or 'dataset' not in data:
            return jsonify({'error': 'Dataset required'}), 400

        df = pd.DataFrame(data['dataset'])
        columns = data.get('columns', df.select_dtypes(include=[np.number]).columns.tolist())

        statistics = {}

        for col in columns:
            if col in df.columns and df[col].dtype in ['int64', 'float64']:
                col_data = df[col].dropna()

                stats = {
                    'count': len(col_data),
                    'mean': float(col_data.mean()),
                    'median': float(col_data.median()),
                    'std': float(col_data.std()),
                    'min': float(col_data.min()),
                    'max': float(col_data.max()),
                    'q25': float(col_data.quantile(0.25)),
                    'q75': float(col_data.quantile(0.75)),
                    'iqr': float(col_data.quantile(0.75) - col_data.quantile(0.25)),
                    'skewness': float(col_data.skew()),
                    'kurtosis': float(col_data.kurtosis()),
                    'missing_count': int(df[col].isnull().sum()),
                    'missing_percentage': float(df[col].isnull().sum() / len(df) * 100)
                }

                # Normality tests
                if len(col_data) > 3:
                    from scipy import stats
                    _, normality_p = stats.shapiro(col_data)
                    stats['normality_test_p_value'] = float(normality_p)
                    stats['is_normal'] = normality_p > 0.05

                statistics[col] = stats

        return jsonify({
            'success': True,
            'statistics': statistics,
            'total_columns_analyzed': len(statistics)
        })

    except Exception as e:
        logger.error(f"Statistics calculation error: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    logger.error(f"Internal server error: {traceback.format_exc()}")
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    # Development server
    app.run(
        host='0.0.0.0',
        port=int(os.environ.get('PORT', 5000)),
        debug=os.environ.get('FLASK_DEBUG', 'False').lower() == 'true'
    )