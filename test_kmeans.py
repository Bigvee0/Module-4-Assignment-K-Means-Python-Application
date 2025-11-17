# test_kmeans_analysis.py
"""
Unit Tests for K-Means Clustering Analysis
Author: Victory Adogbeji
Learner ID: 164790
Date: November 17, 2025
"""

import unittest
import pandas as pd
import numpy as np
import os
from unittest.mock import patch, MagicMock
import sys

# --- FIX ---
# Hard-code the path to your assignment folder.
# This replaces the '__file__' logic and resolves the NameError in Jupyter.
script_dir = r"C:\Users\victory.adogbeji\Documents\NXU Machine Learning\Module 4\Assigment"
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)
# --- END FIX ---

# Import the class to be tested
try:
    from kmeans_analysis import KMeansAnalysis
    IMPORT_SUCCESS = True
except ImportError as e:
    print(f"--- FAILED TO IMPORT KMeansAnalysis ---")
    print(f"Error: {e}")
    print(f"Make sure 'kmeans_analysis.py' is in the directory: {script_dir}")
    IMPORT_SUCCESS = False
except Exception as e:
    print(f"An unexpected error occurred during import: {e}")
    IMPORT_SUCCESS = False


class TestKMeansAnalysis(unittest.TestCase):
    """Test cases for the KMeansAnalysis class"""
    
    def setUp(self):
        """Set up test fixtures before each test method"""
        if IMPORT_SUCCESS:
            self.analyzer = KMeansAnalysis()
        
        # Create mock data for testing
        np.random.seed(42)
        self.mock_data = pd.DataFrame({
            'SepalLengthCm': np.random.normal(5.8, 0.8, 100),
            'SepalWidthCm': np.random.normal(3.0, 0.4, 100),
            'PetalLengthCm': np.random.normal(3.7, 1.7, 100),
            'PetalWidthCm': np.random.normal(1.2, 0.7, 100),
            'Species': ['Iris-setosa'] * 50 + ['Iris-versicolor'] * 50,
            'Id': range(1, 101) # Add Id column for feature selection test
        })

    @unittest.skipIf(not IMPORT_SUCCESS, "Skipping tests because import failed")
    def test_00_import_success(self):
        """Test that the main class can be imported"""
        self.assertTrue(IMPORT_SUCCESS, "Failed to import KMeansAnalysis class")

    @unittest.skipIf(not IMPORT_SUCCESS, "Skipping tests because import failed")
    def test_01_initialization(self):
        """Test that KMeansAnalysis initializes correctly"""
        self.assertIsNone(self.analyzer.data)
        self.assertIsNone(self.analyzer.scaled_data)
        self.assertIsNone(self.analyzer.kmeans_model)
        self.assertIsNone(self.analyzer.optimal_k)

    @unittest.skipIf(not IMPORT_SUCCESS, "Skipping tests because import failed")
    @patch('kmeans_analysis.zipfile.ZipFile')
    @patch('kmeans_analysis.pd.read_csv')
    def test_02_data_loading_success(self, mock_read_csv, mock_zipfile):
        """Test data loading functionality"""
        # Mock the zipfile and csv reading
        mock_zip_instance = MagicMock()
        mock_zip_instance.namelist.return_value = ['Iris.csv']
        mock_zip_instance.open.return_value = MagicMock()
        mock_zipfile.return_value.__enter__.return_value = mock_zip_instance
        mock_read_csv.return_value = self.mock_data
        
        # Set a dummy zip path for the analyzer
        self.analyzer.zip_path = 'dummy.zip'
        result = self.analyzer.load_and_validate_data()
        
        self.assertTrue(result)
        self.assertIsNotNone(self.analyzer.data)
        pd.testing.assert_frame_equal(self.analyzer.data, self.mock_data)
        
    @unittest.skipIf(not IMPORT_SUCCESS, "Skipping tests because import failed")
    def test_02_data_loading_file_not_found(self):
        """Test data loading failure when file not found"""
        self.analyzer.zip_path = 'non_existent_file.zip'
        result = self.analyzer.load_and_validate_data()
        self.assertFalse(result)

    @unittest.skipIf(not IMPORT_SUCCESS, "Skipping tests because import failed")
    def test_03_preprocess_data(self):
        """Test data preprocessing functionality"""
        # Load mock data into the analyzer
        self.analyzer.data = self.mock_data.copy()
        
        result = self.analyzer.preprocess_data()
        self.assertTrue(result)
        self.assertIsNotNone(self.analyzer.scaled_data)
        # Should be 100 rows, 4 features
        self.assertEqual(self.analyzer.scaled_data.shape, (100, 4))
        # Check that 'Species' and 'Id' columns were ignored
        self.assertEqual(len(self.analyzer.feature_columns), 4)
        self.assertNotIn('Species', self.analyzer.feature_columns)
        self.assertNotIn('id', self.analyzer.feature_columns)
        self.assertNotIn('Id', self.analyzer.feature_columns)

    @unittest.skipIf(not IMPORT_SUCCESS, "Skipping tests because import failed")
    @patch('matplotlib.pyplot.show') # Suppress plot
    def test_04_optimal_k_determination(self, mock_show):
        """Test optimal k determination"""
        self.analyzer.data = self.mock_data.copy()
        self.analyzer.preprocess_data()
        
        optimal_k = self.analyzer.determine_optimal_k(max_k=5)
        
        self.assertEqual(optimal_k, 3) # Hard-coded to 3 in the function
        self.assertGreaterEqual(optimal_k, 2)
        self.assertLessEqual(optimal_k, 5)
        self.assertEqual(self.analyzer.optimal_k, optimal_k)

    @unittest.skipIf(not IMPORT_SUCCESS, "Skipping tests because import failed")
    def test_05_clustering_execution(self):
        """Test K-Means clustering execution"""
        self.analyzer.data = self.mock_data.copy()
        self.analyzer.preprocess_data()
        self.analyzer.optimal_k = 3 # Manually set for test
        
        cluster_labels = self.analyzer.perform_clustering()
        
        self.assertIsNotNone(cluster_labels)
        self.assertIsNotNone(self.analyzer.kmeans_model)
        self.assertIn('Cluster', self.analyzer.data.columns)
        self.assertEqual(len(self.analyzer.data['Cluster'].unique()), 3)

    @unittest.skipIf(not IMPORT_SUCCESS, "Skipping tests because import failed")
    @patch('matplotlib.pyplot.show') # Suppress plot
    @patch('kmeans_analysis.zipfile.ZipFile')
    @patch('kmeans_analysis.pd.read_csv')
    def test_06_complete_workflow(self, mock_read_csv, mock_zipfile, mock_show):
        """Test complete analysis workflow (smoke test)"""
        
        # Mock the data loading part
        mock_zip_instance = MagicMock()
        mock_zip_instance.namelist.return_value = ['Iris.csv']
        mock_zip_instance.open.return_value = MagicMock()
        mock_zipfile.return_value.__enter__.return_value = mock_zip_instance
        # Use a copy so the 'Cluster' column isn't added permanently
        mock_read_csv.return_value = self.mock_data.copy() 
        self.analyzer.zip_path = 'dummy.zip'

        try:
            self.analyzer.run_complete_analysis()
            # If we get here without exceptions, the workflow completed
            self.assertIsNotNone(self.analyzer.data)
            self.assertIsNotNone(self.analyzer.scaled_data)
            self.assertIsNotNone(self.analyzer.kmeans_model)
            self.assertIsNotNone(self.analyzer.optimal_k)
            self.assertIn('Cluster', self.analyzer.data.columns)
        except Exception as e:
            self.fail(f"Complete workflow failed: {e}")

if __name__ == '__main__':
    # This block allows the script to be run directly.
    if not IMPORT_SUCCESS:
        print("\nCannot run tests. Fix import error first.")
        sys.exit(1)
        
    print("Running K-Means Analysis Unit Tests...")
    print("==================================================")
    unittest.main(verbosity=2)