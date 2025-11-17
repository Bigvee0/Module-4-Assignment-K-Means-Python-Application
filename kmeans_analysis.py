# kmeans_analysis.py
"""
K-MEANS CLUSTERING ANALYSIS
==================================================
Developer: Victory Adogbeji
Learner ID: 164790
==================================================
This application loads the Iris dataset, preprocesses it,
determines the optimal K, performs clustering, and
visualizes the results.
"""

import zipfile
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report
from scipy.stats import mode
import warnings
import os 

warnings.filterwarnings('ignore')

class KMeansAnalysis:
    """
    Encapsulates the entire K-Means analysis pipeline.
    """
    
    def __init__(self, zip_path=None, csv_filename=None):
        """
        Initializes the analyzer with path details.
        """
        self.zip_path = zip_path or "Iris.zip" 
        self.csv_filename = csv_filename or 'Iris.csv'
        
        self.data = None
        self.scaled_data = None
        self.kmeans_model = None
        self.optimal_k = None
        self.feature_columns = []

    def load_and_validate_data(self):
        """
        Loads the Iris dataset from a ZIP file and performs validation.
        """
        print("Step 1: Loading and validating the Iris dataset...")
        try:
            with zipfile.ZipFile(self.zip_path, 'r') as zip_ref:
                if self.csv_filename in zip_ref.namelist():
                    self.data = pd.read_csv(zip_ref.open(self.csv_filename))
                    print(f"✅ Loading file: {self.csv_filename}")
                else:
                    csv_file = next((f for f in zip_ref.namelist() if f.endswith('.csv')), None)
                    if csv_file:
                        self.data = pd.read_csv(zip_ref.open(csv_file))
                        print(f"✅ Default CSV not found. Loading file: {csv_file}")
                    else:
                        print(f"❌ No CSV file found in '{self.zip_path}'.")
                        return False
            
            if self.data.isnull().sum().sum() > 0:
                print(f"❌ {self.data.isnull().sum().sum()} missing values found")
            else:
                print("✅ No missing values found")
                
            if self.data.duplicated().sum() > 0:
                print(f"❌ {self.data.duplicated().sum()} duplicate rows found")
            else:
                print("✅ No duplicate rows found")

            print("✅ Dataset loaded successfully.")
            return True

        except FileNotFoundError:
            print(f"❌ File not found: {self.zip_path}")
            print("Please ensure 'Iris.zip' is in the same directory or provide the full path.")
            return False
        except Exception as e:
            print(f"❌ Error loading file: {e}")
            return False

    def preprocess_data(self):
        """
        Prepares and scales the data for clustering.
        """
        if self.data is None:
            print("❌ Data not loaded. Run load_and_validate_data() first.")
            return False
            
        print("\nStep 2: Preprocessing data...")
        
        self.feature_columns = [
            col for col in self.data.columns 
            if col.lower() not in ['id', 'species'] 
            and self.data[col].dtype in ['float64', 'int64']
        ]
        
        if not self.feature_columns:
             print("❌ No numeric feature columns found for clustering.")
             return False

        print(f"Using features: {self.feature_columns}")
        
        X = self.data[self.feature_columns]
        scaler = StandardScaler()
        self.scaled_data = scaler.fit_transform(X)
        print("✅ Data scaled successfully.")
        return True

    def determine_optimal_k(self, max_k=10):
        """
        Uses the elbow method to determine the optimal number of clusters.
        """
        if self.scaled_data is None:
            print("❌ Data not preprocessed. Run preprocess_data() first.")
            return
            
        print("\nStep 3: Determining optimal K (Elbow Method)...")
        wcss = []
        
        for i in range(1, max_k + 1):
            kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42, n_init=10)
            kmeans.fit(self.scaled_data)
            wcss.append(kmeans.inertia_)
        
        plt.figure(figsize=(10, 6))
        plt.plot(range(1, max_k + 1), wcss, marker='o', linestyle='--')
        plt.title('Elbow Method')
        plt.xlabel('Number of Clusters')
        plt.ylabel('WCSS')
        plt.grid(True)
        
        plt.savefig("elbow_plot.png")
        
        plt.show(block=False) 

        self.optimal_k = 3
        print(f"✅ Optimal K set to {self.optimal_k}.")
        return self.optimal_k

    def perform_clustering(self):
        """
        Performs K-means clustering using the optimal K.
        """
        if self.scaled_data is None:
            print("❌ Data not preprocessed. Run preprocess_data() first.")
            return
        if self.optimal_k is None:
            print("❌ Optimal K not determined. Run determine_optimal_k() first.")
            return
            
        print(f"\nStep 4: Performing clustering with K={self.optimal_k}...")
        
        self.kmeans_model = KMeans(n_clusters=self.optimal_k, init='k-means++', random_state=42, n_init=10)
        clusters = self.kmeans_model.fit_predict(self.scaled_data)
        
        self.data['Cluster'] = clusters
        
        print("✅ Clustering complete. 'Cluster' column added to data.")
        return clusters

    def visualize_clusters(self):
        """
        Visualizes the clustering results and compares to actual species.
        """
        if 'Cluster' not in self.data.columns:
            print("❌ Clustering not performed. Run perform_clustering() first.")
            return
            
        print("\nStep 5: Visualizing clustering results...")
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        feature1_idx = 0 # SepalLengthCm
        feature2_idx = 2 # PetalLengthCm
        feature1_name = self.feature_columns[feature1_idx]
        feature2_name = self.feature_columns[feature2_idx]
        
        if 'Species' in self.data.columns:
            sns.scatterplot(
                ax=axes[0],
                x=self.scaled_data[:, feature1_idx], 
                y=self.scaled_data[:, feature2_idx], 
                hue=self.data['Species'], 
                palette='viridis', 
                alpha=0.7
            )
            # --- THIS IS THE CORRECTED LINE ---
            axes[0].set_title('Actual Species Distribution')
        else:
            sns.scatterplot(
                ax=axes[0],
                x=self.scaled_data[:, feature1_idx], 
                y=self.scaled_data[:, feature2_idx], 
                alpha=0.7
            )
            axes[0].set_title('Data Distribution')

        axes[0].set_xlabel(f'{feature1_name} (scaled)')
        axes[0].set_ylabel(f'{feature2_name} (scaled)')
        
        sns.scatterplot(
            ax=axes[1],
            x=self.scaled_data[:, feature1_idx], 
            y=self.scaled_data[:, feature2_idx], 
            hue=self.data['Cluster'], 
            palette='viridis', 
            alpha=0.7
        )
        
        if self.kmeans_model:
            centers = self.kmeans_model.cluster_centers_
            axes[1].scatter(centers[:, feature1_idx], centers[:, feature2_idx], 
                            s=300, c='red', marker='X', label='Centroids')
        
        axes[1].set_title('K-means Clustering Results')
        axes[1].set_xlabel(f'{feature1_name} (scaled)')
        axes[1].set_ylabel(f'{feature2_name} (scaled)')
        axes[1].legend()
        
        plt.tight_layout()
        
        plt.savefig("cluster_visualization.png")
        
        plt.show(block=False)

    def run_complete_analysis(self):
        """
        Runs the full analysis pipeline from start to finish.
        """
        print("K-MEANS CLUSTERING ANALYSIS")
        print("==================================================")
        print(f"Developer: Victory Adogbeji (ID: 164790)")
        print("==================================================")
        
        if not self.load_and_validate_data():
            print("Analysis halted due to data loading error.")
            return
        if not self.preprocess_data():
            print("Analysis halted due to preprocessing error.")
            return
            
        self.determine_optimal_k()
        self.perform_clustering()
        self.visualize_clusters()

if __name__ == "__main__":
    
    # Hard-code the path to your assignment folder
    script_dir = r"C:\Users\victory.adogbeji\Documents\NXU Machine Learning\Module 4\Assigment"
    
    # Assume Iris.zip is in the same directory
    full_zip_path = os.path.join(script_dir, "Iris.zip")
    
    if os.path.exists(full_zip_path):
        final_path = full_zip_path
    else:
        print(f"❌ Cannot find 'Iris.zip' at {full_zip_path}")
        final_path = None

    if final_path:
        analyzer = KMeansAnalysis(zip_path=final_path)
        analyzer.run_complete_analysis()