import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage

# Load dataset
df = pd.read_csv("data.csv")
print("Dataset Preview:")
print(df.head())

# Features
X = df[['StudyHours', 'Attendance', 'PreviousScore']]

# Scale data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Create Dendrogram
linked = linkage(X_scaled, method='ward')

plt.figure(figsize=(8,5))
dendrogram(linked)
plt.title("Dendrogram for Hierarchical Clustering")
plt.xlabel("Students")
plt.ylabel("Distance")
plt.show()

# Apply Hierarchical Clustering
model = AgglomerativeClustering(n_clusters=3)
df['Cluster'] = model.fit_predict(X_scaled)

print("\nClustered Data:")
print(df)

# 2D Visualization
plt.scatter(df['StudyHours'], df['PreviousScore'], c=df['Cluster'])
plt.xlabel("Study Hours")
plt.ylabel("Previous Score")
plt.title("Hierarchical Clustering Result")
plt.show()