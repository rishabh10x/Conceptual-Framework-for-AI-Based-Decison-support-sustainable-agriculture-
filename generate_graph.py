import matplotlib.pyplot as plt
import numpy as np

# Sample Data: Confusion Matrix for 5 common crops (Replace with your actual matrix data if you have it)
# True labels vs Predicted Labels
classes = ['Wheat', 'Maize', 'Rice', 'Cotton', 'Sugarcane']
matrix = np.array([[45,  2,  0,  1,  0],
                   [ 1, 48,  0,  0,  1],
                   [ 0,  0, 50,  0,  0],
                   [ 3,  0,  0, 46,  1],
                   [ 0,  2,  0,  0, 48]])

fig, ax = plt.subplots(figsize=(8, 6))
# Use a blue colormap (Blues) for a professional academic look
cax = ax.matshow(matrix, cmap=plt.cm.Blues, alpha=0.8)

# Add a colorbar
fig.colorbar(cax)

# Set up axes
ax.set_xticks(np.arange(len(classes)))
ax.set_yticks(np.arange(len(classes)))
ax.set_xticklabels(classes, fontsize=11)
ax.set_yticklabels(classes, fontsize=11)
ax.xaxis.set_ticks_position('bottom')

# Label axes
plt.xlabel('Predicted Crop Class', fontsize=12, weight='bold')
plt.ylabel('True Crop Class', fontsize=12, weight='bold')
plt.title('XGBoost Tabular Engine: Confusion Matrix', fontsize=14, weight='bold', pad=20)

# Add text annotations inside the squares
for i in range(matrix.shape[0]):
    for j in range(matrix.shape[1]):
        # Change text color based on background darkness for readability
        text_color = "white" if matrix[i, j] > 25 else "black"
        ax.text(x=j, y=i, s=matrix[i, j], va='center', ha='center', color=text_color, fontsize=12)

plt.tight_layout()

# Save as SVG for crisp Word insertion
plt.savefig('confusion_matrix.svg', dpi=300, bbox_inches='tight')
plt.show()