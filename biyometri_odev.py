import numpy as np
import matplotlib.pyplot as plt
from itertools import combinations
import os

# Çıktıların kaydedileceği klasör
output_dir = "output_graphs"
os.makedirs(output_dir, exist_ok=True)

# 1. Features.npz dosyasını oku
data = np.load('Features.npz')
Features = data['Features']  # shape = (10, 110, 6)

# 2. İlk 100 kişi ile devam et
Features = Features[:, :100, :]  # shape = (10, 100, 6)

# 3. Normalize et [0,1] aralığına
min_val = Features.min()
max_val = Features.max()
Features = (Features - min_val) / (max_val - min_val)

# 4. Genuine Score hesapla
genuine_scores = []
for person in range(100):
    for i, j in combinations(range(10), 2):
        vec1 = Features[i, person]
        vec2 = Features[j, person]
        dist = np.linalg.norm(vec1 - vec2)
        score = 1 / (1 + dist)
        genuine_scores.append(score)
genuine_scores = np.array(genuine_scores)

# 5. Imposter Score hesapla
imposter_scores = []
for i in range(100):
    for j in range(i+1, 100):
        for t1 in range(10):
            for t2 in range(10):
                vec1 = Features[t1, i]
                vec2 = Features[t2, j]
                dist = np.linalg.norm(vec1 - vec2)
                score = 1 / (1 + dist)
                imposter_scores.append(score)
imposter_scores = np.array(imposter_scores)

# 6. Skor dağılımlarını çiz ve kaydet
plt.figure(figsize=(10,5))
plt.hist(genuine_scores, bins=50, alpha=0.6, label='Genuine Scores', color='g', density=True)
plt.hist(imposter_scores, bins=50, alpha=0.6, label='Imposter Scores', color='r', density=True)
plt.title('Genuine vs Imposter Score Distribution')
plt.xlabel('Score')
plt.ylabel('Density')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "score_distribution.png"))
plt.show()

# 7. FAR ve FRR hesapla
thresholds = np.linspace(0,1,1000)
FAR = []
FRR = []

for thr in thresholds:
    far = np.sum(imposter_scores >= thr) / len(imposter_scores)
    frr = np.sum(genuine_scores < thr) / len(genuine_scores)
    FAR.append(far)
    FRR.append(frr)

FAR = np.array(FAR)
FRR = np.array(FRR)

# 8. EER hesapla
EER_index = np.argmin(np.abs(FAR - FRR))
EER = (FAR[EER_index] + FRR[EER_index]) / 2
print(f"Equal Error Rate (EER): {EER:.4f} at threshold {thresholds[EER_index]:.4f}")

# 9. FAR ve FRR çizimi (eşiklere karşı) ve kaydet
plt.figure(figsize=(10,5))
plt.plot(thresholds, FAR, label='FAR', color='r')
plt.plot(thresholds, FRR, label='FRR', color='b')
plt.axvline(x=thresholds[EER_index], color='k', linestyle='--', label=f'EER={EER:.3f}')
plt.title('FAR vs FRR vs Threshold')
plt.xlabel('Threshold')
plt.ylabel('Error Rate')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "FAR_FRR_vs_threshold.png"))
plt.show()

# 10. ROC benzeri FAR vs FRR çizimi ve kaydet
plt.figure(figsize=(6,6))
plt.plot(FAR, FRR, color='m', label='FRR vs FAR')
plt.plot([0,1], [0,1], color='k', linestyle='--', label='y=x')
plt.title('FRR vs FAR')
plt.xlabel('FAR')
plt.ylabel('FRR')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "FRR_vs_FAR.png"))
plt.show()

print(f"Grafikler '{output_dir}' klasörüne kaydedildi.")