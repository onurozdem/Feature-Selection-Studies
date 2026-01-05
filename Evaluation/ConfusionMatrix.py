from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import seaborn as sns

def plot_confusion_matrix(model, work_directory):
    """
    karmaşıklık matrisi çizimi yapan ve kaydeden fonksiyondur
    :param model: modelin çalışma sonuçlarını içeren dict
    :param work_directory: projenin çalıştığı dizin
    """
    #Çizim Alanı Oluşturma
    plt.figure(figsize=(10, 8))
    sns.heatmap(model["confusion_matrix"], annot=True, fmt='d', cmap='Blues', cbar=True, linewidths=0.5, linecolor='black')

    #Eksen İsimlendirmeleri
    plt.xlabel('Tahmin Edilen (Predicted)', fontsize=12, fontweight='bold')
    plt.ylabel('Gerçek Değer (Actual)', fontsize=12, fontweight='bold')
    plt.title(f"En İyi Model ({model["model"]}) Confusion Matrix", fontsize=15, fontweight='bold')

    #Sınıf İsimlerini Ekleme
    plt.xticks(ticks=[0.5, 1.5], labels=['Sınıf 0', 'Sınıf 1'])
    plt.yticks(ticks=[0.5, 1.5], labels=['Sınıf 0', 'Sınıf 1'], rotation=0)

    plt.savefig(work_directory + "/Results/BestModelConfusionMatrix.png")