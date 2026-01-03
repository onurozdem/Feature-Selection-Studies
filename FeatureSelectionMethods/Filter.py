import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt


def feature_selection_pearson(X_train, y_train, X_test, work_directory, correlation_method="pearson", threshold=0.85, top_n_feature=15):
    """
    1. Kendi aralarında threshold'dan yüksek korelasyona sahip feature'ları eler.
    2. Kalanlar arasından hedef (y) ile en yüksek korelasyona sahip top_k adedini seçer.
    """

    # --- ADIM 1: Yüksek Korelasyonlu (Multicollinear) Özellikleri Eleme ---

    # Mutlak değer korelasyon matrisi (Pozitif/Negatif fark etmeksizin ilişki gücü)

    plt.figure(figsize=(50, 16))
    sns.heatmap(X_train.corr(method=correlation_method), annot=True, fmt=".2f", cmap='coolwarm')
    #plt.show()
    plt.savefig(work_directory + "/Results/AllFeaturesCorrelation.png")

    all_features_correlation_matrix = X_train.corr(method=correlation_method).abs()

    # Matrisin bir bölgesini almak için
    half_matrix = all_features_correlation_matrix.where(np.triu(np.ones(all_features_correlation_matrix.shape), k=1).astype(bool))

    # Belirlenen eşik değerinden yüksek korelasyona sahip kolonları bul
    eliminate_columns = [column for column in half_matrix.columns if any(half_matrix[column] > threshold)]

    print(f"Yüksek korelasyon nedeniyle elenen özellik sayısı: {len(eliminate_columns)}")
    print(f"Elenenler: {eliminate_columns}")

    # Bu kolonları veri setinden düşür
    X_filtered = X_train.drop(columns=eliminate_columns)

    # --- ADIM 2: Hedef Değişken ile En İyi 15 Özelliği Seçme ---

    # Kalan feature'ların hedef (y) ile korelasyonunu hesapla
    # corrwith() fonksiyonu X'teki her kolonu y ile karşılaştırır
    target_correlations = X_filtered.corrwith(y_train.squeeze(), method=correlation_method).abs().sort_values(ascending=False)

    # En yüksek skora sahip ilk 15 özelliği al
    top_selected_n_features = target_correlations.head(top_n_feature).index.tolist()

    print(f"\nFilter Method Pearson, Seçilen En İyi {top_n_feature} Özellik:")
    print(top_selected_n_features)

    result_X_train = X_train[top_selected_n_features]
    result_X_test = X_test[top_selected_n_features]

    result_X_train.to_csv(work_directory + "/Datasets/FilterMethodXTrainData.csv")
    result_X_test.to_csv(work_directory + "/Datasets/FilterMethodXTestData.csv")

    return result_X_train, result_X_test

# --- KULLANIM ÖRNEĞİ ---

# Örnek veri (Varsayılan olarak elinizde df olduğunu varsayıyorum)
# df = pd.read_csv("HaberVerisi.csv")

# Target'ı ayıralım (Örn: 'shares' hedef değişken olsun)
# y = df['shares']
# X = df.drop(columns=['shares', 'url', 'timedelta']) # String kolonları ve hedefi çıkarın

# Fonksiyonu çalıştır
# X_final = feature_selection_pearson(X, y, threshold=0.90, top_k=15)

# Görselleştirme (Seçilenler için Heatmap)
# plt.figure(figsize=(10, 8))
# sns.heatmap(X_final.corr(), annot=True, fmt=".2f", cmap='coolwarm')
# plt.show()