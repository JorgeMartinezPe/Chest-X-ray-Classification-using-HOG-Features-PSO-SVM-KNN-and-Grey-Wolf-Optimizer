import os
import cv2
import numpy as np
from skimage.feature import hog
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.decomposition import PCA

# 1. Parámetros
image_size = (128, 128)
dataset_path_normal = r'COVID-19_Radiography_Dataset\Normal\images'
dataset_path_pneumonia = r'COVID-19_Radiography_Dataset\Viral Pneumonia\images'

# 2. Carga de imágenes
features = []
labels = []
# Elegir modelo al inicio
print("¿Qué clasificador deseas usar?")
print("1. SVM (Máquinas de Vectores de Soporte)")
print("2. KNN (K-Nearest Neighbors)")
modelo_elegido = input("Ingresa 1 o 2: ")

if modelo_elegido == '2':
    use_knn = True
    print("Has seleccionado: KNN")
else:
    use_knn = False
    print("Has seleccionado: SVM")

for file in tqdm(os.listdir(dataset_path_normal), desc='Procesando pulmones normales'):
    img_path = os.path.join(dataset_path_normal, file)
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        continue
    img = cv2.resize(img, image_size)
    hog_features = hog(img, pixels_per_cell=(8, 8), cells_per_block=(2, 2), feature_vector=True)
    features.append(hog_features)
    labels.append(0)

for file in tqdm(os.listdir(dataset_path_pneumonia), desc='Procesando neumonía'):
    img_path = os.path.join(dataset_path_pneumonia, file)
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        continue
    img = cv2.resize(img, image_size)
    hog_features = hog(img, pixels_per_cell=(8, 8), cells_per_block=(2, 2), feature_vector=True)
    features.append(hog_features)
    labels.append(1)

features = np.array(features)
labels = np.array(labels)

X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.3, random_state=42)


accuracy_scores = []
precision_scores = []
recall_scores = []
f1_scores = []
confusion_matrices = []  

def fitness_function(solution):
    selected_features = features[:, solution > 0.7]
    num_selected_features = np.sum(solution > 0.7) #Ajustar umbral
    print(f"Características seleccionadas: {num_selected_features}")

    penalty = 0
    if num_selected_features > 800:
        penalty = num_selected_features * 0.002

    try:
        if use_knn:
            clf = KNeighborsClassifier(n_neighbors=11)
        else:
            clf = SVC(kernel='linear', C=5.8)
        
        # Usamos el conjunto de entrenamiento para ajustar el modelo
        X_train_selected = X_train[:, solution > 0.7]
        clf.fit(X_train_selected, y_train)
        
        # Usamos el conjunto de prueba para evaluar
        X_test_selected = X_test[:, solution > 0.7]
        y_pred = clf.predict(X_test_selected)
        
        # Calculamos métricas
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted')
        recall = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        # Calculamos y almacenamos la matriz de confusión
        cm = confusion_matrix(y_test, y_pred)
        confusion_matrices.append(cm)
        
        # Almacenamos las métricas
        accuracy_scores.append(accuracy)
        precision_scores.append(precision)
        recall_scores.append(recall)
        f1_scores.append(f1)
        
        modelo = "KNN" if use_knn else "SVM"
        print(f"Precisión del modelo ({modelo}): {accuracy}")
        return 1 - accuracy + penalty
    except Exception as e:
        print(f"Error al entrenar el modelo: {e}")
        return 1 + penalty
    
pca = PCA(n_components=0.95)
features_reduced = pca.fit_transform(features)

# 6. GWO
class GWO:
    def __init__(self, obj_function, dim, n_wolves=20, max_iter=50, lb=0, ub=1):
        self.obj_function = obj_function
        self.dim = dim
        self.n_wolves = n_wolves
        self.max_iter = max_iter
        self.lb = lb
        self.ub = ub
        self.fitness_history = []  # Historial de fitness

    def optimize(self):
        wolves = np.random.uniform(self.lb, self.ub, (self.n_wolves, self.dim))
        fitness = np.array([self.obj_function(w) for w in wolves])
        alpha_idx, beta_idx, delta_idx = np.argsort(fitness)[:3]
        alpha, beta, delta = wolves[alpha_idx].copy(), wolves[beta_idx].copy(), wolves[delta_idx].copy()

        print("Iniciando optimizacion GWO...")
        for t in range(self.max_iter):
            print(f"\nIteración {t+1}/{self.max_iter}")
            a = 2 - t * (2 / self.max_iter)
            for i in range(self.n_wolves):
                for j in range(self.dim):
                    r1, r2 = np.random.rand(), np.random.rand()
                    A1, C1 = 2 * a * r1 - a, 2 * r2
                    D_alpha = abs(C1 * alpha[j] - wolves[i][j])
                    X1 = alpha[j] - A1 * D_alpha

                    r1, r2 = np.random.rand(), np.random.rand()
                    A2, C2 = 2 * a * r1 - a, 2 * r2
                    D_beta = abs(C2 * beta[j] - wolves[i][j])
                    X2 = beta[j] - A2 * D_beta

                    r1, r2 = np.random.rand(), np.random.rand()
                    A3, C3 = 2 * a * r1 - a, 2 * r2
                    D_delta = abs(C3 * delta[j] - wolves[i][j])
                    X3 = delta[j] - A3 * D_delta

                    wolves[i][j] = np.clip((X1 + X2 + X3) / 3, self.lb, self.ub)

            fitness = np.array([self.obj_function(w) for w in wolves])

            print(f"\nEvaluación de soluciones en la iteración {t+1}:")
            for idx, fit in enumerate(fitness):
                print(f"Lobo {idx+1}: Fitness = {fit}")

            alpha_idx, beta_idx, delta_idx = np.argsort(fitness)[:3]
            alpha, beta, delta = wolves[alpha_idx].copy(), wolves[beta_idx].copy(), wolves[delta_idx].copy()

            self.fitness_history.append(fitness[alpha_idx])  # Guardar el mejor fitness

        print("\nOptimización completada.")
        print(f"Mejor solución: {alpha}")
        return alpha, self.obj_function(alpha)

# 7. Ejecutar GWO
dim = features.shape[1] if features.size > 0 else 0
if dim == 0:
    print("No se extrajeron características.")
else:
    gwo = GWO(fitness_function, dim, n_wolves=10, max_iter=25)
    best_solution, best_score = gwo.optimize()
    print("\nResultados finales:")
    print("Error mínimo (1-accuracy):", best_score)
    print("Características seleccionadas:", np.sum(best_solution > 0.7))
    
    # Calcular promedios de las metricas
    avg_accuracy = np.mean(accuracy_scores) if accuracy_scores else 0
    avg_precision = np.mean(precision_scores) if precision_scores else 0
    avg_recall = np.mean(recall_scores) if recall_scores else 0
    avg_f1 = np.mean(f1_scores) if f1_scores else 0
    
    print("\nMétricas promedio durante la optimización:")
    print(f"Accuracy promedio: {avg_accuracy:.4f}")
    print(f"Precisión promedio: {avg_precision:.4f}")
    print(f"Recall promedio: {avg_recall:.4f}")
    print(f"F1-score promedio: {avg_f1:.4f}")

    # 8. Gráfica del fitness
    plt.figure(figsize=(10, 5))
    plt.plot(gwo.fitness_history, marker='o', color='blue')
    plt.title("Evolución del Fitness (Error Penalizado) por Iteración")
    plt.xlabel("Iteración")
    plt.ylabel("Fitness (1 - Accuracy + Penalización)")
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    
    # 9. Visualizacion de metricas y matriz de confusión
    fig, axs = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle("Métricas del modelo y evolución del fitness", fontsize=16)

    # Evolución del fitness
    axs[0, 0].plot(gwo.fitness_history, marker='o', color='blue')
    axs[0, 0].set_title("Evolución del Fitness")
    axs[0, 0].set_xlabel("Iteración")
    axs[0, 0].set_ylabel("Fitness")
    axs[0, 0].grid(True)

    # Accuracy
    axs[0, 1].plot(accuracy_scores, marker='o', color='green')
    axs[0, 1].set_title("Accuracy")
    axs[0, 1].set_xlabel("Iteración")
    axs[0, 1].set_ylabel("Accuracy")
    axs[0, 1].set_ylim(0, 1)
    axs[0, 1].grid(True)

    # Precision
    axs[0, 2].plot(precision_scores, marker='o', color='orange')
    axs[0, 2].set_title("Precisión")
    axs[0, 2].set_xlabel("Iteración")
    axs[0, 2].set_ylabel("Precisión")
    axs[0, 2].set_ylim(0, 1)
    axs[0, 2].grid(True)

    # Recall
    axs[1, 0].plot(recall_scores, marker='o', color='purple')
    axs[1, 0].set_title("Recall")
    axs[1, 0].set_xlabel("Iteración")
    axs[1, 0].set_ylabel("Recall")
    axs[1, 0].set_ylim(0, 1)
    axs[1, 0].grid(True)

    # F1 Score
    axs[1, 1].plot(f1_scores, marker='o', color='red')
    axs[1, 1].set_title("F1 Score")
    axs[1, 1].set_xlabel("Iteración")
    axs[1, 1].set_ylabel("F1 Score")
    axs[1, 1].set_ylim(0, 1)
    axs[1, 1].grid(True)

    # Matriz de confusión (usamos la última matriz calculada)
    if confusion_matrices:
        disp = ConfusionMatrixDisplay(confusion_matrix=confusion_matrices[-1], 
                                   display_labels=['Normal', 'Neumonía'])
        disp.plot(ax=axs[1, 2], cmap='Blues')
        axs[1, 2].set_title("Matriz de Confusión (Última iteración)")
    else:
        axs[1, 2].text(0.5, 0.5, 'No hay datos de matriz de confusión', 
                      ha='center', va='center')
        axs[1, 2].set_title("Matriz de Confusión")

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()