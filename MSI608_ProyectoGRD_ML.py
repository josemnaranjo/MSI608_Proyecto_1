"""
Script reutilizable para entrenar modelo de predicción de GRD

Uso:
    python train_grd_model.py --data datos.csv --output ./modelo/

Requisitos:
    - pandas, numpy, scikit-learn, tensorflow, keras-tuner
    - Archivo CSV con: 35 columnas diagnósticos + 30 procedimientos + 1 GRD
"""

import argparse
import pandas as pd
import numpy as np
import pickle
import json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import keras_tuner as kt
from pathlib import Path

# ============================================================================
# CONFIGURACIÓN
# ============================================================================

TUNING_EPOCHS = 20
TRAINING_EPOCHS = 200
MAX_TRIALS = 15
MIN_SAMPLES_PER_CLASS = 5
TEST_SIZE = 0.2

# ============================================================================
# FUNCIONES PRINCIPALES
# ============================================================================

def cargar_datos(archivo):
    """Cargar dataset"""
    print(f"\n✓ Cargando datos desde: {archivo}")
    df = pd.read_csv(archivo)
    print(f"  Shape: {df.shape}")
    return df

def explorar_datos(df):
    """Exploración básica"""
    print("\n✓ Explorando datos...")
    print(f"  Columnas: {df.columns.tolist()}")
    print(f"  Valores faltantes: {df.isnull().sum().sum()}")
    
    # Asumir última columna es GRD
    grd_col = df.columns[-1]
    print(f"  Variable dependiente (GRD): {grd_col}")
    print(f"  GRD únicos: {df[grd_col].nunique()}")
    
    return grd_col

def preparar_datos(df, grd_col, min_samples=MIN_SAMPLES_PER_CLASS):
    """Preparar datos: encoding y splitting"""
    print(f"\n✓ Preparando datos...")
    
    # Variables independientes y dependiente
    X = df.iloc[:, :-1].copy()
    y = df[grd_col].copy()
    
    print(f"  X shape: {X.shape}")
    print(f"  y shape: {y.shape}")
    
    # Convertir NaN a "ausente"
    for col in X.columns:
        X[col] = X[col].fillna("ausente")
    
    # Codificar variables
    print(f"\n  Codificando variables...")
    mappings = {}
    X_encoded = X.copy()
    
    for col in X.columns:
        unique_values = X[col].unique()
        mapping = {val: idx for idx, val in enumerate(unique_values)}
        mappings[col] = mapping
        X_encoded[col] = X[col].map(mapping)
    
    print(f"  ✓ {len(X.columns)} variables codificadas")
    
    # Codificar GRD
    grd_mapping = {val: idx for idx, val in enumerate(y.unique())}
    y_encoded = y.map(grd_mapping)
    
    # Filtrar clases con pocas muestras
    grd_counts = y_encoded.value_counts()
    grd_validos = grd_counts[grd_counts >= min_samples].index
    mask = y_encoded.isin(grd_validos)
    
    X_filtered = X_encoded[mask].reset_index(drop=True)
    y_filtered = y_encoded[mask].reset_index(drop=True)
    
    print(f"  Clases removidas (< {min_samples} muestras): {len(grd_counts) - len(grd_validos)}")
    print(f"  Datos después de filtrado: {X_filtered.shape[0]}")
    
    # Split estratificado
    X_train, X_test, y_train, y_test = train_test_split(
        X_filtered, y_filtered,
        test_size=TEST_SIZE,
        stratify=y_filtered,
        random_state=42
    )
    
    print(f"  Train: {X_train.shape}, Test: {X_test.shape}")
    
    # Class weights
    class_weights = compute_class_weight(
        'balanced',
        classes=np.unique(y_train.values),
        y=y_train.values
    )
    class_weight_dict = {i: w for i, w in enumerate(class_weights)}
    
    return X_train, X_test, y_train, y_test, mappings, grd_mapping, class_weight_dict

def crear_tuner(X_train, y_train, class_weight_dict, embedding_info):
    """Crear y ejecutar tuner"""
    print(f"\n✓ Iniciando tuning...")
    
    num_variables = X_train.shape[1]
    num_classes = len(np.unique(y_train.values))
    
    def build_model(hp):
        # Inputs
        inputs = [keras.Input(shape=(1,), dtype=tf.int32, name=f'input_{i}') 
                  for i in range(num_variables)]
        
        # Embeddings
        embeddings = []
        for i, inp in enumerate(inputs):
            num_cats = embedding_info[i]['num_categories']
            emb_dim = embedding_info[i]['embedding_dim']
            
            emb = layers.Embedding(num_cats + 1, emb_dim)(inp)
            emb_flat = layers.Flatten()(emb)
            embeddings.append(emb_flat)
        
        # Concatenate
        x = layers.Concatenate()(embeddings)
        
        # Hiperparámetros
        num_layers = hp.Int('num_layers', 1, 3, 1)
        lr = hp.Float('learning_rate', 0.0001, 0.01, sampling='log')
        
        # Capas densas
        for i in range(num_layers):
            units = hp.Choice(f'units_{i}', [64, 128, 256])
            dropout = hp.Float(f'dropout_{i}', 0.2, 0.5, 0.05)
            
            x = layers.Dense(units, activation='relu')(x)
            x = layers.Dropout(dropout)(x)
        
        # Output
        output = layers.Dense(num_classes, activation='softmax')(x)
        
        model = keras.Model(inputs=inputs, outputs=output)
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=lr),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    tuner = kt.RandomSearch(
        hypermodel=build_model,
        objective='accuracy',
        max_trials=MAX_TRIALS,
        directory='keras_tuner_tmp',
        project_name='grd_tuning',
        overwrite=True
    )
    
    # Convertir a listas
    X_train_list = [X_train.iloc[:, i].values.astype(np.int32) 
                    for i in range(X_train.shape[1])]
    y_train_np = y_train.values.astype(np.int32)
    
    tuner.search(
        x=X_train_list,
        y=y_train_np,
        epochs=TUNING_EPOCHS,
        validation_split=0.2,
        class_weight=class_weight_dict,
        verbose=1,
        batch_size=32
    )
    
    print(f"✓ Tuning completado")
    return tuner

def entrenar_modelo_final(tuner, X_train, X_test, y_train, y_test, class_weight_dict):
    """Entrenar modelo final"""
    print(f"\n✓ Entrenando modelo final...")
    
    best_hp = tuner.get_best_hyperparameters(1)[0]
    model = tuner.hypermodel.build(best_hp)
    
    # Callbacks
    early_stop = keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=15, restore_best_weights=True, verbose=1
    )
    reduce_lr = keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss', factor=0.5, patience=5, verbose=1
    )
    
    # Entrenar
    X_train_list = [X_train.iloc[:, i].values.astype(np.int32) 
                    for i in range(X_train.shape[1])]
    y_train_np = y_train.values.astype(np.int32)
    
    model.fit(
        x=X_train_list,
        y=y_train_np,
        epochs=TRAINING_EPOCHS,
        batch_size=32,
        validation_split=0.2,
        class_weight=class_weight_dict,
        callbacks=[early_stop, reduce_lr],
        verbose=1
    )
    
    # Evaluar
    X_test_list = [X_test.iloc[:, i].values.astype(np.int32) 
                   for i in range(X_test.shape[1])]
    y_test_np = y_test.values.astype(np.int32)
    
    y_pred_probs = model.predict(X_test_list, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    
    acc = accuracy_score(y_test_np, y_pred)
    f1_macro = f1_score(y_test_np, y_pred, average='macro', zero_division=0)
    
    print(f"\n✓ Resultados test:")
    print(f"  Accuracy: {acc:.4f}")
    print(f"  Macro-F1: {f1_macro:.4f}")
    
    return model

def guardar_artefactos(model, mappings, grd_mapping, output_dir):
    """Guardar modelo y artefactos"""
    print(f"\n✓ Guardando artefactos...")
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    model.save(output_dir / 'grd_model.keras')
    
    with open(output_dir / 'mappings.pkl', 'wb') as f:
        pickle.dump(mappings, f)
    
    with open(output_dir / 'grd_mapping.pkl', 'wb') as f:
        pickle.dump(grd_mapping, f)
    
    print(f"✓ Archivos guardados en: {output_dir}")

# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='Entrenar modelo GRD')
    parser.add_argument('--data', required=True, help='Archivo CSV con datos')
    parser.add_argument('--output', default='./grd_model', help='Directorio de salida')
    
    args = parser.parse_args()
    
    print("\n" + "="*100)
    print("ENTRENAMIENTO DE MODELO GRD")
    print("="*100)
    
    # Cargar y explorar
    df = cargar_datos(args.data)
    grd_col = explorar_datos(df)
    
    # Preparar
    X_train, X_test, y_train, y_test, mappings, grd_mapping, class_weight_dict = preparar_datos(
        df, grd_col
    )
    
    # Embedding info
    embedding_info = [
        {'num_categories': len(mappings[col]), 'embedding_dim': 16}
        for col in X_train.columns
    ]
    
    # Tuner
    tuner = crear_tuner(X_train, y_train, class_weight_dict, embedding_info)
    
    # Entrenar final
    model = entrenar_modelo_final(tuner, X_train, X_test, y_train, y_test, class_weight_dict)
    
    # Guardar
    guardar_artefactos(model, mappings, grd_mapping, args.output)
    
    print("\n" + "="*100)
    print("✓ ENTRENAMIENTO COMPLETADO")
    print("="*100)

if __name__ == '__main__':
    main()