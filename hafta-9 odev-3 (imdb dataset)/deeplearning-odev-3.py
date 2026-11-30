import re
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.layers import Dense, Dropout, Embedding, GlobalAveragePooling1D
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

# Tekrarlanabilirlik için random seed sabitleme
tf.random.set_seed(42)
np.random.seed(42)

# 1. VERİ YÜKLEME VE ÖN İŞLEME
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
df = pd.read_csv(BASE_DIR / 'IMDB Dataset.csv')


# HTML etiketlerini (<br />) ve noktalama işaretlerini temizleme fonksiyonu
def metin_temizle(metin):
    metin = re.sub(r'<.*?>', ' ', metin)  # HTML taglerini kaldır
    metin = re.sub(r'[^a-zA-Z\s]', '', metin)  # Sadece harfleri tut
    return metin.lower().strip()


df['review'] = df['review'].apply(metin_temizle)
df['sentiment'] = df['sentiment'].map({'positive': 1, 'negative': 0})

X = df['review'].values
y = df['sentiment'].values

# %80 Eğitim, %20 Test ayrımı
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 2. TOKENIZATION VE PADDING
VOCAB_SIZE = 10000  # En sık geçen 10.000 kelime
MAX_LEN = 200  # Her yorumun sabit uzunluğu

tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token='<OOV>')
tokenizer.fit_on_texts(X_train)

X_train_seq = pad_sequences(
    tokenizer.texts_to_sequences(X_train), maxlen=MAX_LEN, padding='post'
)
X_test_seq = pad_sequences(
    tokenizer.texts_to_sequences(X_test), maxlen=MAX_LEN, padding='post'
)


# 3. MODEL OLUŞTURMA VE EĞİTİM FONKSİYONU
def model_egit_ve_test_et(
    embedding_dim, learning_rate, dropout_rate, batch_size, epochs=6
):
    model = Sequential([
        Embedding(
            input_dim=VOCAB_SIZE,
            output_dim=embedding_dim,
            input_length=MAX_LEN,
        ),
        GlobalAveragePooling1D(),
        Dense(32, activation='relu'),
        Dropout(dropout_rate),
        Dense(1, activation='sigmoid'),  # İkili sınıflandırma çıkışı
    ])

    optimizer = Adam(learning_rate=learning_rate)
    model.compile(
        loss='binary_crossentropy', optimizer=optimizer, metrics=['accuracy']
    )

    history = model.fit(
        X_train_seq,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.2,
        verbose=1,
    )

    test_loss, test_acc = model.evaluate(X_test_seq, y_test, verbose=0)
    return test_loss, test_acc, model


# --- DENEY 1: TEMEL MODEL (BASELINE) ---
print('\n--- DENEY 1: Temel Model Eğitiliyor ---')
loss1, acc1, model1 = model_egit_ve_test_et(
    embedding_dim=16, learning_rate=0.001, dropout_rate=0.2, batch_size=64
)

# --- DENEY 2: PARAMETRE 1 DEĞİŞİMİ (Embedding Boyutu ve Batch Size Artırımı) ---
# Embedding boyutu 16 -> 64 çıkarıldı, Batch Size 64 -> 128 yapıldı.
print('\n--- DENEY 2: Parametre Değişimi 1 (Embedding=64, Batch=128) ---')
loss2, acc2, _ = model_egit_ve_test_et(
    embedding_dim=64, learning_rate=0.001, dropout_rate=0.2, batch_size=128
)

# --- DENEY 3: PARAMETRE 2 DEĞİŞİMİ (Learning Rate Düşürme ve Dropout Artırma) ---
# Learning Rate 0.001 -> 0.0005 düşürüldü, Overfitting önlemek için Dropout 0.2 -> 0.5 yapıldı.
print(
    '\n--- DENEY 3: Parametre Değişimi 2 (Learning Rate=0.0005, Dropout=0.5) ---'
)
loss3, acc3, _ = model_egit_ve_test_et(
    embedding_dim=64, learning_rate=0.0005, dropout_rate=0.5, batch_size=64
)

# 4. SONUÇLARIN KARŞILAŞTIRILMASI
sonuclar = pd.DataFrame({
    'Deney': [
        'Deney 1 (Temel)',
        'Deney 2 (Yüksek Embedding & Batch)',
        'Deney 3 (Düşük LR & Yüksek Dropout)',
    ],
    'Embedding Dim': [16, 64, 64],
    'Learning Rate': [0.001, 0.001, 0.0005],
    'Dropout': [0.2, 0.2, 0.5],
    'Batch Size': [64, 128, 64],
    'Test Loss': [round(loss1, 4), round(loss2, 4), round(loss3, 4)],
    'Test Accuracy (%)': [
        round(acc1 * 100, 2),
        round(acc2 * 100, 2),
        round(acc3 * 100, 2),
    ],
})

print('\n=== KARŞILAŞTIRMA TABLOSU ===')
print(sonuclar.to_string(index=False))


# 5. ÖRNEK TAHMİN TESTİ
def yorum_tahmin_et(ornek_yorum):
    temiz = metin_temizle(ornek_yorum)
    seq = pad_sequences(
        tokenizer.texts_to_sequences([temiz]), maxlen=MAX_LEN, padding='post'
    )
    skor = model1.predict(seq, verbose=0)[0][0]
    durum = 'Olumlu (Positive)' if skor >= 0.5 else 'Olumsuz (Negative)'
    print(f"\nYorum: '{ornek_yorum}'\nTahmin: {durum} (Skor: {skor:.4f})")


yorum_tahmin_et('This movie was a masterpiece, great acting and wonderful plot!')
yorum_tahmin_et(
    'Terrible waste of time. Boring story and awful visual effects.'
)