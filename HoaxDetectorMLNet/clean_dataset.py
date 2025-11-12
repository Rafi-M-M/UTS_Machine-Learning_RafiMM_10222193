import pandas as pd
import re
import os

# ===============================
# 1️⃣ Cek file dan baca dataset
# ===============================
input_file = "berita_HOAX_indonesia.csv"
output_file = "berita_HOAX_indonesia_clean.csv"

if not os.path.exists(input_file):
    raise FileNotFoundError(f"❌ File '{input_file}' tidak ditemukan di direktori ini.")

print(f"📂 Membaca dataset: {input_file}")
df = pd.read_csv(input_file, sep=';', encoding='utf-8')

# ===============================
# 2️⃣ Normalisasi nama kolom
# ===============================
df.columns = [c.strip().lower() for c in df.columns]

if 'berita' not in df.columns or 'kategori' not in df.columns:
    raise ValueError("❌ Kolom 'berita' atau 'kategori' tidak ditemukan di file CSV.")

# ===============================
# 3️⃣ Fungsi pembersihan teks
# ===============================
def clean_text(text):
    text = str(text)
    # Hapus tanda kutip di awal/akhir
    text = re.sub(r'^"+|"+$', '', text)
    text = re.sub(r"'{2,}", "", text)
    # Hapus triple quotes
    text = text.replace('"""', '').replace("'''", '')
    # Hilangkan karakter yang aneh
    text = re.sub(r'[^a-zA-Z0-9À-ž\s,.!?-]', ' ', text)
    # Ganti beberapa spasi jadi satu
    text = re.sub(r'\s+', ' ', text)
    return text.strip().lower()

print("🧹 Membersihkan kolom 'berita'...")
df['berita'] = df['berita'].apply(clean_text)

# ===============================
# 4️⃣ Hapus baris kosong atau pendek
# ===============================
before_rows = len(df)
df = df[df['berita'].str.len() > 10]
after_rows = len(df)
print(f"🧾 Menghapus {before_rows - after_rows} baris kosong/pendek.")

# ===============================
# 5️⃣ Hapus duplikat
# ===============================
before_rows = len(df)
df = df.drop_duplicates(subset='berita')
after_rows = len(df)
print(f"📉 Menghapus {before_rows - after_rows} duplikat.")

# ===============================
# 6️⃣ Simpan dataset bersih
# ===============================
df.to_csv(output_file, sep=';', index=False, encoding='utf-8')

print("\n✅ Dataset selesai dibersihkan!")
print(f"📁 File hasil: {output_file}")
print(f"📊 Jumlah data akhir: {len(df)} baris")
print("\nContoh hasil bersih:")
print(df.head(5))
