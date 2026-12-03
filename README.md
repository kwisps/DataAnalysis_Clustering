# Supply Chain Risk – Clustering Dashboard (Streamlit)

Group 6 · Data Analysis Project · UMN. Satu metode clustering per anggota:
K-Means (Michelle) · Hierarchical (Nasya) · DBSCAN (Owen) · GMM (Raphael).

## Jalankan lokal
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# taruh CSV di data/global_supply_chain_risk_2026.csv
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud
1. Buat repo GitHub (public), push seluruh isi folder ini (termasuk `data/*.csv`, ukuran kecil & CC0).
2. Buka https://share.streamlit.io, login dengan GitHub.
3. Klik **Create app** → pilih repo, branch `main`, Main file path: `app.py`.
4. (Advanced settings) pilih Python 3.11 atau 3.12.
5. Klik **Deploy**. Tunggu instalasi `requirements.txt` selesai.
6. Salin URL `https://<nama>.streamlit.app` untuk laporan/presentasi.
7. Update: `git push` ke branch yang sama → app otomatis redeploy.
