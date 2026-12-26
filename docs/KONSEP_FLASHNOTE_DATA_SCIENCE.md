# Desain Flashcard-Agent Belajar

Mahasiswa memilih bab Sains Data, membaca ringkasan, lalu mencoba studi kasus dari subbab terpilih. Balik kartu untuk melihat pembahasan dan rujukan. Pilih **Paham subbab materi** untuk menandai selesai dan lanjut, atau **Ulangi lagi** untuk memprioritaskan konsep pada latihan berikutnya.

Streamlit menjalankan tampilan dan logika Python dalam satu aplikasi. Korpus berisi 500 entri materi dan 100 catatan web. Aplikasi mengambil rujukan dengan filter bab dan pencocokan Jaccard, lalu menggunakan LLM pre-trained melalui Groq untuk membuat ringkasan dan kartu. Progres tersimpan selama sesi Streamlit.

Notebook evaluasi membandingkan TF-IDF dan sentence embedding MiniLM untuk pencarian rujukan berdasarkan kueri dan label yang sama. Hasil dapat diekspor sebagai gambar untuk halaman **Cara kerja agen**.
