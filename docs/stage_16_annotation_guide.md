# Pedoman anotasi pendamping Stage 16 (usulan untuk verifikasi peneliti)

Dokumen pendamping ini tidak menggantikan `stage16_codebook.csv` yang telah dihasilkan dan dicatat *checksum*-nya oleh Tahap 16. Landasan pustaka berikut disusun untuk membantu peneliti mendokumentasikan dan memeriksa definisi operasional; jangan menyatakan bahwa seluruh pustaka telah digunakan sebelum pengumpulan data jika memang baru ditambahkan sekarang. Cocokkan definisi kategori sumber dengan pedoman anotasi himpunan data yang benar-benar digunakan. Jangan mengubah label sumber atau kategori konteks dalam lembar tinjauan.

## Unit analisis dan batas bukti

- Unit analisis: satu pos sasaran pada *ledger* OOF berjumlah 900 pos; bandingkan prediksi *seed ensemble* C0 dan C1 IndoBERTweet pada pos dan label acuan yang sama.
- C0: pos sasaran saja. C1: pos sasaran dengan kandidat konteks parent_1 (giliran sebelumnya) sesuai *pipeline*. Parent_2 sampai parent_4 membantu peninjau memahami anotasi himpunan data, tetapi bukan masukan C1. Bukti bahwa suatu frasa benar-benar bertahan setelah tokenisasi/*truncation* membutuhkan audit input terpisah.
- Hasil prediksi dihitung relatif terhadap label emas: both_correct, context_fixed_error, context_introduced_error, both_wrong. Hasil prediksi bukan kategori linguistik atau bukti kausal mekanisme internal model.
- Anotasi mekanisme merupakan interpretasi atas bukti linguistik yang dapat dibaca, bukan atribusi bobot perhatian, niat penulis, atau penyebab internal model.
- Peneliti harus membaca, mengoreksi dan mengonfirmasi seluruh kasus kesalahan sebelum finalisasi. Jangan menyebutnya hasil dua penilai manusia atau melaporkan reliabilitas antarkoder yang belum dihitung.

## A. Kategori konteks sumber (delapan kategori)

Kategori berikut berasal dari anotasi himpunan data, bukan hasil tinjauan kesalahan. Tabel ini adalah saran definisi untuk dokumentasi dan perlu diselaraskan dengan definisi asli.

| Kode sumber | Definisi operasional yang disarankan | Bukti inklusi | Eksklusi/landasan |
|---|---|---|---|
| explicit | Isi dan tujuan pos sasaran cukup jelas tanpa pos pendahulu | Penilaian label dapat didasarkan pada pos sasaran itu sendiri | Banyaknya kata kasar saja tidak cukup; lihat sasaran dan keberpihakan (Waseem et al., 2017). |
| ambiguous_reference | Referen, sasaran, atau entitas tersirat perlu dipulihkan dari percakapan | Kata ganti, demonstratif, atau rujukan eliptis yang membutuhkan anteseden | Referen sudah jelas di pos sasaran atau tidak dapat dipastikan dari percakapan; Markov & Daelemans (2022). |
| opinion_attack_ambiguity | Tidak jelas apakah pernyataan mengkritik ide/perilaku atau merendahkan orang/kelompok | Perbedaan sasaran penilaian dan personalisasi serangan terlihat dari giliran lain | Kritik tajam tidak otomatis AL/HS; Waseem et al. (2017); Markov & Daelemans (2022). |
| escalation | Hubungan antargiliran menunjukkan konflik meningkat atau balasan menjadi personal | Perubahan nada, serangan balik, penguatan konflik; tunjuk urutan giliran sebagai bukti | Topik kontroversial atau pos induk kasar saja bukan bukti eskalasi. Terkait konteks perilaku antisosial: Cheng et al. (2017). |
| quotation_or_counterspeech | Pos sasaran menyebut, mengutip, melaporkan, menolak, atau menentang ujaran sebelumnya | Penanda kutipan/penyebutan, negasi, koreksi, perlawanan, atau sikap dukung yang relevan dengan label | Kutipan bukan selalu penolakan; penerimaan/*endorsement* harus diuji dari stance; Yu et al. (2022). |
| sarcasm_or_irony | Ketidakselarasan makna literal dan makna evaluatif yang ditafsirkan | Pujian semu, pertanyaan retoris yang memperlihatkan kontradiksi dengan peristiwa atau ucapan sebelumnya, atau pembalikan pragmatis yang bisa dijelaskan | Tawa, emoji, humor, hiperbola, atau label sumber saja tidak cukup; Ghosh et al. (2018); Van Hee et al. (2018); Oprea & Magdy (2020); Suhartono et al. (2024). |
| coded_language_or_euphemism | Ujaran memakai istilah, eufemisme, stereotip atau rujukan terselubung dengan makna relevan yang bergantung pada konteks lokal | Bukti penggunaan istilah dan sasaran dalam teks; jika perlu sumber linguistik setempat yang dapat dipertanggungjawabkan | Istilah yang tidak diketahui maknanya tidak boleh diasumsikan sebagai kode kebencian; ElSherief et al. (2021). |
| other_and_mixed | Fenomena kontekstual lain atau kombinasi beberapa kategori dengan bukti yang memadai | Jelaskan pola atau kategori yang beririsan | Jangan jadikan kategori ini tempat menampung ketidakpastian tanpa alasan; definisi operasional setempat. |

## B. Mekanisme kesalahan (kode Stage 16 yang tetap)

| Kode | Syarat penetapan | Contoh bukti (parafrasa) | Landasan |
|---|---|---|---|
| REFERENT_OR_TARGET_RESOLUTION | Referen yang semula samar menjadi jelas atau gagal menjadi jelas dalam konteks | Kata ganti ternyata merujuk individu atau kelompok identitas | Markov & Daelemans (2022) |
| QUOTATION_OR_MENTION_VS_ENDORSEMENT | Penyebutan, kutipan, atau pelaporan berpotensi terbaca sebagai penggunaan/dukungan serangan atau sebaliknya | Daftar istilah yang sedang dijelaskan, bukan ditujukan sebagai hinaan | Yu et al. (2022) |
| SARCASM_IRONY_OR_PRAGMATIC_REVERSAL | Kontradiksi makna literal/evaluatif mempunyai hubungan yang material dengan kesalahan | Pujian semu yang disusul kritik konsisten dengan percakapan | Van Hee et al. (2018); Ghosh et al. (2018); Oprea & Magdy (2020); Suhartono et al. (2024) |
| PERSONAL_ABUSE_VS_GROUP_DIRECTED_HATE | Batas AL–HS atau sasaran kelompok/identitas merupakan isu utama | Hinaan terhadap profesi, perilaku, atau individu tertukar dengan serangan berbasis identitas | Waseem et al. (2017); Markov & Daelemans (2022); skema gold asli penelitian |
| LEXICAL_AMBIGUITY_OR_SLUR_SENSE | Makna kata, slang, atau seruan berubah sesuai penggunaannya | Kata kasar merupakan seruan kaget, bukan serangan | ElSherief et al. (2021), terutama konteks istilah terselubung; perlu bukti lokal untuk makna leksikal |
| DISCOURSE_RELATION_OR_STANCE | Hubungan persetujuan, penolakan, pembelaan, koreksi atau balasan merupakan isu utama | Pos sasaran membantah generalisasi pos induk | Yu et al. (2022) |
| IRRELEVANT_MISLEADING_OR_INSUFFICIENT_CONTEXT | Pos induk membawa informasi yang berpotensi menyesatkan atau tidak memberi informasi yang diperlukan | Pos induk menghina, pos sasaran memberi saran netral; atau referen tidak tercakup P1 | Pavlopoulos et al. (2020); kode operasional penelitian |

Kode cadangan (*fallback code*): OTHER untuk mekanisme lain yang didukung bukti; UNCERTAIN_NEEDS_ADJUDICATION jika bukti tidak cukup; kontrol benar sesuai label emas tidak dipilih ke lembar tinjauan kesalahan baru. Jika ketidakpastian belum dapat diselesaikan, laporkan jumlahnya secara terpisah dan jangan menafsirkannya sebagai mekanisme linguistik yang terbukti.

## C. Prosedur pemeriksaan

1. Baca pos sasaran tanpa pos induk terlebih dahulu dan cek apakah sasaran, makna, dan keberpihakan sudah jelas.
2. Baca P1 dan kemudian P2–P4 untuk memahami konteks penuh. Pisahkan bukti yang tersedia untuk C1 dari bukti yang hanya tersedia untuk peninjau.
3. Bandingkan prediksi C0 dan C1 dengan label emas; jangan mengubah hasil prediksi, jenis konteks, atau label emas.
4. Tentukan mekanisme utama paling spesifik yang didukung bukti, bukan dengan menyalin context_type. Tambahkan mekanisme sekunder hanya jika ada bukti tersendiri; kosong jika tidak.
5. Tulis catatan yang menunjuk frasa atau giliran yang relevan dan arah kesalahan. Beri tingkat keyakinan peninjau:
    - **High**, jika bukti linguistik yang jelas mendukung penafsiran tersebut.
    - **Medium**, jika penafsiran tersebut masuk akal, namun ada penjelasan alternatif lainnya.
    - **Low**, jika bukti yang ada tidak cukup, pernyataan tersebut sangat ambigu, atau label emas tersebut memerlukan pemeriksaan lebih lanjut.  
  Ketiga tingkat keyakinan di atas bukan probabilitas model.
6. Bila memungkinkan, penilai kedua yang memahami bahasa Indonesia memeriksa kasus secara independen (idealnya seluruh kasus kesalahan), kemudian diskusikan perbedaan. Laporkan jumlah penilai, kriteria, proses konsensus, serta ukuran kesepakatan hanya bila benar-benar dihitung. Gunakan *reviewed* setelah verifikasi manusia dan *adjudicated* hanya setelah ajudikasi nyata. Jika kasus telah ditinjau tetapi belum terselesaikan, gunakan status unresolved, kode UNCERTAIN_NEEDS_ADJUDICATION, confidence low, dan catatan alasan; kosongkan kode sekunder.
7. Jika label emas meragukan, catat kritiknya tanpa mengubah data. Jika peneliti memutuskan memang ada kesalahan anotasi himpunan data, perlakukan koreksi himpunan data sebagai revisi terpisah dengan audit implikasi untuk eksperimen, bukan sekadar menyunting lembar Tahap 16.

## D. Sampel dan penempatan laporan

Dari *ledger* 900 pos pada eksperimen saat ini, 131 memiliki minimal satu prediksi salah. Tahap 16 yang direvisi memilih semua kasus kesalahan secara dinamis, bukan menggunakan kuota 90 atau 131 yang ditetapkan sebelumnya. Sebanyak 38 usulan anotasi kasus kesalahan dari tinjauan awal dapat diimpor untuk verifikasi manusia; 93 kasus kesalahan lainnya memerlukan anotasi awal. Sebanyak 52 kontrol dalam lembar lama tidak dimasukkan dalam lembar kesalahan baru. Seluruh 769 pos dengan kedua prediksi benar tetap berada dalam *ledger* kuantitatif. Proporsi mekanisme menggambarkan kasus kesalahan yang diamati dalam kohort OOF ini, bukan prevalensi pada pos baru. Jangan menambah/mengurangi baris pada lembar yang diverifikasi terhadap templat *immutable*.

Bab III: jelaskan analisis kesalahan kualitatif terarah, definisi dan kriteria, penarikan sampel, prosedur peninjauan, dan batas inferensi. Bab IV: laporkan hasil kuantitatif 900 pos, cakupan semua 131 kasus kesalahan yang teramati, distribusi mekanisme pada kasus kesalahan (dengan kategori *unresolved* terpisah), ketidakpastian, dan contoh representatif (disamarkan bila perlu). Lampiran: *codebook* lengkap dengan definisi inklusi/eksklusi, sumber, dan aturan ajudikasi. Jangan menganggap studi tentang sarkasme berbahasa Inggris memvalidasi secara langsung kategori bahasa Indonesia: sesuaikan dengan bukti linguistik lokal.

## Referensi

- Hsieh, H.-F., & Shannon, S. E. (2005). Three approaches to qualitative content analysis. *Qualitative Health Research, 15*(9), 1277–1288. https://doi.org/10.1177/1049732305276687 — penggunaan teori/riset terdahulu untuk membentuk kode awal analisis terarah.
- Waseem, Z., Davidson, T., Warmsley, D., & Weber, I. (2017). Understanding abuse: A typology of abusive language detection subtasks. *Proceedings of the First Workshop on Abusive Language Online*, 78–84. https://doi.org/10.18653/v1/W17-3012
- Markov, I., & Daelemans, W. (2022). The role of context in detecting the target of hate speech. *Proceedings of the Third Workshop on Threat, Aggression and Cyberbullying*, 37–42. https://aclanthology.org/2022.trac-1.5/
- Yu, X., Blanco, E., & Hong, L. (2022). Hate speech and counter speech detection: Conversational context does matter. https://aclanthology.org/2022.naacl-main.433/
- Ghosh, D., Fabbri, A. R., & Muresan, S. (2018). Sarcasm analysis using conversation context. https://aclanthology.org/J18-4009/
- Van Hee, C., Lefever, E., & Hoste, V. (2018). SemEval-2018 Task 3: Irony detection in English tweets. *Proceedings of the 12th International Workshop on Semantic Evaluation*, 39–50. https://doi.org/10.18653/v1/S18-1005
- Oprea, S., & Magdy, W. (2020). iSarcasm: A dataset of intended sarcasm. https://aclanthology.org/2020.acl-main.118/
- Suhartono, D., Wongso, W., & Handoyo, A. T. (2024). IdSarcasm: Benchmarking and evaluating language models for Indonesian sarcasm detection. *IEEE Access, 12*, 87323–87332. https://doi.org/10.1109/ACCESS.2024.3416955
- ElSherief, M., Ziems, C., Muchlinski, D., Anupindi, V., Seybolt, J., De Choudhury, M., & Yang, D. (2021). Latent hatred: A benchmark for understanding implicit hate speech. *Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing*, 345–363. https://doi.org/10.18653/v1/2021.emnlp-main.29
- Cheng, J., Bernstein, M., Danescu-Niculescu-Mizil, C., & Leskovec, J. (2017). Anyone can become a troll: Causes of trolling behavior in online discussions. *Proceedings of the ACM Conference on Computer Supported Cooperative Work and Social Computing*, 1217–1230. https://doi.org/10.1145/2998181.2998213
- Pavlopoulos, J., Sorensen, J., Dixon, L., Thain, N., & Androutsopoulos, I. (2020). Toxicity detection: Does context really matter? *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics*, 4296–4305. https://doi.org/10.18653/v1/2020.acl-main.396
- O’Connor, C., & Joffe, H. (2020). Intercoder reliability in qualitative research: Debates and practical guidelines. *International Journal of Qualitative Methods, 19*. https://doi.org/10.1177/1609406919899220

Referensi mendukung konsep, bukan menyatakan bahwa kategori lokal merupakan taksonomi tunggal yang diadopsi utuh dari satu studi.
