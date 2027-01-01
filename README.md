# CineMatch – Hệ thống gợi ý phim cá nhân hóa đa phương thức

Đồ án cuối kỳ môn **Học máy** của **Nhóm 24**. CineMatch dùng thể loại, mô tả và màu sắc poster để tìm các phim có nội dung tương tự. Từ lịch sử chấm sao của từng người, hệ thống xếp hạng **10 phim chưa được người đó đánh giá** và giải thích vì sao mỗi phim được đề xuất.

[Ứng dụng](app.py) · [Notebook thực nghiệm](MovieKNN.ipynb) · [Báo cáo Word](BaoCao/Nhom24_BaoCaoCuoiKy_HocMay.docx)

| Bạn muốn làm gì? | Bắt đầu ở đâu? |
| --- | --- |
| Mở web và thử gợi ý ngay | [Chạy CineMatch](#chay-web) |
| Kiểm tra hệ thống với người dùng cũ và mới | [Kịch bản demo](#demo) |
| Chạy từng ô, đánh giá hoặc tạo lại mô hình | [Hướng dẫn notebook](#notebook) |
| Hiểu điểm gợi ý và đọc kết quả | [Cách xếp hạng](#xep-hang) · [Kết quả thực nghiệm](#ket-qua) |
| Khắc phục lỗi khi chạy | [Xử lý sự cố](#su-co) |

<a id="chay-web"></a>

## 1. Chạy CineMatch

Kho mã đã kèm [mô hình KNN](models/notebook/best_model.pkl), dữ liệu đã xử lý và 2.000 poster. Bạn có thể chạy web ngay sau khi cài Python và thư viện. Ứng dụng đọc dữ liệu cục bộ, không cần khóa API TMDB hay tệp `.env`.

### 1.1. Lấy mã nguồn

Nếu đã tải dự án, mở thư mục chứa cả `app.py` và `MovieKNN.ipynb` trong VS Code rồi chọn **Terminal → New Terminal**. Nếu chưa có mã nguồn, chạy hai lệnh sau trong terminal có Git.

```bash
git clone https://github.com/phanngoctrung2006-art/multimodal-movie-recommender.git
cd multimodal-movie-recommender
```

Bạn cũng có thể chọn **Code → Download ZIP** trên GitHub, giải nén rồi mở thư mục chứa `app.py`.

### 1.2. Cài đặt và khởi động

Dự án đã được kiểm tra trên Windows với **Python 3.14.0 (64-bit)**. Các lệnh dưới đây gọi trực tiếp Python trong môi trường ảo để tránh cài nhầm thư viện. Nếu đã có `.venv` hoạt động, bỏ qua lệnh tạo môi trường.

**Windows – PowerShell**

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy==2.5.4 pandas==2.3.3
.\.venv\Scripts\python.exe app.py
```

**macOS hoặc Linux** với Python 3.14

```bash
python3.14 -m venv .venv
./.venv/bin/python -m pip install numpy==2.5.4 pandas==2.3.3
./.venv/bin/python app.py
```

Mở **[http://127.0.0.1:8501](http://127.0.0.1:8501)** khi terminal hiện dòng `CineMatch đang chạy tại http://127.0.0.1:8501`. Giữ terminal mở trong khi dùng web. Nhấn **Ctrl + C** để dừng. Lần sau chỉ cần chạy lại lệnh cuối.

Ứng dụng dùng máy chủ HTTP có sẵn trong Python. Streamlit là lựa chọn bổ sung. Nếu muốn thử, cài và chạy trong cùng môi trường bằng hai lệnh sau.

```powershell
.\.venv\Scripts\python.exe -m pip install streamlit
.\.venv\Scripts\python.exe -m streamlit run app.py
```

> Chỉ mở tệp `.pkl` từ nguồn bạn tin cậy. Nếu muốn tự tạo mô hình từ dữ liệu gốc, hãy chạy notebook đến hết mục 18.1 trước khi mở web.

<a id="demo"></a>

## 2. Kịch bản demo

### Kiểm tra gợi ý cá nhân hóa

1. Nhấn nút hồ sơ ở góc trên bên phải và chọn **User 11**.
2. Mở **Gợi ý cho bạn**. Với dữ liệu gốc, *Casino Royale (2006)* đứng đầu với khoảng **4,718 điểm KNN**.
3. Chọn **Vì sao được gợi ý?** để xem các phim đã thích đóng góp vào điểm số. *Con Air (1997)* đóng góp nhiều nhất trong ví dụ này.
4. Đổi sang **User 388**. Phim đứng đầu sẽ chuyển thành *Ice Age: Dawn of the Dinosaurs (2009)*. Mở **Thư viện** để đối chiếu lịch sử đã chấm.

### Kiểm tra người dùng mới

Chọn **Hồ sơ mới**. Nếu đã thử chấm điểm trước đó, chọn **Hoàn tác đánh giá thử** để trở về hồ sơ trống. Dùng ô tìm kiếm hoặc nhấn phím `/` để tìm *The Shawshank Redemption (1994)*.

| Thao tác | Cách gợi ý | Phim đứng đầu dự kiến |
| --- | --- | --- |
| Chưa đánh giá phim nào | Xếp theo lượt thích trên train | The Shawshank Redemption (1994) |
| Chấm phim này 3,5 sao | Loại phim đã chấm, tiếp tục dùng độ phổ biến | Forrest Gump (1994) |
| Đổi điểm phim này thành 5 sao | Tìm phim tương tự bằng KNN | Carlito’s Way (1993) |

Các mốc trên dùng mô hình đi kèm và hồ sơ không có đánh giá thử nào khác. Lượt chấm thử được lưu theo hồ sơ trong phiên của tab trình duyệt. Danh sách phim đã lưu dùng bộ nhớ cục bộ của trình duyệt. Nút lưu phim không làm thay đổi điểm gợi ý. Các thao tác này không ghi vào CSV hay mô hình.

<a id="notebook"></a>

## 3. Chạy notebook trong VS Code

Cài tiện ích **Python** và **Jupyter** của Microsoft trong VS Code. Sau bước cài NumPy và pandas ở mục 1, chạy thêm lệnh sau trong terminal của dự án.

**Windows**

```powershell
.\.venv\Scripts\python.exe -m pip install matplotlib==3.11.2 Pillow==13.0.0 scikit-learn==1.10.0 threadpoolctl==3.8.0 ipykernel==7.4.0
```

**macOS hoặc Linux**

```bash
./.venv/bin/python -m pip install matplotlib==3.11.2 Pillow==13.0.0 scikit-learn==1.10.0 threadpoolctl==3.8.0 ipykernel==7.4.0
```

Mở [MovieKNN.ipynb](MovieKNN.ipynb), chọn **Select Kernel → Python Environments** rồi chọn Python trong `.venv`. Dùng **Shift + Enter** để chạy một ô và chuyển sang ô tiếp theo.

### 3.1. Chỉ xem gợi ý từ mô hình đã lưu

Chạy ô code ngay dưới **18.2. Đọc mô hình và gợi ý phim**. Đổi hai biến đầu ô để chọn hồ sơ và số phim cần xem.

```python
USER_DEMO = 11
TOP_DEMO = 10
```

Chạy lại ô đó và hai ô tiếp theo để xem bảng xếp hạng, điểm đóng góp và poster. Mục **18.3** minh họa người dùng mới. Có thể dùng các mục này ngay sau khi mở notebook trong một phiên Python mới.

### 3.2. Chạy toàn bộ thí nghiệm

Chọn **Restart Kernel** rồi **Run All**. Nếu đang mở ứng dụng, dừng máy chủ trước khi tạo lại dữ liệu và khởi động lại sau khi hoàn tất.

| Mục | Công việc | Kết quả cần kiểm tra |
| --- | --- | --- |
| 1–4 | Đọc dữ liệu, EDA, làm sạch, chia theo thời gian và lọc danh mục | 2.000 phim, 77.938 lượt đánh giá, 4 tệp CSV đã xử lý |
| 5–9 | Mã hóa nội dung, chuẩn hóa Z-score và L2, chuẩn bị PCA | 19 đặc trưng thể loại, 500 đặc trưng văn bản và 96 đặc trưng màu |
| 10–13 | Tạo hồ sơ, tính độ phổ biến, xây dựng hàm KNN và chấm điểm | Phân biệt phim đã đánh giá và phim được yêu thích |
| 14–15 | Thử 60 cấu hình trên validation, so sánh nguồn đặc trưng và hai bản KNN | Trọng số 30/50/20, K = 25, PCA còn 381 chiều |
| 16–17 | Đánh giá và trực quan hóa trên validation và test | Bảng so sánh NumPy, scikit-learn và Popularity |
| 18 | Lưu, nạp lại mô hình và chạy demo | Tệp `models/notebook/best_model.pkl` và Top 10 kèm giải thích |

> **Run All** ghi lại các tệp trong `data/processed/` ở mục 4 và thay thế `best_model.pkl` ở mục 18.1. Nếu bạn đã tự huấn luyện một phiên bản muốn giữ, hãy sao lưu các tệp này trước khi chạy.

<a id="xep-hang"></a>

## 4. CineMatch xếp hạng phim như thế nào?

Mỗi phim được biểu diễn bằng thể loại đa nhãn (multi-hot), số lần xuất hiện của các từ trong mô tả (Bag of Words) và phân bố màu RGB của poster. Sau chuẩn hóa, hệ thống nhân từng nhóm với trọng số tương ứng rồi ghép thành vector 615 chiều. PCA giữ ít nhất 90% phương sai. KNN dùng khoảng cách Euclidean trên các vector sau PCA để tìm 25 phim gần nhất cho mỗi phim.

Khi có người dùng, hệ thống thực hiện bốn bước.

1. Lấy các phim người đó đã chấm **từ 4 sao**. Mỗi phim nguồn có trọng số bằng số sao trừ 3.
2. Với mỗi phim nguồn, cộng điểm cho các phim thuộc 25 láng giềng của nó. Khoảng cách càng nhỏ thì đóng góp càng lớn.
3. Loại tất cả phim người dùng đã đánh giá, kể cả phim dưới 4 sao.
4. Lấy 10 phim có tổng điểm cao nhất. Khi bằng điểm, ưu tiên phim có nhiều lượt thích trên train, sau đó theo thứ tự danh mục. Nếu chưa có phim yêu thích, dùng Popularity.

Với phim ứng viên $j$, tập $L_u$ gồm các phim người dùng $u$ yêu thích. Chỉ những phim $i$ có $j$ trong tập láng giềng $N_K(i)$ mới góp điểm.

$$
\operatorname{score}(u,j)=\sum_{\substack{i\in L_u \\ j\in N_K(i)}}\frac{r_{ui}-3}{1+d(i,j)}
$$

Trong đó $r_{ui}$ là số sao đã chấm và $d(i,j)$ là khoảng cách giữa hai phim. **Điểm KNN dùng để xếp hạng và có thể lớn hơn 5.** Ví dụ, phim nguồn được chấm 5 sao và cách ứng viên 0,6941 sẽ góp khoảng $(5-3)/(1+0{,}6941) = 1{,}1806$ điểm.

### Vì sao kết quả trên web có thể khác ví dụ trong notebook?

Notebook sắp xếp đánh giá theo thời gian **riêng cho từng người**, chia khoảng 70% train, 15% validation và 15% test. Từ các phim có mã TMDB, notebook chọn 2.000 phim được đánh giá nhiều nhất trên train rồi lọc cả ba tập theo danh mục đó.

| Giai đoạn | Lịch sử dùng để gợi ý | Dữ liệu dùng để chấm kết quả |
| --- | --- | --- |
| Chọn tham số | Train (57.479 lượt) | Validation (10.519 lượt) |
| Kiểm thử sau khi chốt tham số | Train và validation | Test (9.940 lượt) |
| Demo trên web và mục 18.2 | Toàn bộ lịch sử đã lọc | Không tính lại chỉ số thực nghiệm |

Ví dụ, ở phần minh họa dùng train, User 388 có 4 phim yêu thích và *An American Tail (1986)* đứng đầu. Trên web, hồ sơ này đã có 10 phim yêu thích. Muốn đối chiếu trực tiếp với web, đặt `USER_DEMO = 388` tại mục 18.2 và hoàn tác các đánh giá thử trên web.

<a id="ket-qua"></a>

## 5. Kết quả thực nghiệm

Notebook thử 6 bộ trọng số và 10 giá trị K, chọn cấu hình có **NDCG@10 cao nhất trên validation**. Cấu hình được chọn dùng 30% cho thể loại, 50% cho mô tả và 20% cho poster. Với cùng K = 25, thêm poster làm NDCG@10 trên validation tăng từ 0,01857 lên 0,02569.

Hai bản KNN cho cùng 10 phim theo cùng thứ tự ở cả 567 người dùng validation và 572 người dùng test. Khi chất lượng bằng nhau, notebook chọn bản có trung vị thời gian xây bảng láng giềng thấp hơn qua 5 lần đo. Mô hình đi kèm dùng **scikit-learn**. Tốc độ có thể thay đổi theo máy.

| Chỉ số | KNN validation | Popularity validation | KNN test | Popularity test |
| --- | ---: | ---: | ---: | ---: |
| Precision@10 | 0,01799 | 0,05485 | 0,01521 | 0,04755 |
| Recall@10 | 0,02288 | 0,08016 | 0,01626 | 0,05880 |
| F1@10 | 0,01595 | 0,05203 | 0,01274 | 0,04235 |
| NDCG@10 | 0,02569 | 0,08399 | 0,01995 | 0,06799 |
| HitRate@10 | 14,46% | 32,80% | 12,59% | 28,15% |
| Coverage@10 | 54,30% | 3,90% | 52,55% | 4,60% |

Một phim được tính là trúng nếu nằm trong Top 10 và được người dùng chấm từ 4 sao trong tập đánh giá. Chỉ người có lịch sử và có ít nhất một phim yêu thích trong tập đánh giá mới được tính.

Trên test, **Popularity** gợi ý trúng ít nhất một phim cho 161 người, so với 72 người của KNN. **KNN** đưa 1.051 phim khác nhau vào các danh sách gợi ý, so với 92 phim của Popularity. Độ phủ cao cho biết hệ thống khai thác nhiều phim hơn trên toàn danh mục, chưa cho biết từng người có hài lòng hơn hay không.

## 6. Cấu trúc dự án và nguồn dữ liệu

| Đường dẫn | Vai trò |
| --- | --- |
| [app.py](app.py) | Máy chủ cục bộ, giao diện CineMatch và logic gợi ý |
| [MovieKNN.ipynb](MovieKNN.ipynb) | Xử lý dữ liệu, xây dựng KNN, đánh giá và lưu kết quả |
| [data/raw/](data/raw/) | `movies.csv`, `ratings.csv`, `links.csv` và `tmdb_movies.csv` |
| [data/posters/](data/posters/) | Ảnh của từng phim theo tên `<movieId>.jpg` |
| [data/backdrops.webp](data/backdrops.webp) | Ảnh nền trang chủ |
| [data/processed/](data/processed/) | `movies_clean.csv`, `train.csv`, `val.csv`, `test.csv` |
| [models/notebook/](models/notebook/) | Bảng láng giềng, độ tương đồng, hồ sơ, danh mục, độ phổ biến và cấu hình trong `best_model.pkl` |
| [BaoCao/](BaoCao/) | Báo cáo đồ án của Nhóm 24 |

- **[MovieLens Latest Small](https://grouplens.org/datasets/movielens/latest/)** của GroupLens cung cấp 100.836 đánh giá, 610 người dùng và 9.742 phim. Xem [mô tả, điều kiện sử dụng và trích dẫn](data/raw/README.txt).
- **[TMDB](https://www.themoviedb.org/)** cung cấp thông tin phim và poster. Tệp `links.csv` ánh xạ `movieId` của MovieLens sang `tmdbId`. Dự án đã lưu dữ liệu cần thiết để chạy cục bộ.

This product uses the TMDB API but is not endorsed or certified by TMDB.

<a id="su-co"></a>

## 7. Xử lý sự cố

| Hiện tượng | Cách xử lý |
| --- | --- |
| PowerShell không nhận lệnh `py` | Kiểm tra `python --version`. Nếu đã có Python 3.14, dùng `python -m venv .venv`. |
| `ModuleNotFoundError` | Cài thư viện bằng đúng Python trong `.venv`. Trong VS Code, kiểm tra lại **Select Kernel** và khởi động lại kernel. |
| Không thấy `data/raw/ratings.csv` | Mở thư mục gốc của dự án. Chạy `from pathlib import Path` rồi `print(Path.cwd())` trong notebook để kiểm tra thư mục làm việc. |
| Thiếu `best_model.pkl` hoặc CSV đã xử lý | Khôi phục các tệp đi kèm cùng phiên bản hoặc chạy lại notebook từ đầu đến mục 18.1. Sau đó khởi động lại web. |
| Cổng 8501 đang được dùng | Chạy `.\.venv\Scripts\python.exe app.py --port 8502` và mở [http://127.0.0.1:8502](http://127.0.0.1:8502). |
| Ảnh phim bị thiếu | Kiểm tra thư mục `data/posters/` và tên tệp theo `movieId` của MovieLens. Ví dụ, phim có mã 318 dùng `data/posters/318.jpg`. |
| Thay đổi đánh giá nhưng vẫn thấy phim phổ biến | Kiểm tra hồ sơ có ít nhất một phim được chấm từ 4 sao và mở đúng mục **Gợi ý cho bạn**. |
