# Thực nghiệm và đánh giá (issue #16)

Chạy thử Original Backtracking và Binary WOA hiện có trên bộ dữ liệu của @Meringoc17 để tìm điểm yếu cần cải tiến.

## Cách chạy

```bash
python -m evaluation.benchmark --quick                  # chạy nhanh để kiểm tra (n <= 25)
python -m evaluation.benchmark --runs 10 --timeout 20   # bản đã chạy cho kết quả bên dưới
python -m evaluation.benchmark --sizes 15 25 35 --types strongly_correlated --runs 30
python -m pytest tests/test_benchmark.py                # kiểm thử module benchmark
```

Kết quả lưu ở `evaluation/results/`:

- `runs_*.csv`: mỗi dòng là một lần chạy.
- `summary_*.csv`: bảng tổng hợp theo bộ dữ liệu và thuật toán.
- `figures/`: biểu đồ thời gian, gap và đường hội tụ.

## Tiêu chí đánh giá

| Tiêu chí | Cột trong file kết quả | Ý nghĩa |
| --- | --- | --- |
| Giá trị tốt nhất | `best_value`, `mean_value`, `worst_value` | Tổng giá trị thuật toán tìm được |
| Thời gian chạy | `exec_time`, `mean_time` | Tính bằng giây, có giới hạn `--timeout` |
| Optimality gap | `gap_percent`, `mean_gap` | (giá trị tham chiếu - giá trị tìm được) / giá trị tham chiếu x 100, càng nhỏ càng tốt |
| Tỉ lệ đạt tối ưu | `is_optimal`, `optimal_rate` | Số lần chạy ra đúng giá trị tối ưu |
| Độ ổn định | `std_value` | Độ lệch chuẩn giữa các lần chạy của WOA |
| Khối lượng tính toán | `work` | Số nút duyệt (Backtracking) hoặc số lần đánh giá nghiệm (WOA) |
| Tính hợp lệ | `feasible` | Nghiệm không vượt sức chứa và giá trị khớp với các vật được chọn |
| Hết thời gian | `timed_out`, `timeouts` | Thuật toán bị dừng trước khi xong |

Backtracking là thuật toán tất định nên chỉ chạy 1 lần mỗi bộ dữ liệu. Binary WOA chạy nhiều lần với seed 0, 1, 2, ... để lấy trung bình.

**Giá trị tham chiếu để tính gap** (cột `ref_source`) được chọn theo thứ tự:

1. `dataset`: `optimal_value` có sẵn trong file JSON.
2. `backtracking`: kết quả của Backtracking khi chạy xong không bị timeout, nên là tối ưu chính xác.
3. `dp_reference`: quy hoạch động, chỉ dùng để lấy đáp án tối ưu cho bộ lớn mà Backtracking không chạy xong. Quy hoạch động không được đưa vào bảng so sánh. Muốn tắt thì thêm `--no-dp-reference`, khi đó tham chiếu là `best_known` (giá trị tốt nhất các thuật toán tìm được).

## Kết quả lần chạy đầu

Cấu hình: 24 bộ dữ liệu với n từ 10 đến 200, timeout 20 giây. Binary WOA dùng 30 cá voi, 100 vòng, 10 lần chạy.

| n | Loại | Tham chiếu | Backtracking: giá trị, thời gian | BWOA: trung bình, gap TB, tỉ lệ tối ưu, thời gian |
| --- | --- | --- | --- | --- |
| 15 | Không tương quan | 579 | 579, 0,005 s | 579,0; 0,00%; 100%; 0,19 s |
| 15 | Tương quan mạnh | 466 | 466, 0,005 s | 464,5; 0,32%; 40%; 0,15 s |
| 25 | Không tương quan | 1137 | 1137, 5,1 s | 1125,3; 1,03%; 30%; 0,19 s |
| 25 | Tương quan mạnh | 737 | 737, 4,9 s | 735,9; 0,15%; 70%; 0,18 s |
| 35 | Không tương quan | 1328 | 1308, hết 20 s (gap 1,51%) | 1328,0; 0,00%; 100%; 0,26 s |
| 50 | Không tương quan | 2183 | 1923, hết 20 s (gap 11,91%) | 2177,8; 0,24%; 30%; 0,32 s |
| 100 | Không tương quan | 4077 | 3317, hết 20 s (gap 18,64%) | 4074,6; 0,06%; 0%; 0,56 s |
| 200 | Không tương quan | 7725 | 5727, hết 20 s (gap 25,86%) | 7722,0; 0,04%; 0%; 1,11 s |
| 200 | Tương quan yếu | 5603 | 5120, hết 20 s (gap 8,62%) | 5602,0; 0,02%; 0%; 1,35 s |
| 200 | Tương quan mạnh | 6323 | 6063, hết 20 s (gap 4,11%) | 6323,0; 0,00%; 100%; 0,88 s |

Bảng đầy đủ 24 bộ dữ liệu nằm trong `results/summary_initial.csv`.

![Thời gian theo n](results/figures/time_vs_n.png)
![Gap theo n](results/figures/gap_vs_n.png)

## Điểm yếu tìm được

**Original Backtracking**

- Thời gian tăng theo hàm mũ: n = 15 mất 0,005 giây, n = 25 mất khoảng 5 giây (khoảng 40 triệu nút), từ n = 35 trở lên đều hết 20 giây. Nguyên nhân là chỉ cắt nhánh khi vượt sức chứa, không có cận trên để bỏ nhánh không thể tốt hơn.
- Khi bị dừng giữa chừng, nghiệm trả về rất kém: gap 25,86% ở n = 200 không tương quan. Thuật toán duyệt theo thứ tự vật trong file, nên các vật đáng giá ở cuối danh sách chưa kịp được xét.
- Hướng cải tiến: sắp vật theo tỉ số giá trị/trọng lượng, thêm cận trên kiểu cái túi phân số (branch and bound), lấy nghiệm của WOA làm cận dưới ban đầu.

**Binary WOA**

- Hội tụ sớm: ở n = 200, lần cải thiện cuối cùng trung bình rơi vào vòng 8 đến 18 trên tổng 100 vòng, các vòng sau không tìm được gì mới.
- Gần tối ưu nhưng ít khi chạm đúng tối ưu: n = 100 và 200 loại không tương quan, tương quan yếu có tỉ lệ đạt tối ưu 0%. Ở bài nhỏ (n = 25 không tương quan) gap lên tới 1,03% và chỉ 30% số lần chạy ra tối ưu.
- Kết quả tốt chủ yếu nhờ bước sửa nghiệm bỏ vật có tỉ số giá trị/trọng lượng thấp. Giá trị tăng từ khoảng 5400 lên 7690 ngay vòng đầu ở n = 200, phần cập nhật vị trí của WOA đóng góp ít.
- Hướng cải tiến (IBWOA): hàm chuyển chữ V, sửa nghiệm hai giai đoạn (bỏ vật kém rồi thêm vật tốt còn vừa), hệ số a giảm phi tuyến kèm đột biến, khởi tạo lại một phần đàn khi đứng yên.

**Về so sánh**

- Bài nhỏ (n <= 25): Backtracking chính xác và nhanh hơn WOA.
- Từ n = 35: chỉ WOA cho nghiệm tốt trong thời gian ngắn.

Hai thuật toán bổ sung cho nhau, nên hướng lai (dùng nghiệm WOA làm cận dưới cho Backtracking) đáng thử ở bước tiếp theo.
