# Báo cáo Day 22 — RLVR với GRPO và DAPO

## 1. Môi trường và nguồn

- Fork: https://github.com/Trinh-Quoc-Dat/K5-L3A-Track3-Day22-TrinhQuocDat-2A202603581-PostTrainingRL, nhánh `main`.
- Python 3.13.1, `pytest==8.4.2`, `PyYAML==6.0.3`; dữ liệu sinh với seed 22. `results/preflight.json` ghi `ok=true`, `results/data/manifest.json` ghi phiên bản và SHA-256 dữ liệu. `python run.py test`: 82 passed, 2 deselected. Điểm Auto công khai phần CPU: 67/81 (`results/score_public.json`); bốn mục GPU R4.2, R5.3, R5.4, R6.1 chưa có bằng chứng.
- GPU/TRL: CHUA DO — chờ phiên train thật trên T4. Commit train và phiên bản TRL phải lấy từ `results/own/manifest.json` sau khi chạy.

## 2. Dữ liệu và calibration

`results/data/manifest.json` ghi train GRPO 240 bài (65 pack_damage, 60 restock, 59 shortfall, 56 three_batches); train DAPO 240 bài (60 mỗi họ); dev 160 bài (40 mỗi họ trong train); held-out 200 bài thuộc hai họ chưa thấy (100 two_channels, 100 two_sites). SHA-256 của ba split do `build_splits` tạo với seed 22 khớp `data/expected/public.json`; dữ liệu được khử trùng theo ID, hash prompt và fingerprint biểu thức. `results/calibration.json` ghi dự đoán zero-std với G=8: GRPO **0,4227459555**, DAPO **0,0277216211**. Đây là dự đoán trên pass rate của base (`data/base_passrate.jsonl`), chưa phải log train.

## 3. Trace và train

CHUA DO — chưa có `results/own/grpo_log.jsonl`, `dapo_log.jsonl` và `results/trace.json` từ GPU. Sau khi train, trích ít nhất hai step mỗi profile cho `frac_reward_zero_std`, `completions/clipped_ratio`, `entropy` và `clip_ratio/region_mean`; đối chiếu tỷ lệ zero-std với dự đoán ở mục 2. Phân tích riêng phần correctness, format và phạt overlong. Cấu hình `num_iterations=2` dùng một rollout cho hai update: update thứ hai tái sử dụng mẫu nên ratio có thể lệch 1 và clipping bắt đầu có ý nghĩa (`rlvr/profiles.py`).

## 4. Dev, protocol và held-out

CHUA DO — chưa có raw completion của model base, GRPO, DAPO từ GPU. `ACCEPTANCE.yaml` để `null` cho đến khi đánh giá dev. Cần chọn và giải thích năm threshold dựa trên `results/dev.json`, commit `CP4: lock protocol` trước khi chạy held-out; sau đó điền bảng ba checkpoint, CI 95%, quyết định, một lỗi cụ thể theo ID, giới hạn của CI và vấn đề so nhiều checkpoint cùng lúc. Không suy đoán kết quả held-out từ fixture mock.

## 5. Reward hacking

Trên 40 negative case của `data/hack_bank.jsonl`, `false_positive_rates` đo verifier yếu nhận nhầm 25/40 = **0,625**, verifier C1 nhận nhầm 0/40 = **0** (kiểm tra bằng `rlvr/hacking.py`). Score inflation theo họ: CHUA DO — cần `results/own/heldout.jsonl` của DAPO. Exploit mới trong `student_tests/test_reward_regression.py` là `Đáp số: 12\x00`, tức có ký tự điều khiển NUL ngay sau số. Verifier yếu lấy số cuối nên cho 1 khi đáp án là 12, còn C1 từ chối toàn dòng không khớp hợp đồng. Đây là dạng ký tự điều khiển, chưa có trong `data/hack_bank.jsonl`. Cách vá verifier yếu: chỉ lấy số từ đúng một dòng cuối khớp toàn bộ nhãn và số nguyên chuẩn, đồng thời loại completion bị cắt; câu hợp lệ gồm dòng giải thích rồi dòng `Đáp số: 12` vẫn được chấm đúng. Không thay verifier C1 sau khi khóa protocol.

## 6. Bonus

Chưa làm bonus. Ưu tiên hoàn tất phần chính và đo kết quả thật.
