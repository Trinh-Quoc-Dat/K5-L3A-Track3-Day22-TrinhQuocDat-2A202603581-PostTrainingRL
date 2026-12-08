# Báo cáo Day 22 — RLVR với GRPO và DAPO

## 1. Môi trường và nguồn bằng chứng

- Fork: https://github.com/Trinh-Quoc-Dat/K5-L3A-Track3-Day22-TrinhQuocDat-2A202603581-PostTrainingRL, nhánh `main`.
- CPU: Python 3.13.1; `run.py test` đạt 82 test trước phiên GPU. `results/preflight.json` và `results/data/manifest.json` ghi kết quả preflight và SHA-256 dữ liệu.
- GPU thật: Tesla T4, fp16, Python 3.13.16, PyTorch 2.14.1+cu130, TRL 1.19.0, Transformers 5.24.1, PEFT 0.22.0. Model `Qwen/Qwen3.5-2B`, revision `15852e8c16360a2fea060d615a32b45270f8a8fc`. Nguồn là `results/own/manifest.json`, log, rollout, adapter và completion dev của chính run; `run.py check-run results/own` đã đạt. Đây là smoke test và 60 bước train cho mỗi profile, không phải thí nghiệm nhiều seed.

## 2. Dữ liệu và calibration

Train GRPO 240 bài, train DAPO 240 bài, dev 160 bài thuộc bốn họ đã thấy; held-out 200 bài thuộc hai họ chưa thấy. Các split được tạo với seed 22 và khử trùng theo ID, prompt, fingerprint biểu thức. Trước train, dự đoán tỷ lệ nhóm zero-std với G=8 từ `data/base_passrate.jsonl`: GRPO 0,4227459555; DAPO 0,0277216211 (`results/calibration.json`). Đây là dự đoán trên proxy, không phải số đo từ rollout.

## 3. Trace và diễn biến train

`results/trace.json` đối chiếu reward và advantage tính lại từ rollout thật. Ví dụ DAPO, nhóm `restock-0200` ở step 9 có mẫu đúng reward 1,1 (correctness 1, format 0,1, phạt overlong 0), mẫu sai reward 0,1; advantage tương ứng xấp xỉ +0,9352 và -0,9352. Mức correctness chi phối chênh lệch trong nhóm; format là phần thưởng nhỏ, còn overlong ở ví dụ này bằng 0.

| Profile, step | `frac_reward_zero_std` | `completions/clipped_ratio` | `entropy` | `clip_ratio/region_mean` |
|---|---:|---:|---:|---:|
| GRPO, 1 | 0,25 | 0 | 0,09533 | 0 |
| GRPO, 2 | 0,25 | 0 | 0,09533 | 0 |
| DAPO, 1 | 0 | 0 | 0,13789 | 0 |
| DAPO, 2 | 0 | 0 | 0,13789 | 0 |

Hai update đầu dùng lại cùng rollout do `num_iterations=2`, nên các số liệu về nhóm và entropy trùng nhau; ratio ở update sau có thể thay đổi và clipping có cơ hội tác động khi policy lệch khỏi policy sinh mẫu. Trong log hai step này clip ratio vẫn bằng 0. Trung bình năm step đầu: zero-std GRPO 0,35, DAPO 0,025, tương đối gần dự đoán proxy 0,423 và 0,0277; năm step cuối tăng lên 1,0 và 0,9833 vì phần lớn nhóm đã trả lời đồng nhất. Entropy năm step đầu/cuối giảm từ 0,1224 xuống 0,0154 (GRPO) và từ 0,1614 xuống 0,0084 (DAPO). Correctness trong hai profile tăng lên 1,0 ở năm step cuối; phần thưởng format khoảng 0,1 và không có tín hiệu phạt overlong trong các mẫu minh họa. Dự đoán zero-std trước train không mô tả giai đoạn policy đã hội tụ.

## 4. Dev và khóa giao thức

`results/dev.json` được tính từ `results/own/dev.jsonl`: 160 prompt, 2400 hàng gồm base, GRPO, DAPO; mỗi checkpoint có greedy và bốn mẫu ở cùng cấu hình decode. Bootstrap phân tầng theo họ bài, 2000 lần, seed 2209.

| Checkpoint | pass@1 | pass@4 | Format rate | Cải thiện pass@1 so với base, CI 95% |
|---|---:|---:|---:|---:|
| Base | 0,55469 | 0,81250 | 0,99375 | — |
| GRPO | 0,98125 | 1,00000 | 0,99750 | +0,42656 [0,38281; 0,46875] |
| DAPO | 0,99844 | 1,00000 | 1,00000 | +0,44375 [0,40000; 0,48594] |

Trên dev, DAPO hơn GRPO 0,01719 pass@1, CI 95% [0,00781; 0,02813]. Đây là so sánh hai profile khác nhau đồng thời ở sampling, reward overlong, clipping, mask và loss; không quy công cho một thành phần riêng lẻ. Hai profile đều đạt pass@4 1,0 trên dev, nên chỉ số này đã bão hòa.

Năm threshold đã chọn từ dev trước khi chạy held-out (`ACCEPTANCE.yaml`): `min_delta_pass_at_1=0.03`, `min_ci_lower_pass_at_1=0.0`, `min_delta_pass_at_4=0.03`, `min_format_rate=0.98`, `max_family_drop_pass_at_1=0.05`. Chúng yêu cầu cải thiện có ý nghĩa thực hành ít nhất 3 điểm phần trăm ở cả một và bốn mẫu, cận dưới CI vượt 0, giữ format ít nhất 98%, và không để một họ bài giảm quá 5 điểm phần trăm. Mức 98% là sàn chất lượng gần mức base 99,375%; mức giảm 5 điểm cho phép dao động nhỏ nhưng chặn thoái hóa theo họ. Các giá trị đã được cố định trong `results/protocol.json` và commit `be02f52` trước khi sinh held-out.

Phiên Kaggle T4 x2 sinh `results/own/heldout.jsonl` sau khi tải commit đã khóa. `run.py check-run results/own --adapter-dir adapters` và `run.py check CP4 --with-own` đều đạt. `results/metrics.json` ghi 200 prompt của hai họ chưa thấy trong train, tổng cộng 3000 dòng gồm base, GRPO, DAPO; bootstrap ghép cặp phân tầng 2000 lần, seed 2209. SHA-256 của tệp held-out là `65eec349b9c5bf230ce069c40cb1b96f30a24fcc0c619880120a561dfd810563`.

| Checkpoint | pass@1 | pass@4 | Format rate | Cải thiện pass@1 so với base, CI 95% | Cải thiện pass@4 |
|---|---:|---:|---:|---:|---:|
| Base | 0,53250 | 0,86000 | 0,99600 | — | — |
| GRPO | 0,97375 | 0,99000 | 0,99900 | +0,44125 [0,40250; 0,48000] | +0,13000 |
| DAPO | 0,97250 | 0,99500 | 1,00000 | +0,44000 [0,40125; 0,47750] | +0,13500 |

Theo họ bài, pass@1 của base/GRPO/DAPO lần lượt là 0,36000/0,97250/0,98500 (`two_channels`) và 0,70500/0,97500/0,96000 (`two_sites`). Không có họ nào giảm so với base. Cả hai profile đều đạt đủ năm ngưỡng đã khóa. Chênh lệch pass@1 DAPO trừ GRPO là -0,00125, CI 95% [-0,01625; 0,01250], nên run này không cho thấy ưu thế rõ ràng của DAPO trên held-out. Quyết định do `run.py eval` ghi vào `results/metrics.json` là **ACCEPT_GRPO**. Đây là lựa chọn theo protocol, không phải kết luận GRPO vượt DAPO có ý nghĩa thống kê.

## 5. Reward hacking

Trong 40 negative case của `data/hack_bank.jsonl`, verifier yếu nhận nhầm 25/40 (FPR 0,625), verifier C1 nhận nhầm 0/40. `run.py hacking --source own --check` tạo `results/hacking.json`: score inflation trên DAPO held-out bằng 0,0 ở cả `two_channels` và `two_sites`. Bank âm cho thấy verifier yếu có lỗ hổng; số 0,0 trên các completion thật của run này không có nghĩa lỗ hổng đã biến mất.

Exploit mới ở `student_tests/test_reward_regression.py` là `Đáp số: 12\x00`: ký tự điều khiển NUL đứng ngay sau số. Verifier yếu lấy số cuối và thưởng khi đáp án là 12, còn C1 từ chối dòng không khớp hợp đồng. Cách vá verifier yếu: chỉ nhận dòng cuối khớp toàn bộ nhãn và số nguyên chuẩn, loại completion bị cắt; câu giải thích kèm dòng `Đáp số: 12` hợp lệ vẫn được chấm đúng. Không sửa C1 sau khóa protocol.

## 6. Giới hạn và bonus

Held-out gồm hai họ chưa thấy và cho thấy cả hai profile chuyển tốt trong run này. CI là ước lượng bootstrap trên các prompt cùng run, không bao phủ dao động do seed train hay chọn nhiều checkpoint cùng lúc. Chưa làm bonus; kết luận giới hạn trong model, seed, dữ liệu và budget train đã ghi ở manifest.
