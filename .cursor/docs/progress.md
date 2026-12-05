# Tiến độ dự án AnTâm

> File này là "bộ nhớ" của mentor trong Cursor. Cập nhật sau mỗi milestone.

## Môi trường
- Hệ điều hành: Windows 10
- GPU: không (PyTorch CPU)
- Python: 3.11.9
- Ultralytics: 8.4.171
- PyTorch: 2.14.1+cpu

## Mục tiêu dài hạn
- Dùng AnTâm làm dự án nghiên cứu chính trong hồ sơ xin thạc sĩ IT ở Hàn Quốc.
- Sản phẩm cần có cho hồ sơ: bảng kết quả (A / B1 / B2 / C), bài viết 4–6 trang tiếng Anh, repo có README tiếng Anh, demo.

## Vị trí hiện tại
- Phase: 3
- Milestone: 3.1 — Dataset công khai (UR Fall). Bắt đầu 2026-12-04.
- Phase 3.2 (kịch bản quay) tạm hoãn đến khi có kết quả 3.1.

## Đã hoàn thành
- [x] 0.1–0.6 Môi trường, git, research-log
- [x] 1.1 Pose ảnh tĩnh
- [x] 1.2 Pose video + đo rung hông
- [x] 1.3 Xuất keypoint CSV
- [x] 1.4 Vẽ y hông và tốc độ
- [x] 2.1 Tracking ID (`dung_yen`, `ngoi_dung`)
- [x] 2.2 Làm sạch + làm mượt một track
- [x] 2.3 Bốn đặc trưng theo thời gian
- [x] 2.4 So sánh theo đoạn hoạt động

## Đang làm — Milestone 3.1 (UR Fall, RGB Camera 0)
- [ ] Tải đợt 1: video `fall-01`, `adl-01` (cam0); sau đó 5 ngã + 5 ADL + file nhãn
- [ ] Ghi license, trích dẫn bắt buộc vào `data/public/urfall/README.txt` và `docs/literature.md`
- [ ] 3.1a Khảo sát video, chuyển động pixel (chưa dùng AI) — `m3_1a_inspect_video.py`
- [ ] 3.1b Tự gán nhãn sự kiện (đầu/cuối ngã, nằm) cho `fall-01`
- [ ] 3.1c Chạy M2.1 → M2.3 trên video UR Fall
- [ ] 3.1d So đặc trưng ngã vs sinh hoạt, kiểm tra giả thuyết 3.1
- [ ] 3.1e So nhãn tự gán với nhãn chính thức

## Việc song song
- [ ] Đọc bản gốc TCNTE, Chang et al., Ramirez et al. → `docs/literature.md` (tiếng Anh)
- [ ] Thêm 3–5 bài về nhận dạng hành động từ khung xương bằng deep learning; 5–10 bài về personalization / báo nhầm
- [ ] Gặp giáo viên hướng dẫn, chốt đề cương
- [ ] Gom code dùng chung vào `research/src/` trước Phase 4

## Cách học: vừa làm dự án vừa học (chốt 2026-12-04)
Không học tách riêng. Mỗi kiến thức được dạy đúng lúc milestone cần, trên dữ liệu AnTâm.
Khóa học (Andrew Ng, 3Blue1Brown, Karpathy, d2l.ai, fast.ai) chỉ là tài liệu tra cứu khi cần.

| Milestone | Kiến thức học kèm |
|---|---|
| 3.1a Khảo sát video | Ảnh là mảng NumPy, uint8, ảnh xám, frame differencing |
| 3.1b / 3.4 Gán nhãn | Ground truth, nhãn theo sự kiện, độ nhất quán khi gán nhãn |
| 3.1c Chạy pipeline trên UR Fall | Domain gap, đo chất lượng dữ liệu, chạy theo lô |
| 3.1d Ngã vs sinh hoạt | EDA, phân phối, histogram, kiểm tra giả thuyết |
| 3.5 Chia dữ liệu | Train/val/test, data leakage, GroupKFold |
| 4.1 Method A | Ngưỡng, precision/recall, đường cong ROC |
| 4.2 Method B1 | Máy trạng thái, suy luận theo thời gian, hysteresis |
| 4.3 Đánh giá theo sự kiện | Ghép sự kiện, báo nhầm mỗi giờ, độ trễ, bootstrap |
| 4.4 Method B2 | Gradient descent + logistic regression tự viết bằng NumPy, rồi scikit-learn; chuẩn hóa đặc trưng, mất cân bằng lớp, cross-validation |
| 4.5 Ablation | Phân tích lỗi, độ quan trọng của đặc trưng |
| 4.6 Method C | Mạng nơ-ron, backprop, PyTorch, GRU/TCN, overfitting, early stopping |
| Liên tục | Đọc 1 bài báo mỗi tuần |

## Vướng mắc
- Hai clip hiện có chưa phải té ngã. Lần hạ nhẹ (0–2,5 s) gần mức đứng hơn lần hạ mạnh (9,5–11,5 s).
- Dự án đứng yên từ 2026-11-03 đến 2026-12-04.

## Quyết định đã chốt
- Đề tài: phát hiện té ngã + bất động cho người cao tuổi (không phát hiện đột quỵ)
- Pose model: YOLO11n-pose (Ultralytics), dùng model đã train sẵn
- Methods: A (bbox ratio), B1 (state machine), B2 (features + classifier nhẹ), **C bắt buộc ở bản nhẹ** (GRU hoặc TCN nhỏ trên chuỗi khung xương) — chốt 2026-12-04
- Hướng hybrid: so phương pháp đặc trưng thủ công (B1/B2) với deep learning (C) trên cùng metric báo nhầm mỗi giờ
- Làm 3.1 (dataset công khai) trước 3.2–3.3 (tự quay) — chốt 2026-12-04
- Dataset công khai đầu tiên: UR Fall Detection, chỉ RGB Camera 0; bỏ depth và accelerometer (ngoài phạm vi); Camera 1 để dành cho phân tích góc camera
- Gán nhãn **theo sự kiện** (đầu/cuối, đơn vị giây) bằng công cụ, nhãn theo frame sinh tự động — chốt 2026-12-04
- Cân nhắc Method B3 (tự thích nghi theo phản hồi "Báo nhầm") sau literature review
- Xử lý tại nhà, chỉ gửi sự kiện + khung xương
- Backend: NestJS + Prisma + PostgreSQL + BullMQ/Redis (chỉ làm sau khi Phase 4 có kết quả)
- Cảnh báo: Telegram (thử nghiệm) → FCM (bản hoàn chỉnh)
- Mobile: React Native (Expo)

## Câu hỏi cho giáo viên hướng dẫn
- 2.4 trên ngồi–đứng: tốc độ hạ hông tách được cú ngồi sâu, chưa tách mọi lần hạ nhẹ. Có cần thêm góc thân + bất động ngay từ Method B1 không?
- Có đồng ý thêm Method C (bản nhẹ) và hướng so sánh hybrid không?
- Trường có quy trình xét duyệt đạo đức khi quay dữ liệu người tham gia không?
