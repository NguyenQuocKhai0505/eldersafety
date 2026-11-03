# Tiến độ dự án AnTâm

> File này là "bộ nhớ" của mentor trong Cursor. Cập nhật sau mỗi milestone.

## Môi trường
- Hệ điều hành: Windows 10
- GPU: không (PyTorch CPU)
- Python: 3.11.9
- Ultralytics: 8.4.171
- PyTorch: 2.14.1+cpu

## Vị trí hiện tại
- Phase: 3
- Milestone: 3.2 — Kịch bản quay (bắt đầu). Phase 2 đã khép trên 2 clip.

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
- [ ] Đọc bản gốc bài TCNTE, Chang et al., Ramirez et al.
- [ ] Gặp giáo viên hướng dẫn, chốt đề cương

## Đang làm
- Phase 3.2: viết kịch bản quay (ngã đệm + ADL Việt Nam + góc camera). Chưa bấm máy cho đến khi bảng kịch bản và an toàn được chốt.

## Vướng mắc
- `docs/progress.md` từng ghi Phase 0 trong khi code đã ở Phase 2.
- Research-log trước đây dừng ở 1.4; 2.2–2.4 được ghi sau khi chạy xong pipeline đứng yên.
- Hai clip chưa phải té ngã. Lần hạ nhẹ (0–2,5 s) gần mức đứng hơn lần hạ mạnh (9,5–11,5 s).

## Quyết định đã chốt
- Đề tài: phát hiện té ngã + bất động cho người cao tuổi (không phát hiện đột quỵ)
- Pose model: YOLO11n-pose (Ultralytics)
- Methods: A (bbox ratio), B1 (state machine), B2 (features + classifier nhẹ), C tùy chọn
- Xử lý tại nhà, chỉ gửi sự kiện + khung xương
- Backend: NestJS + Prisma + PostgreSQL + BullMQ/Redis
- Cảnh báo: Telegram (thử nghiệm) → FCM (bản hoàn chỉnh)
- Mobile: React Native (Expo)

## Câu hỏi cho giáo viên hướng dẫn
- 2.4 trên ngồi–đứng: tốc độ hạ hông tách được cú ngồi sâu, chưa tách mọi lần hạ nhẹ. Có cần thêm góc thân + bất động ngay từ Method B1 không?
