# SMARTWH AI & ML Service (`Sstorage-AI-ML`)

Dịch vụ Python FastAPI độc lập cho hệ thống quản lý kho **SMARTWH**, cung cấp đầy đủ:

1. **Dự báo nhu cầu & Cảnh báo rủi ro tồn kho (`app/ml/`)**:
   - Dự báo đa bước theo khoảng ngày linh hoạt (`horizon_days`: 1–365 ngày) bằng mô hình **LightGBM / XGBoost** (đã huấn luyện sẵn trong `artifacts/`, không cần train lại khi chạy).
   - Tính toán `Days of Supply (DoS)`, tồn kho an toàn (`safety_stock`), điểm đặt hàng lại (`ROP`), phân loại 4 mức rủi ro (`CRITICAL_STOCKOUT`, `UNDERSTOCK`, `OVERSTOCK`, `HEALTHY`) và đề xuất số lượng nhập bổ sung.
2. **Báo cáo vận hành kho hợp nhất (`app/services/report_service.py`)**:
   - Nguồn dữ liệu chung cho cả trang `/reports` và chức năng **Lập báo cáo tự động** trong chat, tối ưu cache 2 tầng + pre-warm khi khởi động.
3. **Trợ lý AI Kho Smart WH (`app/chatbot/`, `app/services/chat_store.py`, `app/services/receipt_ocr.py`)**:
   - Tự hoạt động **100% không cần API key bên ngoài** (miễn phí hoàn toàn): hiểu tiếng Việt chịu lỗi gõ Telex/sai chính tả, kiểm soát phạm vi kho, luôn hiển thị Tên sản phẩm kèm Mã SKU, lưu lịch sử phiên & bộ nhớ dài hạn vào PostgreSQL (`wms_ml.ai_chat_sessions`, `wms_ml.ai_chat_messages`, `wms_ml.ai_user_memories`), tham chiếu chính xác danh sách theo số thứ tự `#1..#N`.
   - Hỗ trợ quét QR/Barcode (`SCAN_LOOKUP`) và đọc ảnh hóa đơn/biên lai (`RECEIPT_ANALYSIS`) với 3 tầng OCR tự động:
     1. **Gemini Vision** (tùy chọn khi có `GEMINI_API_KEY`).
     2. **Windows WinRT OCR** (khi chạy cục bộ trên Windows).
     3. **Tesseract OCR tiếng Việt** (khi deploy trên Linux / Docker).
4. **ETL chuẩn hóa dữ liệu (`app/etl/`)**:
   - Đồng bộ và chuẩn hóa dữ liệu chuỗi thời gian kho vào schema `wms_ml` trên Supabase PostgreSQL.

---

## 1. Chạy nhanh trên máy cá nhân (Local)

```powershell
# 1. Tạo môi trường ảo Python 3.11+
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # Linux/macOS: source .venv/bin/activate

# 2. Cài thư viện
pip install -r requirements.txt

# 3. Tạo file cấu hình .env từ mẫu và điền DATABASE_URL Supabase
Copy-Item .env.example .env    # Linux/macOS: cp .env.example .env

# 4. Chạy server FastAPI (mặc định cổng 8000)
python scripts/run_api.py
```

Kiểm tra dịch vụ: mở `http://localhost:8000/api/ml/health`.

### Chạy bộ kiểm thử tự động (`pytest`)

```powershell
python -m pytest tests -c pytest.ini -v
```

---

## 2. Triển khai lên Web Online (Docker / Render / Railway)

Repo đã tích hợp sẵn `Dockerfile` (kèm `libgomp1` cho LightGBM và `tesseract-ocr-vie` cho đọc ảnh biên lai trên Linux).

### Biến môi trường cần thiết trên server deploy
- `DATABASE_URL`: chuỗi kết nối Supabase PostgreSQL Pooler (`?sslmode=require`).
- `ML_DB_SCHEMA`: `wms_ml` (mặc định).
- `PORT`: tự động nhận từ nền tảng deploy (mặc định `8000`).
- `GEMINI_API_KEY`: *(tùy chọn)* chỉ cần điền nếu muốn nâng cấp đọc ảnh hóa đơn mờ/nghiêng lên Gemini Vision.

### Kết nối với BE (`Sstorage`) và FE (`Sstorage-FE`)
1. Deploy repo này lên **Render / Railway / VPS** để lấy URL công khai (ví dụ `https://sstorage-ai-ml.onrender.com`).
2. Trên server **Backend Spring Boot (`Sstorage`)**, đặt biến môi trường:
   ```env
   ML_SERVICE_BASE_URL=https://sstorage-ai-ml.onrender.com
   ```
3. Trên **Frontend (`Sstorage-FE`, Vercel/Netlify)**, đặt biến môi trường:
   ```env
   VITE_API_BASE_URL=<URL_BACKEND_SPRING_BOOT>
   ```
