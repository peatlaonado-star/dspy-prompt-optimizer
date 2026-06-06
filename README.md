# 🧠 DSPy Prompt Optimizer

**ให้ AI เรียนรู้จากตัวอย่างงานของคุณ แล้วปรับปรุงคำสั่งให้ดีที่สุด**

## 📖 สิ่งที่มันทำ

แทนที่จะให้คนนั่งแต่งคำสั่ง AI ให้ดี...

**ให้ AI เรียนรู้จากตัวอย่างงานที่ดี แล้วแต่งคำสั่งให้ตัวมันเอง!**

### เปรียบเทียบ

| | วิธีเดิม (Manual) | วิธีใหม่ (DSPy) |
|---|---|---|
| **เวลา** | 2-3 วัน นั่งแต่ง prompt | 10-30 นาที อัตโนมัติ |
| **ความแม่น** | ขึ้นอยู่กับคนเขียน | วัดผลได้ ปรับปรุงต่อเนื่อง |
| **ปรับเปลี่ยน** | เริ่มใหม่ทุกครั้ง | แค่เพิ่มตัวอย่างใหม่ |
| **ใช้กับโดเมนอื่น** | ต้องเรียนรู้ใหม่ | เปลี่ยนชุดตัวอย่าง |

## 🚀 เริ่มต้นใช้งาน

### วิธีที่ 1: ใช้เว็บ UI (ไม่ต้องเขียนโค้ด)

1. เปิด `index.html` ในเบราว์เซอร์
2. เลือกโดเมน (การแพทย์, กฎหมาย, การเงิน, etc.)
3. เพิ่มตัวอย่างงานที่ดี 3+ ชิ้น
4. กด "Optimize"
5. รับ Optimized Prompt

### วิธีที่ 2: ใช้ Python (สำหรับโปรแกรมเมอร์)

```bash
# ติดตั้ง
pip install dspy openai

# ตั้งค่า API Key
export OPENAI_API_KEY="your-key"

# รันตัวอย่าง
python examples/medical_domain.py
```

### วิธีที่ 3: ใช้เป็น Library

```python
from src.optimizer import PromptOptimizer

# สร้าง optimizer
optimizer = PromptOptimizer(
    domain="medical",
    model="gpt-4o-mini",
    input_fields=["symptoms", "age"],
    output_fields=["diagnosis", "advice"]
)

# เพิ่มตัวอย่าง
optimizer.add_example(
    input_data={"symptoms": "ไข้ ไอ", "age": "30"},
    output_data={"diagnosis": "ไข้หวัด", "advice": "พักผ่อน"}
)

# Optimize
result = optimizer.optimize()
print(result.best_prompt)
```

## 🏥 ตัวอย่างโดเมน

### การแพทย์
- Input: อาการ, อายุ, เพศ
- Output: โรคที่เป็นไปได้, ความเร่งด่วน, การตรวจ, คำแนะนำ

### กฎหมาย
- Input: ข้อเท็จจริงคดี
- Output: สรุปคดี, ประเด็นสำคัญ, คำแนะนำ

### การเงิน
- Input: งบการเงิน, คำถาม
- Output: วิเคราะห์, ระดับความเสี่ยง, คำแนะนำ

### การศึกษา
- Input: ข้อมูลนักเรียน, วิชา, คำถาม
- Output: คำตอบ, คำอธิบาย, ตัวอย่าง

### HR
- Input: เรซูเม่, รายละเอียดตำแหน่ง
- Output: คะแนนความเหมาะสม, จุดแข็ง, จุดอ่อน, คำแนะนำ

## 📁 โครงสร้างโปรเจค

```
dspy-prompt-optimizer/
├── index.html              # Web UI (ไม่ต้องเขียนโค้ด)
├── README.md               # เอกสารนี้
├── src/
│   └── optimizer.py        # เครื่องมือหลัก
├── examples/
│   └── medical_domain.py   # ตัวอย่างโดเมนการแพทย์
├── data/                   # ข้อมูลตัวอย่าง
└── models/                 # โมเดลที่ optimize แล้ว
```

## 🔧 ตั้งค่า

### Environment Variables

```bash
# OpenAI
export OPENAI_API_KEY="sk-..."

# Anthropic (Claude)
export ANTHROPIC_API_KEY="sk-ant-..."
```

### ปรับแต่ง Optimizer

```python
optimizer = PromptOptimizer(
    domain="your-domain",
    model="gpt-4o-mini",           # หรือ "claude-sonnet-4-5-20250929"
    input_fields=["field1", "field2"],
    output_fields=["result1", "result2"],
    task_description="คำอธิบายงาน"
)

# ปรับแต่งการ optimize
result = optimizer.optimize(
    max_bootstrapped_demos=3,   # จำนวนตัวอย่างที่เรียนรู้
    max_labeled_demos=2,        # จำนวนตัวอย่างที่ใช้
    num_trials=10               # จำนวนครั้งที่ทดลอง
)
```

## 📊 ผลลัพธ์

### 1. Optimized Prompt
- คำสั่ง AI ที่เหมาะกับโดเมนของคุณ
- พร้อมใช้งานทันที
- แม่นยำกว่าเขียนเอง

### 2. รายงานผล
- คะแนนความแม่น (เช่น 85%)
- เปรียบเทียบกับ prompt เดิม
- ตัวอย่างผลลัพธ์

### 3. ไฟล์พร้อมใช้
- คัดลอก prompt ไปใช้ได้เลย
- Export เป็นไฟล์ JSON
- แชร์ให้ทีมได้

## ❓ คำถามที่ถามบ่อย

### Q: ต้องเขียนโค้ดเป็นไหม?
**A:** ไม่ต้องเลย! ใช้ Web UI ได้เลย

### Q: ใช้เวลานานไหม?
**A:** 1-3 นาที (ขึ้นอยู่กับจำนวนตัวอย่าง)

### Q: ใช้กับ AI ตัวไหนได้บ้าง?
**A:** ใช้ได้กับทุก AI — ChatGPT, Claude, Gemini, หรือ AI ขององค์กร

### Q: ค่าใช้จ่ายเท่าไร?
**A:** ขึ้นอยู่กับ API ที่ใช้ — GPT-4o Mini ประมาณ $0.01-0.05 ต่อครั้ง

### Q: ข้อมูลปลอดภัยไหม?
**A:** ปลอดภัย — ข้อมูลไม่ถูกส่งออกนอกองค์กร (ถ้าใช้ AI ภายใน)

## 📚 เอกสารเพิ่มเติม

- [อธิบายให้คนไม่เป็นโค้ดเข้าใจ](docs/EXPLAIN-SIMPLE-THAI.md)
- [DSPy Documentation](https://dspy.ai)
- [DSPy GitHub](https://github.com/stanfordnlp/dspy)

## 📝 License

MIT

---

**สร้างโดย** 🐶 Kara AI Assistant
**วันที่** 6 มิถุนายน 2569
