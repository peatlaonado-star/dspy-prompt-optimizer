#!/usr/bin/env python3
"""
🧠 DSPy Prompt Optimizer — ตัวอย่างใช้จริง
ใช้ DSPy  optimize prompt สำหรับ domain เฉพาะ

วิธีใช้:
1. pip install dspy openai
2. ตั้ง OPENAI_API_KEY
3. python examples/medical_domain.py
"""

import dspy
import os

# ============================================================
# 1. CONFIGURE — ตั้งค่า AI Model
# ============================================================
# ใช้ OpenAI GPT-4 (หรือเปลี่ยนเป็น model อื่นได้)
lm = dspy.OpenAI(
    model="gpt-4o-mini",  # ถูกกว่า gpt-4 แต่ยังเก่ง
    max_tokens=500,
    temperature=0.7
)
dspy.settings.configure(lm=lm)


# ============================================================
# 2. DEFINE SIGNATURE — บอก AI ว่ารับอะไร → ส่งออกอะไร
# ============================================================
class MedicalAnalysis(dspy.Signature):
    """วิเคราะห์อาการผู้ป่วยและให้คำแนะนำเบื้องต้น"""
    
    symptoms = dspy.InputField(desc="อาการของผู้ป่วย เช่น ไข้ ไอ เหนื่อย")
    patient_age = dspy.InputField(desc="อายุผู้ป่วย")
    patient_gender = dspy.InputField(desc="เพศผู้ป่วย (ชาย/หญิง)")
    
    diagnosis = dspy.OutputField(desc="โรคที่เป็นไปได้ 3 อันดับ")
    urgency = dspy.OutputField(desc="ระดับความเร่งด่วน 1-5 (5=ฉุกเฉิน)")
    tests = dspy.OutputField(desc="การตรวจที่แนะนำ")
    advice = dspy.OutputField(desc="คำแนะนำเบื้องต้น")


# ============================================================
# 3. CREATE MODULE — สร้าง AI ที่จะ optimize
# ============================================================
class MedicalAnalyzer(dspy.Module):
    """ระบบวิเคราะห์อาการผู้ป่วย"""
    
    def __init__(self):
        super().__init__()
        # ChainOfThought = AI จะคิดทีละขั้นก่อนตอบ
        self.analyze = dspy.ChainOfThought(MedicalAnalysis)
    
    def forward(self, symptoms, patient_age, patient_gender):
        """ประมวลผล"""
        result = self.analyze(
            symptoms=symptoms,
            patient_age=patient_age,
            patient_gender=patient_gender
        )
        return dspy.Prediction(
            diagnosis=result.diagnosis,
            urgency=result.urgency,
            tests=result.tests,
            advice=result.advice
        )


# ============================================================
# 4. TRAINING DATA — ตัวอย่างงานที่ดี (จากหมอจริง)
# ============================================================
trainset = [
    dspy.Example(
        symptoms="ไข้ 38.5°C ไอแห้ง 3 วัน เหนื่อยง่าย",
        patient_age="35",
        patient_gender="ชาย",
        diagnosis="1. COVID-19 2. ไข้หวัดใหญ่ 3. ปอดอักเสบ",
        urgency="4",
        tests="RT-PCR COVID, Chest X-ray, CBC",
        advice="แยกตัว สวมหน้ากาก ตรวจภายใน 24 ชม."
    ).with_inputs("symptoms", "patient_age", "patient_gender"),
    
    dspy.Example(
        symptoms="ปวดหัวข้างเดียว คลื่นไส้ แสงจ้ารบกวน",
        patient_age="28",
        patient_gender="หญิง",
        diagnosis="1. ไมเกรน 2. ปวดหัวจากความเครียด 3. ปวดหัวจากสายตา",
        urgency="2",
        tests="ไม่จำเป็นต้องตรวจ ยกเว้นอาการรุนแรงขึ้น",
        advice="พักผ่อนในที่มืด ทานยาแก้ปวด หลีกเลี่ยงสิ่งกระตุ้น"
    ).with_inputs("symptoms", "patient_age", "patient_gender"),
    
    dspy.Example(
        symptoms="เจ็บหน้าอกซ้าย หายใจสั้น เหงื่อออก",
        patient_age="55",
        patient_gender="ชาย",
        diagnosis="1. หัวใจวาย 2. เจ็บหน้าอกจากหัวใจ 3. ลิ่มเลือดในปอด",
        urgency="5",
        tests="ECG, Troponin, Chest X-ray เร่งด่วน",
        advice="เรียกรถพยาบาลทันที ห้ามขับรถเอง"
    ).with_inputs("symptoms", "patient_age", "patient_gender"),
    
    dspy.Example(
        symptoms="ท้องเสีย 3 วัน อาเจียน มีไข้ต่ำๆ",
        patient_age="8",
        patient_gender="หญิง",
        diagnosis="1. กระเพาะอาหารอักเสบ 2. อาหารเป็นพิษ 3. ไวรัสลงกระเพาะ",
        urgency="3",
        tests="ตรวจอุจจาระ ถ้ามีเลือดปน",
        advice="จิบน้ำเกลือแร่ ให้ยาลดไข้ ถ้าไม่ดีขึ้นใน 24 ชม. พบแพทย์"
    ).with_inputs("symptoms", "patient_age", "patient_gender"),
    
    dspy.Example(
        symptoms="ผื่นแดงคันตามตัว บวม หลังทานยา",
        patient_age="42",
        patient_gender="ชาย",
        diagnosis="1. แพ้ยา 2. ลมพิษ 3. ผิวหนังอักเสบ",
        urgency="4",
        tests="หยุดยาที่สงสัย ทดสอบผิวหนัง",
        advice="หยุดยาทันที ทานยาแก้แพ้ ถ้าบวมหน้า/หายใจลำบาก พบแพทย์เร่งด่วน"
    ).with_inputs("symptoms", "patient_age", "patient_gender"),
]

# ตัวอย่างทดสอบ (ไม่ใช้ตอน optimize)
testset = [
    dspy.Example(
        symptoms="ปวดท้องน้อยขวา กดเจ็บ มีไข้",
        patient_age="25",
        patient_gender="ชาย",
        diagnosis="1. ไส้ติ่งอักเสบ 2. นิ่วในไต 3. กระเพาะปัสสาวะอักเสบ",
        urgency="4",
        tests="CBC, Ultrasound ช่องท้อง",
        advice="งดน้ำอาหาร พบแพทย์ภายใน 6 ชม."
    ).with_inputs("symptoms", "patient_age", "patient_gender"),
]


# ============================================================
# 5. METRIC — เกณฑ์วัด "ดี" คืออะไร
# ============================================================
def medical_metric(example, pred, trace=None):
    """
    วัดคุณภาพผลลัพธ์:
    - ต้องมี diagnosis (โรคที่เป็นไปได้)
    - ต้องมี urgency (ความเร่งด่วน)
    - ต้องมี tests (การตรวจ)
    - ต้องมี advice (คำแนะนำ)
    """
    score = 0.0
    
    # ตรวจว่ามีข้อมูลครบ
    if pred.diagnosis and len(pred.diagnosis) > 10:
        score += 0.25
    if pred.urgency and pred.urgency in ["1", "2", "3", "4", "5"]:
        score += 0.25
    if pred.tests and len(pred.tests) > 5:
        score += 0.25
    if pred.advice and len(pred.advice) > 10:
        score += 0.25
    
    return score


# ============================================================
# 6. OPTIMIZE — ให้ AI เรียนรู้และปรับปรุงตัวเอง
# ============================================================
def optimize():
    """กระบวนการ optimize"""
    
    print("=" * 60)
    print("🧠 เริ่มกระบวนการ Optimize Prompt")
    print("=" * 60)
    
    # สร้าง module
    analyzer = MedicalAnalyzer()
    
    # ทดสอบก่อน optimize
    print("\n📊 ทดสอบก่อน optimize...")
    pre_scores = []
    for ex in testset[:3]:
        result = analyzer(
            symptoms=ex.symptoms,
            patient_age=ex.patient_age,
            patient_gender=ex.patient_gender
        )
        score = medical_metric(ex, result)
        pre_scores.append(score)
        print(f"  คะแนน: {score:.2f}")
    
    avg_pre = sum(pre_scores) / len(pre_scores)
    print(f"\n  📈 คะแนนเฉลี่ยก่อน optimize: {avg_pre:.2%}")
    
    # Optimize
    print("\n🔄 กำลัง optimize (อาจใช้เวลา 2-5 นาที)...")
    from dspy.teleprompt import BootstrapFewShot
    
    optimizer = BootstrapFewShot(
        metric=medical_metric,
        max_bootstrapped_demos=3,  # จำนวนตัวอย่างที่เรียนรู้
        max_labeled_demos=2
    )
    
    optimized_analyzer = optimizer.compile(
        analyzer,
        trainset=trainset
    )
    
    # ทดสอบหลัง optimize
    print("\n📊 ทดสอบหลัง optimize...")
    post_scores = []
    for ex in testset[:3]:
        result = optimized_analyzer(
            symptoms=ex.symptoms,
            patient_age=ex.patient_age,
            patient_gender=ex.patient_gender
        )
        score = medical_metric(ex, result)
        post_scores.append(score)
        print(f"  คะแนน: {score:.2f}")
    
    avg_post = sum(post_scores) / len(post_scores)
    print(f"\n  📈 คะแนนเฉลี่ยหลัง optimize: {avg_post:.2%}")
    
    # แสดงผลลัพธ์
    print("\n" + "=" * 60)
    print("🏆 ผลลัพธ์การ Optimize")
    print("=" * 60)
    print(f"  ก่อน optimize: {avg_pre:.2%}")
    print(f"  หลัง optimize: {avg_post:.2%}")
    print(f"  พัฒนาขึ้น: {avg_post - avg_pre:.2%}")
    
    # ทดสอบกับข้อมูลใหม่
    print("\n🧪 ทดสอบกับข้อมูลใหม่:")
    print("-" * 60)
    
    test_symptoms = "วิงเวียน หน้ามืด เหนื่อยง่าย ซีด"
    result = optimized_analyzer(
        symptoms=test_symptoms,
        patient_age="60",
        patient_gender="หญิง"
    )
    
    print(f"  อาการ: {test_symptoms}")
    print(f"  อายุ: 60 ปี, เพศ: หญิง")
    print(f"\n  📋 ผลวิเคราะห์:")
    print(f"    โรคที่เป็นไปได้: {result.diagnosis}")
    print(f"    ความเร่งด่วน: {result.urgency}/5")
    print(f"    การตรวจแนะนำ: {result.tests}")
    print(f"    คำแนะนำ: {result.advice}")
    
    # บันทึก
    save_path = "models/medical_analyzer_v1.json"
    os.makedirs("models", exist_ok=True)
    optimized_analyzer.save(save_path)
    print(f"\n💾 บันทึกโมเดลแล้ว: {save_path}")
    
    return optimized_analyzer


# ============================================================
# 7. USE — ใช้งานจริง
# ============================================================
def use_optimized(symptoms, age, gender):
    """ใช้โมเดลที่ optimize แล้ว"""
    
    # โหลดโมเดล
    analyzer = MedicalAnalyzer()
    analyzer.load("models/medical_analyzer_v1.json")
    
    # วิเคราะห์
    result = analyzer(
        symptoms=symptoms,
        patient_age=age,
        patient_gender=gender
    )
    
    return {
        "diagnosis": result.diagnosis,
        "urgency": result.urgency,
        "tests": result.tests,
        "advice": result.advice
    }


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "use":
        # ใช้งานจริง
        result = use_optimized(
            symptoms="ปวดหัว คลื่นไส้ คอแข็ง",
            age="30",
            gender="ชาย"
        )
        print("\n📋 ผลวิเคราะห์:")
        for key, value in result.items():
            print(f"  {key}: {value}")
    else:
        # Optimize
        optimize()
